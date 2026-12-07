"""Exports a live (causal) stems checkpoint to a STATEFUL Core ML step for the iPhone app's mic and other-apps input.

The same streaming step as tools/export_spectragate_live.py (read its docstring first: one STFT frame a call, the
rotary angles and the attention mask from the app), with one difference: each block's attention keys and values of
the 255 frames before live INSIDE the model, as Core ML state (MLState, iOS 18), instead of going in and out as
tensors. The app passes the slot the new frame's key and value go in; the step attends to the slots as they were,
then writes its own key and value there in place (a `slice_update` on the state, so nothing else is copied).

    inputs   features (1, 1, 1025, 2, 2)  as the ONNX step
             cos, sin (1, 96)             as the ONNX step
             mask     (1, 256)            as the ONNX step
             slot     (1,) int32          where the new frame's key and value go: the oldest slot
    state    k0..k7, v0..v7 (56, 6, 255, 16) fp16   each block's keys (already rotated) and values, a slot a row
    outputs  masks    (5, 2, 1025, 2)     the ONNX step's (1, 5, 2, 1025, 1, 2) without its ones: the same memory

Why it looks the way it does, all found the hard way (2026-12-07):

- Core ML runs it on the CPU in fp16 about twice as fast as ONNX Runtime runs the fp32 step on an iPhone 17 Pro
  Max (4.3 against 8.1 ms a frame). Its GPU and the Neural Engine do not help: the GPU pays a dispatch for each of
  the step's thousand small operations (8.3 ms), and the Neural Engine cannot hold the state's in-place write.
- Core ML state must be fp16.
- Plain fp16 overflows: a band's sum of squared features reaches 4e6 (fp16 stops at 65504), so every RMS norm here
  divides by the vector's own peak before squaring, with the eps scaled to match: x * rsqrt(mean(x^2) + eps) =
  u * rsqrt(mean(u^2) + (sqrt(eps) / m)^2), u = x / m, m = max |x|. The same value in exact arithmetic; nothing
  overflows, and a silent vector comes out 0. `sqrt(eps) / m` is a tensor over a tensor on purpose: a constant
  over a tensor becomes Core ML's `inverse`, which adds 1e-4 to the divisor (this cost 30 dB before it was found).
- The writes are slice assignments with a start taken from `slot` (`buf[:, :, at:at + 1] = k`): an index_put on
  the buffer converts, but the converter drops it from the state, so the cache stays zero.
- Shapes are constants, not read from tensors (traced `x.shape[0]` turns into casts the converter rejects), and
  no tensor is above rank 5.

Checks, all against the trained model's own stream in the fixture tools/export_spectragate_live.py wrote: this step
in PyTorch (fp32; it must match), then the Core ML file on the CPU (fp16: the rounding is the error) and on the GPU.
Run on a Mac (Core ML only predicts on Apple's systems), in a venv with torch 2.7 and coremltools 9:

    python tools/export_spectragate_coreml.py --ckpt live2a-final.pt --name SpectraGateLive2a \
        --fixture ~/stems-models/SpectraGateLive2a-fixture.bin --out ~/stems-models

Writes <out>/<name>.mlpackage and <name>-coreml.json (the contract, its checks and the package's digest). Neither
belongs in git (the repository is public): the app build compiles the package from a local folder.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ownstems import RATE, STEMS  # noqa: E402
from ownstems.model import net_from_checkpoint  # noqa: E402
from export_spectragate_live import LiveFast, stream, under_mix, wide  # noqa: E402

FP16_TINY = 6.1035e-05  # fp16's smallest normal number


class CoreMLStep(nn.Module):
    """LiveFast's step with the keys and values as buffers (Core ML state), written in place, and fp16-proof norms."""

    def __init__(self, fast: LiveFast, slots: int):
        super().__init__()
        self.f = fast
        net = fast.net
        self.kk, self.slots, self.blocks = len(net.edges), slots, len(net.blocks)
        for b in range(self.blocks):
            # fp32 here: the converter makes the state fp16, and a write must match its buffer's dtype in torch.
            self.register_buffer(f"k{b}", torch.zeros(self.kk, fast.heads, slots, fast.dh))
            self.register_buffer(f"v{b}", torch.zeros(self.kk, fast.heads, slots, fast.dh))
        self.register_buffer("sqrt_eps", torch.full((1, 1), math.sqrt(fast.eps)))
        self.half = [int(getattr(fast, f"g{g}_d2").shape[-1]) // 2 for g in range(len(fast.groups))]

    def safe(self, x, mean_of_sq):
        """x * rsqrt(mean(x^2) + eps), without squaring anything large (module docstring)."""
        m = x.abs().amax(-1, keepdim=True).clamp(min=FP16_TINY)
        u = x / m
        r = self.sqrt_eps / m
        return u * torch.rsqrt(mean_of_sq(u * u) + r * r)

    def norm(self, x, w):
        return self.safe(x, lambda q: q.mean(-1, keepdim=True)) * w

    def project(self, b, kind, a, x, cos, sin):
        f = self.f
        d, n = f.d, self.kk
        z = self.norm(x, a.norm1.weight) @ getattr(f, f"b{b}{kind}_qkv")
        qk = z[:, :2 * d].reshape(n, 2 * f.heads, 2, f.dh // 2)
        turned = torch.cat([-qk[:, :, 1], qk[:, :, 0]], -1).reshape(n, 2 * d)
        qk = z[:, :2 * d] * torch.cat([cos, cos], -1) + turned * torch.cat([sin, sin], -1)
        return qk[:, :d], qk[:, d:], z[:, 2 * d:]

    def finish(self, b, kind, a, x, y):
        x = x + y @ getattr(self.f, f"b{b}{kind}_proj")
        ff = a.ff
        return x + ff[2](ff[1](ff[0](self.norm(x, a.norm2.weight))))

    def forward(self, feats, cos, sin, mask, slot):
        f, net = self.f, self.f.net
        cfg = net.cfg
        kk, h_, dh = self.kk, f.heads, f.dh
        flat = torch.cat([feats.reshape(-1), feats.new_zeros(1)])
        parts = []
        for g in range(len(f.groups)):
            x = flat[getattr(f, f"g{g}_idx")]
            inv = getattr(f, f"g{g}_inv")
            x = self.safe(x, lambda q: q.sum(-1, keepdim=True) * inv) * getattr(f, f"g{g}_ew")
            parts.append((x.unsqueeze(1) @ getattr(f, f"g{g}_em")).squeeze(1) + getattr(f, f"g{g}_eb"))
        x = torch.cat(parts, 0)
        scale = 1 / math.sqrt(dh)
        at = slot[0]
        for b, blk in enumerate(net.blocks):
            kc, vc = getattr(self, f"k{b}"), getattr(self, f"v{b}")
            q, k, v = self.project(b, "t", blk.time, x, cos, sin)
            q, k, v = q.view(kk, h_, 1, dh), k.view(kk, h_, 1, dh), v.view(kk, h_, 1, dh)
            s = torch.cat([q @ kc.transpose(-1, -2), (q * k).sum(-1, keepdim=True)], -1) * scale + mask
            w = torch.softmax(s, -1)
            y = w[..., :self.slots] @ vc + w[..., self.slots:] * v
            x = self.finish(b, "t", blk.time, x, y.reshape(kk, f.d))
            # After attending to the slots as they were: the new frame into the oldest one.
            kc[:, :, at:at + 1] = k
            vc[:, :, at:at + 1] = v
            q, k, v = self.project(b, "b", blk.band, x, f.bcos, f.bsin)
            q, k, v = (t.view(kk, h_, dh).transpose(0, 1) for t in (q, k, v))
            w = torch.softmax(q @ k.transpose(-1, -2) * scale, -1)
            x = self.finish(b, "b", blk.band, x, (w @ v).transpose(0, 1).reshape(kk, f.d))
        outs = []
        for g, (i, j) in enumerate(f.groups):
            hg = self.norm(x[i:j], getattr(f, f"g{g}_dw"))
            z = torch.tanh((hg.unsqueeze(1) @ getattr(f, f"g{g}_d1")).squeeze(1) + getattr(f, f"g{g}_b1"))
            y = (z.unsqueeze(1) @ getattr(f, f"g{g}_d2")).squeeze(1) + getattr(f, f"g{g}_b2")
            m = self.half[g]
            outs.append((y[:, :m] * torch.sigmoid(y[:, m:])).reshape(-1))
        return torch.cat(outs)[f.where].view(cfg.stems, cfg.channels, cfg.n_fft // 2 + 1, 2)


def package_digest(path: Path) -> str:
    """The package's SHA-256 as ios/tools/spectragate-model.sh computes it: of every file's shasum line, sorted."""
    cmd = "find . -type f -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256 | shasum -a 256 | cut -d' ' -f1"
    return subprocess.run(["bash", "-c", cmd], cwd=path, capture_output=True, text=True, check=True).stdout.strip()


def main():
    import coremltools as ct

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--fixture", required=True, type=Path, help="the <name>-fixture.bin export_spectragate_live.py wrote")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net = net_from_checkpoint(ck).eval()
    cfg = net.cfg
    blocks, k, dh, slots, bins = len(net.blocks), len(net.edges), cfg.dim // cfg.heads, cfg.context - 1, cfg.n_fft // 2 + 1
    step_module = CoreMLStep(LiveFast(net).eval(), slots).eval()
    inv = net.blocks[0].time.rot.inv.numpy()

    blob = np.fromfile(args.fixture, "<f4")
    n = blob.size // (2 + cfg.stems)
    mix, ref = blob[:2 * n].reshape(2, n), blob[2 * n:].reshape(cfg.stems, n)
    no_keys = [np.zeros((k, cfg.heads, 1, dh), np.float32)] * blocks

    def run_stream(call) -> float:
        frame = [0]

        def step(feats, cos, sin, mask, ks, vs):
            masks = call(feats, wide(cos, cfg.heads), wide(sin, cfg.heads), mask, np.array([frame[0] % slots], np.int32))
            frame[0] += 1
            return masks.reshape(1, cfg.stems, cfg.channels, bins, 1, 2), no_keys, no_keys

        mine = stream(step, net, mix, inv)
        span = mine.shape[1]
        return under_mix(mine, ref[:, :span], mix.mean(0)[:span])

    checks = {}
    t0 = time.time()
    checks["torch"] = run_stream(lambda *xs: step_module(*[torch.from_numpy(x) for x in xs]).numpy())
    print(f"the step in PyTorch vs the model's own stream ({time.time() - t0:.0f} s): worst stem's error "
          f"{checks['torch']:.1f} dB under the mix")
    if checks["torch"] < 70:
        raise SystemExit("the step does not match the model")
    for b in range(blocks):  # the run above filled the buffers: start the trace from an empty memory
        getattr(step_module, f"k{b}").zero_()
        getattr(step_module, f"v{b}").zero_()

    example = (torch.zeros(1, 1, bins, cfg.channels, 2), torch.ones(1, cfg.dim), torch.zeros(1, cfg.dim),
               torch.zeros(1, slots + 1), torch.zeros(1, dtype=torch.int32))
    traced = torch.jit.trace(step_module, example)
    state_shape = (k, cfg.heads, slots, dh)
    states = [ct.StateType(wrapped_type=ct.TensorType(shape=state_shape, dtype=np.float16), name=f"{kv}{b}")
              for kv in "kv" for b in range(blocks)]
    ml = ct.convert(traced, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                    compute_precision=ct.precision.FLOAT16,
                    inputs=[ct.TensorType("features", shape=example[0].shape), ct.TensorType("cos", shape=example[1].shape),
                            ct.TensorType("sin", shape=example[2].shape), ct.TensorType("mask", shape=example[3].shape),
                            ct.TensorType("slot", shape=(1,), dtype=np.int32)],
                    outputs=[ct.TensorType("masks", dtype=np.float32)], states=states)
    path = args.out / f"{args.name}.mlpackage"
    if path.exists():
        import shutil
        shutil.rmtree(path)
    ml.save(str(path))

    speed = {}
    for label, unit in (("cpu", ct.ComputeUnit.CPU_ONLY), ("gpu", ct.ComputeUnit.CPU_AND_GPU)):
        model = ct.models.MLModel(str(path), compute_units=unit)
        state = model.make_state()

        def call(feats, cos, sin, mask, slot):
            return model.predict({"features": feats, "cos": cos, "sin": sin, "mask": mask, "slot": slot},
                                 state=state)["masks"]

        checks[f"coreml {label}"] = run_stream(call)
        state = model.make_state()
        feeds = {"features": np.zeros((1, 1, bins, 2, 2), np.float32), "cos": np.ones((1, cfg.dim), np.float32),
                 "sin": np.zeros((1, cfg.dim), np.float32), "mask": np.zeros((1, slots + 1), np.float32),
                 "slot": np.array([0], np.int32)}
        for _ in range(10):
            model.predict(feeds, state=state)
        t0 = time.perf_counter()
        for _ in range(100):
            model.predict(feeds, state=state)
        speed[label] = (time.perf_counter() - t0) * 10
        print(f"Core ML on the {label.upper()} (fp16) vs the model's own stream: worst stem's error "
              f"{checks[f'coreml {label}']:.1f} dB under the mix; {speed[label]:.2f} ms a frame on this Mac")
    if checks["coreml cpu"] < 55:
        raise SystemExit("the Core ML step does not match the model closely enough on the CPU")

    digest = package_digest(path)
    contract = {
        "name": args.name, "kind": "live, one frame a call, keys and values as Core ML state", "stems": list(STEMS),
        "rate": RATE, "n_fft": cfg.n_fft, "hop": cfg.hop, "bins": bins, "channels": cfg.channels, "blocks": blocks,
        "bands": k, "heads": cfg.heads, "head_dim": dh, "context": cfg.context, "slots": slots,
        "inputs": {"features": [1, 1, bins, cfg.channels, 2], "cos": [1, cfg.dim], "sin": [1, cfg.dim],
                   "mask": [1, slots + 1], "slot": [1]},
        "state": {"k0..k7, v0..v7": list(state_shape), "dtype": "float16"},
        "outputs": {"masks": [cfg.stems, cfg.channels, bins, 2]},
        "compute_precision": "float16", "minimum_deployment_target": "iOS18",
        "checkpoint": {"step": ck.get("step"), "config": ck["config"], "name": ck.get("name")},
        "package_sha256": digest, "checks_db_under_mix": {k_: round(v, 1) for k_, v in checks.items()},
        "ms_per_frame_here": {k_: round(v, 2) for k_, v in speed.items()},
    }
    (args.out / f"{args.name}-coreml.json").write_text(json.dumps(contract, indent=1) + "\n")
    print(f"{path} (digest {digest[:16]}...)")


if __name__ == "__main__":
    main()
