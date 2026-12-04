"""Exports a stems checkpoint to ONNX for the apps: SpectraGate (the owner named v11 "SpectraGateV11", 2026-12-04).

The network alone goes to ONNX, from STFT features to complex masks: ONNX has no inverse STFT, and the apps
already do FFTs. The app runs the same steps as StemsNet.forward around it, for one 4 s chunk at a time:

    scale = std(mix) (both channels, unbiased), at least 1e-5
    spec  = STFT(mix / scale): 2048-point periodic Hann, hop 512, centred with reflect padding, one-sided
    features[0, t, f, c, :] = (re, im) of spec[c, f, t]                       -> (1, 345, 1025, 2, 2)
    masks = network(features)                                                  -> (1, 5, 2, 1025, 345, 2)
    est[s] = complex(masks[0, s]) * spec;  est[s] += (spec - sum(est)) / 5     (mixture consistency)
    stems[s, c] = iSTFT(est[s, c], length 176400) * scale

The rotary positions (complex numbers in the model) and RMSNorm become plain real arithmetic on the same
weights, so the graph exports at opset 17. This checks the rewrite against the model itself and the ONNX file
against both, and writes a fixture (a made-up hardstyle chunk and the model's stems for it) that the apps'
tests compare their whole pipeline with.

    python tools/export_spectragate.py --ckpt C:/stems-runs/v11f/best.pt --name SpectraGateV11 --out C:/stems-runs/v11f

Writes <out>/<name>.onnx, <name>.json (the contract) and <name>-fixture.{json,bin}. Neither the model nor the
fixture belongs in git (the repository is public): the app build copies the model from a local folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ownstems import RATE, STEMS  # noqa: E402
from ownstems.model import StemsNet, net_from_checkpoint  # noqa: E402

CHUNK = 4 * RATE  # the length every checkpoint so far trained on and separate.py runs


def rms(x: torch.Tensor, m: nn.RMSNorm) -> torch.Tensor:
    eps = m.eps if m.eps is not None else torch.finfo(x.dtype).eps
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * m.weight


def tables(inv: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    f = torch.outer(torch.arange(n, dtype=inv.dtype), inv)
    return f.cos(), f.sin()


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """model.rope without complex numbers: each (even, odd) pair turned by its position's angle."""
    p = x.reshape(*x.shape[:-1], -1, 2)
    a, b = p[..., 0], p[..., 1]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


class Core(nn.Module):
    """StemsNet from features to masks, on its own weights, in ONNX-friendly operations."""

    def __init__(self, net: StemsNet, frames: int):
        super().__init__()
        self.net = net
        cfg = net.cfg
        dh = cfg.dim // cfg.heads
        inv = net.blocks[0].time.rot.inv
        tc, ts = tables(inv, frames)
        bc, bs = tables(inv, len(net.edges))
        self.register_buffer("tcos", tc)
        self.register_buffer("tsin", ts)
        self.register_buffer("bcos", bc)
        self.register_buffer("bsin", bs)
        self.dh = dh

    def attend(self, a, x, cos, sin):
        n, l, d = x.shape
        q, k, v = a.qkv(rms(x, a.norm1)).view(n, l, 3, a.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        w = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.dh), -1)
        x = x + a.proj((w @ v).transpose(1, 2).reshape(n, l, d))
        ff = a.ff
        return x + ff[2](ff[1](ff[0](rms(x, a.norm2))))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:  # (1, T, F, C, 2) -> (1, S, C, F, T, 2)
        net, cfg = self.net, self.net.cfg
        b, t = feats.shape[0], feats.shape[1]
        h = torch.stack([enc[1](rms(feats[:, :, a:e].reshape(b, t, -1), enc[0]))
                         for enc, (a, e) in zip(net.enc, net.edges)], 1)
        k = h.shape[1]
        for blk in net.blocks:
            h = self.attend(blk.time, h.reshape(b * k, t, cfg.dim), self.tcos, self.tsin).view(b, k, t, cfg.dim)
            h = h.transpose(1, 2).reshape(b * t, k, cfg.dim)
            h = self.attend(blk.band, h, self.bcos, self.bsin).view(b, t, k, cfg.dim).transpose(1, 2)
        masks = []
        for i, (dec, (a, e)) in enumerate(zip(net.dec, net.edges)):
            y = dec[4](dec[3](dec[2](dec[1](rms(h[:, i], dec[0])))))
            masks.append(y.view(b, t, e - a, cfg.channels, 2, cfg.stems))
        return torch.cat(masks, 2).permute(0, 5, 3, 2, 1, 4).contiguous()


def features(net: StemsNet, mix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(B, C, N) -> features (B, T, F, C, 2), spec (B, C, F, T) complex, scale (B, 1, 1)."""
    b = mix.shape[0]
    scale = mix.reshape(b, -1).std(-1).clamp_min(1e-5).view(b, 1, 1)
    spec = net.stft(mix / scale)
    return torch.view_as_real(spec).permute(0, 3, 2, 1, 4).contiguous(), spec, scale


def from_masks(net: StemsNet, masks: torch.Tensor, spec: torch.Tensor, scale: torch.Tensor, n: int) -> torch.Tensor:
    est = torch.view_as_complex(masks.contiguous()) * spec.unsqueeze(1)
    est = est + (spec.unsqueeze(1) - est.sum(1, keepdim=True)) / net.cfg.stems
    return net.istft(est, n) * scale.unsqueeze(1)


def sdr(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10((b ** 2).sum() / max(((a - b) ** 2).sum(), 1e-30)))


def fixture_mix(seed: int) -> np.ndarray:
    """A made-up hardstyle chunk (our own generators: nothing licensed in it), 4 s stereo."""
    from ownstems.mixer import MixConfig, Mixer

    class NoCatalog:  # the generated song needs no catalog
        catalog = type("C", (), {"select": staticmethod(lambda **_: [])})()

    m = Mixer(NoCatalog(), MixConfig(seconds=4.0, song_catalog={"vocals": 0.0, "other": 0.0}))
    rng = np.random.default_rng(seed)
    for _ in range(20):
        ex = m._song(rng)
        if np.sqrt(np.mean(ex.mix ** 2)) > 1e-3:
            return ex.mix.astype(np.float32)
    raise SystemExit("no audible generated chunk")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net = net_from_checkpoint(ck).eval()
    frames = CHUNK // net.cfg.hop + 1
    core = Core(net, frames).eval()

    mix = torch.from_numpy(fixture_mix(args.seed)).unsqueeze(0)  # (1, 2, N)
    with torch.no_grad():
        ref = net(mix)
        feats, spec, scale = features(net, mix)
        masks = core(feats)
        mine = from_masks(net, masks, spec, scale, CHUNK)
    s_rewrite = sdr(mine.numpy(), ref.numpy())
    print(f"rewrite vs the model: {s_rewrite:.1f} dB SDR, max |diff| {float((mine - ref).abs().max()):.2e}")
    if s_rewrite < 80:
        raise SystemExit("the rewrite does not match the model")

    onnx_path = args.out / f"{args.name}.onnx"
    torch.onnx.export(core, (feats,), str(onnx_path), opset_version=17, input_names=["features"],
                      output_names=["masks"], dynamo=False, do_constant_folding=True)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    om = torch.from_numpy(sess.run(["masks"], {"features": feats.numpy()})[0])
    via_onnx = from_masks(net, om, spec, scale, CHUNK)
    s_onnx = sdr(via_onnx.numpy(), ref.numpy())
    print(f"ONNX vs the model: {s_onnx:.1f} dB SDR, max |diff| {float((via_onnx - ref).abs().max()):.2e}")
    if s_onnx < 60:
        raise SystemExit("the ONNX file does not match the model")

    digest = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    contract = {
        "name": args.name, "stems": list(STEMS), "rate": RATE, "chunk": CHUNK, "frames": frames, "n_fft": net.cfg.n_fft,
        "hop": net.cfg.hop, "bins": net.cfg.n_fft // 2 + 1, "channels": net.cfg.channels,
        "input": {"name": "features", "shape": [1, frames, net.cfg.n_fft // 2 + 1, net.cfg.channels, 2]},
        "output": {"name": "masks", "shape": [1, net.cfg.stems, net.cfg.channels, net.cfg.n_fft // 2 + 1, frames, 2]},
        "window": "hann, periodic", "center": "reflect", "scale": "std of the chunk, unbiased, min 1e-5",
        "checkpoint": {"step": ck.get("step"), "config": ck["config"]}, "onnx_sha256": digest,
        "checks": {"rewrite_sdr_db": round(s_rewrite, 1), "onnx_sdr_db": round(s_onnx, 1)},
    }
    (args.out / f"{args.name}.json").write_text(json.dumps(contract, indent=1) + "\n")
    # The fixture: little-endian float32, the mix (2 x N) then the stems (5 x 2 x N), as the model makes them.
    blob = np.concatenate([mix[0].numpy().ravel(), ref[0].numpy().ravel()]).astype("<f4")
    (args.out / f"{args.name}-fixture.bin").write_bytes(blob.tobytes())
    (args.out / f"{args.name}-fixture.json").write_text(json.dumps({
        "chunk": CHUNK, "channels": 2, "stems": list(STEMS), "layout": "mix (2, N) then stems (5, 2, N), float32 LE",
        "scale": float(scale), "seed": args.seed, "model_sha256": digest}, indent=1) + "\n")
    print(f"{onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB, sha256 {digest[:16]}...), {frames} frames a chunk")


if __name__ == "__main__":
    main()
