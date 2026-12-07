"""Exports a live (causal) stems checkpoint to a STREAMING ONNX for the apps' mic and other-apps input.

The file model (tools/export_spectragate.py) takes a whole 4 s chunk. A live model runs on a stream, one STFT frame
(hop 512 = 11.6 ms) at a time, as `separate_streaming` in ownstems/model.py does, and this graph is one such step:

    inputs   features (1, 1, 1025, 2, 2)   the new frame's STFT, of the mix over its level (below)
             cos, sin (1, 96)              the rotary angles of the new frame's position (below): per head,
                                           the 8 angles twice (c0..c7 c0..c7), for each of the 6 heads
             mask     (1, 256)             additive: 0 where a key may be attended to, -1e30 where not; the
                                           last entry is the new frame itself (always 0)
             k0..k7 (56, 6, 16, 255)       each block's time-attention keys of up to 255 earlier frames, one
                                           slot (column) per frame, in any slot order
             v0..v7 (56, 6, 255, 16)       their values, one slot (row) per frame, in the same order
    outputs  masks    (1, 5, 2, 1025, 1, 2)   the new frame's complex masks, as the file model's
             nk0..nk7, nv0..nv7 (56, 6, 1, 16)  the new frame's keys and values, to keep

The app keeps the 255 slots as a ring and writes each new key and value into the oldest slot in place, so no
cache is copied from one frame to the next. That works because the keys are kept ALREADY ROTATED: rotary
positions only matter through the difference between a query's and a key's position, so each frame is rotated
once, by its absolute position, with the angle reduced modulo 2 pi in double precision (an hours-long stream
loses nothing), and the slots' order does not matter. Until the ring has filled, `mask` hides the empty slots.
The model attends 255 frames back plus the frame itself: its trained `context` of 256.

Around the graph the app does what separate_streaming does, frame by frame:

    frame t is centred on stream sample t*512 and needs the samples [t*512 - 1024, t*512 + 1024) (zeros before
    the stream starts), so it is complete once 1024 samples past its centre are in
    scale = std of the last 4 s received (both channels, unbiased), at least 1e-5
    features = STFT(frame) / scale: 2048-point periodic Hann, one-sided
    est[s] = complex(masks[s]) * STFT(frame);  est[s] += (STFT(frame) - sum(est)) / 5   (the RAW spectrum)
    mono = the two channels' average; the inverse STFT overlap-added with the window, over the squared window
    overlap-added: after frame t, the samples [(t-2)*512, (t-1)*512) are final (46 ms behind the input)

This checks the graph against the trained model's own streaming (`separate_streaming`, one frame per step), in
PyTorch and through ONNX Runtime, both with the app's ring and angles emulated here, and writes a fixture for the
apps' tests: a made-up hardstyle stretch (starting with 2048 zeros, so the stream's zero history and the model's
reflect padding agree) and the model's mono stems for it.

    python tools/export_spectragate_live.py --ckpt C:/stems-runs/live2af/best.pt --name SpectraGateLive2a --out C:/stems-runs/live2af

Writes <out>/<name>.onnx, <name>.json (the contract) and <name>-fixture.{json,bin}. Neither belongs in git (the
repository is public): the app build copies the model from a local folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ownstems import RATE, STEMS  # noqa: E402
from ownstems.model import StemsNet, net_from_checkpoint, separate_streaming  # noqa: E402
from export_spectragate import rms, rope, tables  # noqa: E402

NEG = -1e30  # the mask's "may not attend": finite, so no softmax row can turn into NaN


class LiveCore(nn.Module):
    """One streaming step of a causal StemsNet, on its own weights, in ONNX-friendly operations."""

    def __init__(self, net: StemsNet):
        super().__init__()
        cfg = net.cfg
        assert cfg.causal and cfg.ahead == 0, "a live model without look-ahead"
        self.net = net
        self.dh = cfg.dim // cfg.heads
        bc, bs = tables(net.blocks[0].time.rot.inv, len(net.edges))
        self.register_buffer("bcos", bc)
        self.register_buffer("bsin", bs)

    def time_step(self, a, x, cos, sin, mask, kc, vc):
        """x (K, 1, D): one frame of every band. kc, vc (K, H, S, Dh): the kept keys (rotated) and values."""
        n, l, d = x.shape
        q, k, v = a.qkv(rms(x, a.norm1)).view(n, l, 3, a.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        scale = 1 / math.sqrt(self.dh)
        s = torch.cat([q @ kc.transpose(-1, -2), q @ k.transpose(-1, -2)], -1) * scale + mask
        w = torch.softmax(s, -1)
        slots = kc.shape[2]
        y = w[..., :slots] @ vc + w[..., slots:] @ v
        x = x + a.proj(y.transpose(1, 2).reshape(n, l, d))
        ff = a.ff
        return x + ff[2](ff[1](ff[0](rms(x, a.norm2)))), k, v

    def band(self, a, x):
        n, l, d = x.shape
        q, k, v = a.qkv(rms(x, a.norm1)).view(n, l, 3, a.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k = rope(q, self.bcos, self.bsin), rope(k, self.bcos, self.bsin)
        w = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.dh), -1)
        x = x + a.proj((w @ v).transpose(1, 2).reshape(n, l, d))
        ff = a.ff
        return x + ff[2](ff[1](ff[0](rms(x, a.norm2))))

    def forward(self, feats, cos, sin, mask, *cache):
        net, cfg = self.net, self.net.cfg
        blocks = len(net.blocks)
        ks, vs = cache[:blocks], cache[blocks:]
        h = torch.stack([enc[1](rms(feats[:, :, a:e].reshape(1, 1, -1), enc[0]))
                         for enc, (a, e) in zip(net.enc, net.edges)], 1)  # (1, K, 1, D)
        k = h.shape[1]
        new_k, new_v = [], []
        for blk, kc, vc in zip(net.blocks, ks, vs):
            x, nk, nv = self.time_step(blk.time, h.reshape(k, 1, cfg.dim), cos, sin, mask, kc, vc)
            new_k.append(nk)
            new_v.append(nv)
            h = self.band(blk.band, x.view(1, k, cfg.dim)).view(1, k, 1, cfg.dim)
        masks = []
        for i, (dec, (a, e)) in enumerate(zip(net.dec, net.edges)):
            y = dec[4](dec[3](dec[2](dec[1](rms(h[:, i], dec[0])))))
            masks.append(y.view(1, 1, e - a, cfg.channels, 2, cfg.stems))
        return (torch.cat(masks, 2).permute(0, 5, 3, 2, 1, 4).contiguous(), *new_k, *new_v)


def width_groups(widths: list[int], n: int) -> list[tuple[int, int]]:
    """Cuts the bands (their widths rise with frequency) into n contiguous groups, each padded to its widest band,
    with the least padding in all: each group then runs as one batched operation instead of one per band."""
    k = len(widths)
    best = [[math.inf] * (k + 1) for _ in range(n + 1)]
    cut = [[0] * (k + 1) for _ in range(n + 1)]
    best[0][0] = 0
    for g in range(1, n + 1):
        for j in range(1, k + 1):
            for i in range(g - 1, j):
                c = best[g - 1][i] + (j - i) * max(widths[i:j])
                if c < best[g][j]:
                    best[g][j], cut[g][j] = c, i
    out, j = [], k
    for g in range(n, 0, -1):
        out.append((cut[g][j], j))
        j = cut[g][j]
    return out[::-1]


class LiveFast(nn.Module):
    """LiveCore with the same arithmetic in about a quarter of the ONNX operations, which is what a step costs on
    a phone: the per-operation overhead outweighed the sums.

    - The 56 bands' encoders and decoders run as five batched groups of bands of similar width, zero-padded
      (the padding adds nothing: zero inputs, zero weights, and each band's norm still averages over its own width).
    - The rotary turn in "rotate half" form: the projection's q and k columns are reordered within each head,
      evens then odds (the same order for q and k, so every dot product is unchanged), and then
      rope(x) = x * cos + concat(-odd, even) * sin, with `cos`, `sin` (1, 96) = per head c0..c7 c0..c7.
    - The kept keys are stored transposed, (16, 255) per band and head, which makes the scores a plain product.
    - The new frame's own score is a dot product, not a batched one-by-one matrix product."""

    def __init__(self, net: StemsNet, groups: int = 8):
        super().__init__()
        cfg = net.cfg
        assert cfg.causal and cfg.ahead == 0, "a live model without look-ahead"
        self.net = net
        self.d, self.heads, self.dh = cfg.dim, cfg.heads, cfg.dim // cfg.heads
        d, per_bin, bins = cfg.dim, cfg.channels * 2, cfg.n_fft // 2 + 1
        widths = [e - a for a, e in net.edges]
        self.groups = width_groups(widths, groups)
        self.eps = torch.finfo(torch.float32).eps
        flat_in = bins * per_bin
        cols = cfg.channels * 2 * cfg.stems  # a bin's mask values: channel x (re, im) x stem
        offsets, offset = [], 0
        for g, (i, j) in enumerate(self.groups):
            mw = max(widths[i:j])
            wide = mw * per_bin
            idx = torch.full((j - i, wide), flat_in, dtype=torch.long)
            inv = torch.zeros(j - i, 1)
            ew = torch.zeros(j - i, wide)
            em = torch.zeros(j - i, wide, d)
            eb = torch.zeros(j - i, d)
            dw = torch.zeros(j - i, d)
            d1 = torch.zeros(j - i, d, cfg.head_hidden)
            b1 = torch.zeros(j - i, cfg.head_hidden)
            m = mw * cols
            d2 = torch.zeros(j - i, cfg.head_hidden, 2 * m)
            b2 = torch.zeros(j - i, 2 * m)
            for r, band in enumerate(range(i, j)):
                a, e = net.edges[band]
                n_in, n_out = (e - a) * per_bin, (e - a) * cols
                idx[r, :n_in] = torch.arange(a * per_bin, e * per_bin)
                inv[r] = 1.0 / n_in
                enc, dec = net.enc[band], net.dec[band]
                ew[r, :n_in] = enc[0].weight
                em[r, :n_in] = enc[1].weight.T
                eb[r] = enc[1].bias
                dw[r] = dec[0].weight
                d1[r] = dec[1].weight.T
                b1[r] = dec[1].bias
                w2, bb = dec[3].weight.T, dec[3].bias  # (hidden, 2 * n_out): GLU's value half, then its gate half
                d2[r, :, :n_out], d2[r, :, m:m + n_out] = w2[:, :n_out], w2[:, n_out:]
                b2[r, :n_out], b2[r, m:m + n_out] = bb[:n_out], bb[n_out:]
            for name, t in (("idx", idx), ("inv", inv), ("ew", ew), ("em", em), ("eb", eb), ("dw", dw), ("d1", d1),
                            ("b1", b1), ("d2", d2), ("b2", b2)):
                self.register_buffer(f"g{g}_{name}", t)
            offsets.append((offset, m))
            offset += (j - i) * m
        # Where each mask value of the output (1, S, C, F, 1, 2) sits in the groups' outputs, end to end.
        where = torch.zeros(cfg.stems, cfg.channels, bins, 2, dtype=torch.long)
        for g, (i, j) in enumerate(self.groups):
            off, m = offsets[g]
            for r, band in enumerate(range(i, j)):
                a, e = net.edges[band]
                for f in range(a, e):
                    for c in range(cfg.channels):
                        for k in range(2):
                            for s in range(cfg.stems):
                                where[s, c, f, k] = off + r * m + (((f - a) * cfg.channels + c) * 2 + k) * cfg.stems + s
        self.register_buffer("where", where.view(-1))
        # Within each head, evens then odds: pair p of a head lands on p and p + Dh/2.
        dh = self.dh
        order = torch.cat([torch.cat([torch.arange(h * dh, (h + 1) * dh, 2), torch.arange(h * dh + 1, (h + 1) * dh, 2)])
                           for h in range(self.heads)])
        for b, blk in enumerate(net.blocks):
            for kind, a in (("t", blk.time), ("b", blk.band)):
                w = a.qkv.weight.T  # (D, 3D): q | k | v
                self.register_buffer(f"b{b}{kind}_qkv", torch.cat([w[:, :d][:, order], w[:, d:2 * d][:, order], w[:, 2 * d:]], 1).contiguous())
                self.register_buffer(f"b{b}{kind}_proj", a.proj.weight.T.contiguous())
        bc, bs = tables(net.blocks[0].time.rot.inv, len(net.edges))  # (K, Dh/2): the bands' own positions
        self.register_buffer("bcos", bc.repeat(1, 2 * self.heads))
        self.register_buffer("bsin", bs.repeat(1, 2 * self.heads))

    def norm(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def project(self, b, kind, a, x, cos, sin):
        d, n = self.d, x.shape[0]
        z = self.norm(x, a.norm1.weight) @ getattr(self, f"b{b}{kind}_qkv")  # (K, 3D), q and k evens-then-odds
        qk = z[:, :2 * d].reshape(n, 2 * self.heads, 2, self.dh // 2)  # q's heads, then k's: (even, odd) halves
        turned = torch.cat([-qk[:, :, 1], qk[:, :, 0]], -1).reshape(n, 2 * d)
        qk = z[:, :2 * d] * torch.cat([cos, cos], -1) + turned * torch.cat([sin, sin], -1)
        return qk[:, :d], qk[:, d:], z[:, 2 * d:]

    def finish(self, b, kind, a, x, y):
        x = x + y @ getattr(self, f"b{b}{kind}_proj")
        ff = a.ff
        return x + ff[2](ff[1](ff[0](self.norm(x, a.norm2.weight))))

    def forward(self, feats, cos, sin, mask, *cache):
        net, cfg = self.net, self.net.cfg
        blocks, kk, h_, dh = len(net.blocks), len(net.edges), self.heads, self.dh
        ks, vs = cache[:blocks], cache[blocks:]
        flat = torch.cat([feats.reshape(-1), feats.new_zeros(1)])
        parts = []
        for g in range(len(self.groups)):
            x = flat[getattr(self, f"g{g}_idx")]  # (n, wide)
            x = x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) * getattr(self, f"g{g}_inv") + self.eps) * getattr(self, f"g{g}_ew")
            parts.append((x.unsqueeze(1) @ getattr(self, f"g{g}_em")).squeeze(1) + getattr(self, f"g{g}_eb"))
        x = torch.cat(parts, 0)  # (K, D)
        scale = 1 / math.sqrt(dh)
        new_k, new_v = [], []
        for b, (blk, kc, vc) in enumerate(zip(net.blocks, ks, vs)):
            q, k, v = self.project(b, "t", blk.time, x, cos, sin)
            q, k, v = q.view(kk, h_, 1, dh), k.view(kk, h_, 1, dh), v.view(kk, h_, 1, dh)
            s = torch.cat([q @ kc, (q * k).sum(-1, keepdim=True)], -1) * scale + mask  # kc (K, H, Dh, slots)
            w = torch.softmax(s, -1)
            slots = vc.shape[2]
            y = w[..., :slots] @ vc + w[..., slots:] * v
            x = self.finish(b, "t", blk.time, x, y.reshape(kk, self.d))
            new_k.append(k)
            new_v.append(v)
            q, k, v = self.project(b, "b", blk.band, x, self.bcos, self.bsin)
            q, k, v = (t.view(kk, h_, dh).transpose(0, 1) for t in (q, k, v))  # (H, K, Dh)
            w = torch.softmax(q @ k.transpose(-1, -2) * scale, -1)
            x = self.finish(b, "b", blk.band, x, (w @ v).transpose(0, 1).reshape(kk, self.d))
        outs = []
        for g, (i, j) in enumerate(self.groups):
            hg = self.norm(x[i:j], getattr(self, f"g{g}_dw"))
            z = torch.tanh((hg.unsqueeze(1) @ getattr(self, f"g{g}_d1")).squeeze(1) + getattr(self, f"g{g}_b1"))
            y = (z.unsqueeze(1) @ getattr(self, f"g{g}_d2")).squeeze(1) + getattr(self, f"g{g}_b2")
            m = y.shape[1] // 2
            outs.append((y[:, :m] * torch.sigmoid(y[:, m:])).reshape(-1))
        masks = torch.cat(outs)[self.where].view(1, cfg.stems, cfg.channels, cfg.n_fft // 2 + 1, 1, 2)
        return (masks, *new_k, *new_v)


def wide(c: np.ndarray, heads: int) -> np.ndarray:
    """(1, Dh/2) angles' cos or sin -> (1, D): twice per head, for every head (LiveFast's input)."""
    return np.tile(c, (1, 2 * heads))


def angles(t: int, inv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """cos, sin (1, Dh/2) of frame t's rotary angles, reduced modulo 2 pi in double precision."""
    a = np.mod(float(t) * inv.astype(np.float64), 2 * math.pi)
    return np.cos(a).astype(np.float32)[None], np.sin(a).astype(np.float32)[None]


def stream(step, net: StemsNet, mix: np.ndarray, inv: np.ndarray, keys_t: bool = True) -> np.ndarray:
    """The app's loop, emulated: mix (2, N) -> mono stems (5, N'), N' = the samples final when the stream ends.

    `step(feats, cos, sin, mask, ks, vs) -> (masks, nks, nvs)` runs one frame, in PyTorch or ONNX Runtime. The kept
    keys are (K, H, Dh, slots) with `keys_t` (LiveFast, the ONNX file), (K, H, slots, Dh) without (LiveCore)."""
    cfg = net.cfg
    n_fft, hop, half = cfg.n_fft, cfg.hop, cfg.n_fft // 2
    slots = cfg.context - 1
    k = len(net.edges)
    dh = cfg.dim // cfg.heads
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)  # periodic Hann
    n = mix.shape[1]
    padded = np.concatenate([np.zeros((2, half)), mix.astype(np.float64)], 1)  # stream sample i = padded[i + half]
    ks = [np.zeros((k, cfg.heads, dh, slots) if keys_t else (k, cfg.heads, slots, dh), np.float32) for _ in net.blocks]
    vs = [np.zeros((k, cfg.heads, slots, dh), np.float32) for _ in net.blocks]
    filled, w = 0, 0
    frames = (n - half) // hop + 1  # frames complete by the stream's end: t*hop + half <= n
    ola = np.zeros((cfg.stems, frames * hop + n_fft))
    wsum = np.zeros(frames * hop + n_fft)
    past = 4 * RATE
    for t in range(frames):
        end = t * hop + half
        seg = mix[:, max(0, end - past):end].astype(np.float64)
        scale = max(float(seg.std(ddof=1)) if seg.size > 1 else 0.0, 1e-5)
        frame = padded[:, t * hop:t * hop + n_fft] * win  # (2, n_fft): stream samples [t*hop - half, t*hop + half)
        spec = np.fft.rfft(frame, axis=1)  # (2, bins)
        feats = np.stack([spec.real, spec.imag], -1).transpose(1, 0, 2)[None, None] / scale  # (1, 1, F, C, 2)
        cos, sin = angles(t, inv)
        mask = np.full((1, slots + 1), NEG, np.float32)
        mask[0, slots] = 0
        if filled:
            idx = (w - 1 - np.arange(filled)) % slots  # the filled slots
            mask[0, idx] = 0
        masks, nks, nvs = step(feats.astype(np.float32), cos, sin, mask, ks, vs)
        for b in range(len(net.blocks)):
            if keys_t:
                ks[b][:, :, :, w] = nks[b][:, :, 0]
            else:
                ks[b][:, :, w] = nks[b][:, :, 0]
            vs[b][:, :, w] = nvs[b][:, :, 0]
        w = (w + 1) % slots
        filled = min(filled + 1, slots)
        m = masks[0, ..., 0, 0] + 1j * masks[0, ..., 0, 1]  # (S, C, F)
        est = m * spec[None]
        est = est + (spec[None] - est.sum(0, keepdims=True)) / cfg.stems
        mono = est.mean(1)  # (S, F)
        y = np.fft.irfft(mono, n_fft, axis=1) * win  # (S, n_fft)
        ola[:, t * hop:t * hop + n_fft] += y
        wsum[t * hop:t * hop + n_fft] += win * win
    done = frames * hop - half  # final after frame t: the stream samples before (t + 1) * hop - half
    return (ola[:, half:half + done] / wsum[half:half + done]).astype(np.float32)


def fixture_mix(seed: int, seconds: float) -> np.ndarray:
    """A made-up hardstyle stretch (our own generators: nothing licensed in it), stereo, led in by 2048 zeros."""
    from ownstems.mixer import MixConfig, Mixer

    class NoCatalog:
        catalog = type("C", (), {"select": staticmethod(lambda **_: [])})()

    m = Mixer(NoCatalog(), MixConfig(seconds=seconds, song_catalog={"vocals": 0.0, "other": 0.0}))
    rng = np.random.default_rng(seed)
    for _ in range(20):
        ex = m._song(rng)
        if np.sqrt(np.mean(ex.mix ** 2)) > 1e-3:
            return np.concatenate([np.zeros((2, 2048), np.float32), ex.mix.astype(np.float32)], 1)
    raise SystemExit("no audible generated stretch")


def under_mix(est: np.ndarray, ref: np.ndarray, mix_mono: np.ndarray) -> float:
    """The worst stem's error, in dB under the mix: an SDR would only measure float rounding on a near-silent stem."""
    return min(float(10 * np.log10((mix_mono ** 2).sum() / max(((e - r) ** 2).sum(), 1e-30))) for e, r in zip(est, ref))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--seconds", type=float, default=8.0, help="the fixture's length: past 255 frames, so the ring wraps")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net = net_from_checkpoint(ck).eval()
    cfg = net.cfg
    core, fast = LiveCore(net).eval(), LiveFast(net).eval()
    inv = net.blocks[0].time.rot.inv.numpy()
    blocks, k, dh, slots = len(net.blocks), len(net.edges), cfg.dim // cfg.heads, cfg.context - 1

    mix = fixture_mix(args.seed, args.seconds)
    ref = separate_streaming(net, torch.from_numpy(mix), block=1).numpy().mean(1)  # (S, N): the model's own stream

    def torch_step(module, widen):
        def step(feats, cos, sin, mask, ks, vs):
            if widen:
                cos, sin = wide(cos, cfg.heads), wide(sin, cfg.heads)
            out = module(*[torch.from_numpy(x) for x in (feats, cos, sin, mask, *ks, *vs)])
            out = [o.numpy() for o in out]
            return out[0], out[1:1 + blocks], out[1 + blocks:]
        return step

    checks = {}
    span = None
    for label, module, widen in (("the streaming step (as model.py)", core, False), ("the fast step", fast, True)):
        t0 = time.time()
        mine = stream(torch_step(module, widen), net, mix, inv, keys_t=widen)
        span = mine.shape[1]
        checks[label] = under_mix(mine, ref[:, :span], mix.mean(0)[:span])
        print(f"{label} vs the model's own stream ({time.time() - t0:.1f} s): worst stem's error "
              f"{checks[label]:.1f} dB under the mix, max |diff| {float(np.abs(mine - ref[:, :span]).max()):.2e}")
        if checks[label] < 70:
            raise SystemExit(f"{label} does not match the model")

    onnx_path = args.out / f"{args.name}.onnx"
    names_in = ["features", "cos", "sin", "mask"] + [f"k{b}" for b in range(blocks)] + [f"v{b}" for b in range(blocks)]
    names_out = ["masks"] + [f"nk{b}" for b in range(blocks)] + [f"nv{b}" for b in range(blocks)]
    ex = (torch.zeros(1, 1, cfg.n_fft // 2 + 1, cfg.channels, 2), torch.ones(1, cfg.dim), torch.zeros(1, cfg.dim),
          torch.zeros(1, slots + 1), *[torch.zeros(k, cfg.heads, dh, slots) for _ in range(blocks)],
          *[torch.zeros(k, cfg.heads, slots, dh) for _ in range(blocks)])
    torch.onnx.export(fast, ex, str(onnx_path), opset_version=17, input_names=names_in, output_names=names_out,
                      dynamo=False, do_constant_folding=True)
    import onnx
    import onnxruntime as ort
    nodes = len(onnx.load(str(onnx_path)).graph.node)

    def ort_session(threads: int):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        return ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    sess = ort_session(1)

    def ort_step(feats, cos, sin, mask, ks, vs):
        feed = {"features": feats, "cos": wide(cos, cfg.heads), "sin": wide(sin, cfg.heads), "mask": mask}
        feed.update({f"k{b}": ks[b] for b in range(blocks)})
        feed.update({f"v{b}": vs[b] for b in range(blocks)})
        out = sess.run(names_out, feed)
        return out[0], out[1:1 + blocks], out[1 + blocks:]

    via = stream(ort_step, net, mix, inv)
    checks["onnx"] = under_mix(via, ref[:, :span], mix.mean(0)[:span])
    print(f"ONNX ({nodes} operations) vs the model's own stream: worst stem's error {checks['onnx']:.1f} dB under the "
          f"mix, max |diff| {float(np.abs(via - ref[:, :span]).max()):.2e}")
    if checks["onnx"] < 70:
        raise SystemExit("the ONNX file does not match the model")

    # A rough speed figure on this machine (the phone's is measured in the app).
    feeds = {"features": np.zeros((1, 1, cfg.n_fft // 2 + 1, 2, 2), np.float32), "cos": np.ones((1, cfg.dim), np.float32),
             "sin": np.zeros((1, cfg.dim), np.float32), "mask": np.zeros((1, slots + 1), np.float32)}
    feeds.update({f"k{b}": np.random.default_rng(b).standard_normal((k, cfg.heads, dh, slots)).astype(np.float32)
                  for b in range(blocks)})
    feeds.update({f"v{b}": np.random.default_rng(b).standard_normal((k, cfg.heads, slots, dh)).astype(np.float32)
                  for b in range(blocks)})
    speed = {}
    for threads in (1, 2, 4):
        s = ort_session(threads)
        for _ in range(5):
            s.run(names_out, feeds)
        t0 = time.perf_counter()
        reps = 100
        for _ in range(reps):
            s.run(names_out, feeds)
        speed[threads] = (time.perf_counter() - t0) / reps * 1000
        print(f"  {threads} thread(s): {speed[threads]:.2f} ms a frame (a frame is {1000 * cfg.hop / RATE:.1f} ms)")

    digest = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    contract = {
        "name": args.name, "kind": "live, one frame a call", "stems": list(STEMS), "rate": RATE, "n_fft": cfg.n_fft,
        "hop": cfg.hop, "bins": cfg.n_fft // 2 + 1, "channels": cfg.channels, "blocks": blocks, "bands": k,
        "heads": cfg.heads, "head_dim": dh, "context": cfg.context, "slots": slots,
        "rotary_inv": [float(x) for x in inv], "mask_off": NEG, "operations": nodes,
        "inputs": {"features": [1, 1, cfg.n_fft // 2 + 1, cfg.channels, 2], "cos": [1, cfg.dim], "sin": [1, cfg.dim],
                   "mask": [1, slots + 1], "k0..": [k, cfg.heads, dh, slots], "v0..": [k, cfg.heads, slots, dh]},
        "cos_sin": "cos/sin of the frame's 8 rotary angles (position x rotary_inv, mod 2 pi): per head c0..c7 c0..c7, "
                   "for each of the 6 heads",
        "outputs": {"masks": [1, cfg.stems, cfg.channels, cfg.n_fft // 2 + 1, 1, 2], "nk0..": [k, cfg.heads, 1, dh],
                    "nv0..": [k, cfg.heads, 1, dh]},
        "window": "hann, periodic", "scale": "std of the last 4 s received, both channels, unbiased, min 1e-5",
        "latency_samples": cfg.n_fft, "checkpoint": {"step": ck.get("step"), "config": ck["config"], "name": ck.get("name")},
        "onnx_sha256": digest, "checks_db_under_mix": {k_: round(v, 1) for k_, v in checks.items()},
        "ms_per_frame_here": {str(t): round(v, 2) for t, v in speed.items()},
    }
    (args.out / f"{args.name}.json").write_text(json.dumps(contract, indent=1) + "\n")
    # The fixture: little-endian float32, the mix (2 x N), then the model's mono stems (5 x N) from its own stream.
    blob = np.concatenate([mix.ravel(), ref.ravel()]).astype("<f4")
    (args.out / f"{args.name}-fixture.bin").write_bytes(blob.tobytes())
    (args.out / f"{args.name}-fixture.json").write_text(json.dumps({
        "samples": int(mix.shape[1]), "channels": 2, "stems": list(STEMS), "lead_zeros": 2048,
        "layout": "mix (2, N) then mono stems (5, N) from separate_streaming(block=1), float32 LE",
        "final_samples": int(span), "seed": args.seed, "model_sha256": digest}, indent=1) + "\n")
    print(f"{onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB, sha256 {digest[:16]}...)")


if __name__ == "__main__":
    main()
