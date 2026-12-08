"""The file model: a band-split transformer that separates a stereo mix into five stems.

Shaped after BS-RoFormer (band-split, then attention along time and across
bands, rotary positions), written here from the idea, small enough to train
on CPUs and later to run on the iPhone's Neural Engine:

1. STFT of the stereo mix (2048-point, hop 512 at 44.1 kHz).
2. The bins are cut into mel-spaced bands, narrow in the bass (3 bins = 64 Hz,
   so a kick and a bass note land in different bands) and wide at the top.
   Each band's real and imaginary parts, both channels, go through its own
   small linear layer to one feature vector: a (bands × frames) grid.
3. Blocks of attention: first along time within each band (the file model sees
   both sides of every moment), then across the bands within each frame.
4. Each band's own head turns its vector back into a complex mask per stem,
   channel and bin. A complex mask can fix phase as well as level.
5. Mixture consistency: whatever the five masks leave over (or take twice) is
   shared out equally, so the stems always sum to the mix exactly.

The mix is normalised by its own level going in and scaled back coming out,
so a quiet and a loud master look alike to the network.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from . import RATE, STEMS


@dataclass
class ModelConfig:
    dim: int = 64          # feature size of each band token
    blocks: int = 6        # each = attention along time + attention across bands
    heads: int = 4
    ffn: int = 2           # feed-forward width, as a multiple of dim
    bands: int = 48
    head_hidden: int = 128  # mask head's hidden size per band
    n_fft: int = 2048
    hop: int = 512
    stems: int = len(STEMS)
    channels: int = 2
    # The live model (train/STEMS.md, "live1"): attention along time sees only the past, at most `context`
    # frames back (0: everything earlier in the chunk). The STFT still centres each frame, so the model hears
    # 1024 samples past a frame's middle: with the inverse STFT's overlap, about 46 ms of latency in all.
    causal: bool = False
    context: int = 0
    # live2: frames the FIRST block's time attention may also look ahead (the other blocks stay causal, so the
    # look-ahead does not add up through the stack). Each frame of it adds a hop (11.6 ms) of latency.
    ahead: int = 0

    @staticmethod
    def preset(name: str) -> "ModelConfig":
        return {
            "tiny": ModelConfig(dim=48, blocks=4, heads=4, bands=40, head_hidden=96),
            "small": ModelConfig(),
            "base": ModelConfig(dim=96, blocks=8, heads=6, bands=56, head_hidden=192),
        }[name]


def band_edges(n_fft: int, bands: int, rate: int = RATE, min_width: int = 3) -> list[tuple[int, int]]:
    """Mel-spaced [start, end) bin ranges covering every bin once, each at least min_width wide."""
    bins = n_fft // 2 + 1
    mel_top = 2595 * math.log10(1 + (rate / 2) / 700)
    hz = [700 * (10 ** (mel_top * i / bands / 2595) - 1) for i in range(bands + 1)]
    edges = [0]
    for f in hz[1:-1]:
        e = max(int(round(f / (rate / n_fft))), edges[-1] + min_width)
        edges.append(e)
    edges.append(bins)
    # Pushing narrow bass bands up can crowd the top: drop edges that end too close to it.
    while len(edges) > 2 and edges[-1] - edges[-2] < min_width:
        edges.pop(-2)
    return list(zip(edges[:-1], edges[1:]))


class RMSNorm(nn.RMSNorm):
    """nn.RMSNorm whose weight follows the input's dtype. Under bf16 autocast a layer's input comes in bf16, and a
    float32 weight sends F.rms_norm down its composite path: float32 copies, a power, a mean and two products, each a
    pass over the activations, forward and backward. A bf16 copy of the weight keeps it on the fused kernel, most of
    what made a bf16 training step 1.5x faster (train/STEMS.md, "Fewer small kernels"). In float32 it is
    nn.RMSNorm exactly: the same weights, state dict and exports."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if w is not None and w.dtype != x.dtype:
            w = w.to(x.dtype)
        return F.rms_norm(x, self.normalized_shape, w, self.eps)


class Rotary(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        self.register_buffer("inv", 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)), persistent=False)

    def forward(self, n: int, device) -> torch.Tensor:
        """(n, dim / 2) complex: e^(i * position * frequency)."""
        f = torch.outer(torch.arange(n, device=device, dtype=self.inv.dtype), self.inv)
        return torch.polar(torch.ones_like(f), f)


def rope(x: torch.Tensor, cis: torch.Tensor) -> torch.Tensor:
    """Rotates each (even, odd) pair of x (..., n, dim) by its position's angle: one complex multiply, in float32
    (complex numbers have no bf16; under bf16 autocast x comes in bf16 and goes back out so)."""
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2).contiguous())
    return torch.view_as_real(xc * cis).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    """Pre-norm self-attention with rotary positions, then a pre-norm feed-forward."""

    def __init__(self, dim: int, heads: int, ffn: int):
        super().__init__()
        self.heads = heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.rot = Rotary(dim // heads)
        self.norm2 = RMSNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ffn * dim), nn.GELU(), nn.Linear(ffn * dim, dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:  # (N, L, D)
        n, l, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, l, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        cis = self.rot(l, x.device)
        y = F.scaled_dot_product_attention(rope(q, cis), rope(k, cis), v, attn_mask=mask)
        x = x + self.proj(y.transpose(1, 2).reshape(n, l, d))
        return x + self.ff(self.norm2(x))

    def stream(self, x: torch.Tensor, cache: dict, context: int, ahead: int = 0,
               flush: bool = False) -> torch.Tensor:  # (N, L, D): the next L frames
        """Causal attention over the next frames of a stream, the earlier frames' keys and values kept in `cache`
        (before rotation: positions count from the oldest one kept, so they stay as small as in training).

        With `ahead` (the first block of a look-ahead model) a frame is answered only once `ahead` later frames
        have come in: the call returns the frames it can answer, oldest first (none at the very start), and keeps
        the rest waiting in the cache. `flush` answers those at the end of the stream with what future there is,
        as the network does at the end of a chunk."""
        n, l, d = x.shape
        if l:
            q, k, v = self.qkv(self.norm1(x)).view(n, l, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
                q, x = torch.cat([cache["q"], q], 2), torch.cat([cache["x"], x], 1)
        else:
            q, k, v, x = cache["q"], cache["k"], cache["v"], cache["x"]
        m, p = k.shape[2], q.shape[2]   # keys kept; frames waiting for an answer (the newest p of them)
        a = p if flush else max(0, p - ahead)
        first = m - p                   # the oldest waiting frame, as an index into the kept keys
        keep = max(0, first + a - (context - 1))  # the next frame to answer reaches context - 1 back
        cache["k"], cache["v"] = k[:, :, keep:], v[:, :, keep:]
        cache["q"], cache["x"] = q[:, :, a:], x[:, a:]
        if a == 0:
            return x[:, :0]
        cis = self.rot(m, x.device)
        back = torch.arange(first, first + a, device=x.device)[:, None] - torch.arange(m, device=x.device)[None, :]
        y = F.scaled_dot_product_attention(rope(q[:, :, :a], cis[first:first + a]), rope(k, cis), v,
                                           attn_mask=(back >= -ahead) & (back < context))
        x = x[:, :a] + self.proj(y.transpose(1, 2).reshape(n, a, d))
        return x + self.ff(self.norm2(x))


def causal_mask(t: int, context: int, device, ahead: int = 0) -> torch.Tensor:
    """(t, t) bool, True where frame i may attend to frame j: j <= i + ahead, and less than `context` frames back."""
    i = torch.arange(t, device=device)
    back = i[:, None] - i[None, :]
    allowed = back >= -ahead
    if context > 0:
        allowed &= back < context
    return allowed


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, ahead: int = 0):
        super().__init__()
        self.cfg = cfg
        self.ahead = ahead  # frames this block's time attention looks ahead (a live model's first block)
        self.time = Attention(cfg.dim, cfg.heads, cfg.ffn)
        self.band = Attention(cfg.dim, cfg.heads, cfg.ffn)

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # (B, K, T, D)
        b, k, t, d = h.shape
        mask = causal_mask(t, self.cfg.context, h.device, self.ahead) if self.cfg.causal else None
        h = self.time(h.reshape(b * k, t, d), mask).view(b, k, t, d)
        h = h.transpose(1, 2).reshape(b * t, k, d)
        h = self.band(h).view(b, t, k, d).transpose(1, 2)
        return h.contiguous()

    def stream(self, h: torch.Tensor, cache: dict, context: int,
               flush: bool = False) -> torch.Tensor:  # (B, K, T, D): the next T frames in, the frames answered out
        b, k, t, d = h.shape
        h = self.time.stream(h.reshape(b * k, t, d), cache, context, self.ahead, flush)
        t = h.shape[1]
        if t == 0:  # a look-ahead block still waiting for the frames it needs
            return h.view(b, k, 0, d)
        h = h.view(b, k, t, d).transpose(1, 2).reshape(b * t, k, d)
        h = self.band(h).view(b, t, k, d).transpose(1, 2)
        return h.contiguous()


class StemsNet(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        self.edges = band_edges(cfg.n_fft, cfg.bands)
        per_bin = cfg.channels * 2  # real and imaginary of each channel
        self.enc = nn.ModuleList(
            nn.Sequential(RMSNorm((b - a) * per_bin), nn.Linear((b - a) * per_bin, cfg.dim)) for a, b in self.edges)
        self.blocks = nn.ModuleList(Block(cfg, cfg.ahead if i == 0 else 0) for i in range(cfg.blocks))
        self.dec = nn.ModuleList(
            nn.Sequential(RMSNorm(cfg.dim), nn.Linear(cfg.dim, cfg.head_hidden), nn.Tanh(),
                          nn.Linear(cfg.head_hidden, 2 * (b - a) * per_bin * cfg.stems), nn.GLU(-1))
            for a, b in self.edges)
        self.register_buffer("window", torch.hann_window(cfg.n_fft), persistent=False)

    def stft(self, x: torch.Tensor) -> torch.Tensor:
        """(..., N) -> complex (..., F, T)"""
        lead = x.shape[:-1]
        s = torch.stft(x.reshape(-1, x.shape[-1]), self.cfg.n_fft, self.cfg.hop, window=self.window,
                       return_complex=True)
        return s.view(*lead, *s.shape[-2:])

    def istft(self, s: torch.Tensor, n: int) -> torch.Tensor:
        lead = s.shape[:-2]
        x = torch.istft(s.reshape(-1, *s.shape[-2:]), self.cfg.n_fft, self.cfg.hop, window=self.window, length=n)
        return x.view(*lead, n)

    def forward(self, mix: torch.Tensor) -> torch.Tensor:
        """mix (B, C, N) -> stems (B, S, C, N), summing to the mix."""
        cfg = self.cfg
        b, c, n = mix.shape
        scale = mix.reshape(b, -1).std(-1).clamp_min(1e-5).view(b, 1, 1)
        spec = self.stft(mix / scale)                             # (B, C, F, T)
        t = spec.shape[-1]
        feats = torch.view_as_real(spec).permute(0, 3, 2, 1, 4)    # (B, T, F, C, 2)
        h = torch.stack([enc(feats[:, :, a:e].reshape(b, t, -1)) for enc, (a, e) in zip(self.enc, self.edges)], 1)
        for blk in self.blocks:
            h = blk(h)
        masks = [dec(h[:, i]).view(b, t, e - a, c, 2, cfg.stems) for i, (dec, (a, e)) in enumerate(zip(self.dec, self.edges))]
        mask = torch.cat(masks, 2).permute(0, 5, 3, 2, 1, 4).float().contiguous()  # (B, S, C, F, T, 2), float32
        est = torch.view_as_complex(mask) * spec.unsqueeze(1)
        est = est + (spec.unsqueeze(1) - est.sum(1, keepdim=True)) / cfg.stems
        return self.istft(est, n) * scale.unsqueeze(1)

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def net_from_checkpoint(ckpt: dict, weights: str = "ema") -> StemsNet:
    net = StemsNet(ModelConfig(**ckpt["config"]))
    net.load_state_dict(ckpt[weights])
    return net


@torch.no_grad()
@torch.inference_mode()
def separate(net: StemsNet, mix: torch.Tensor, chunk_s: float = 8.0, overlap: float = 0.25) -> torch.Tensor:
    """A whole song: (C, N) -> (S, C, N), in overlapping chunks blended with a linear fade.

    The song stays on the CPU; each chunk goes to the network's device and back.
    Inference mode: with autograd on, every chunk's activations stayed alive.
    A live model (cfg.causal) is run as it would stream instead: `separate_streaming`."""
    if net.cfg.causal:
        return separate_streaming(net, mix, chunk_s=chunk_s)
    c, n = mix.shape
    chunk = int(chunk_s * RATE)
    dev = next(net.parameters()).device
    mix = mix.cpu()
    if n <= chunk:
        return net(mix.unsqueeze(0).to(dev))[0].cpu()
    step = int(chunk * (1 - overlap))
    fade = chunk - step
    ramp = torch.ones(chunk)
    ramp[:fade] = torch.linspace(0, 1, fade + 2)[1:-1]
    ramp[-fade:] = torch.linspace(1, 0, fade + 2)[1:-1]
    out = torch.zeros(net.cfg.stems, c, n)
    weight = torch.zeros(n)
    starts = list(range(0, n - chunk, step)) + [n - chunk]
    for s in starts:
        w = ramp.clone()
        if s == 0:
            w[:fade] = 1
        if s == starts[-1]:
            w[-fade:] = 1
        out[..., s:s + chunk] += net(mix[None, :, s:s + chunk].to(dev))[0].cpu() * w
        weight[s:s + chunk] += w
    return out / weight.clamp_min(1e-8)


@torch.no_grad()
@torch.inference_mode()
def separate_streaming(net: StemsNet, mix: torch.Tensor, block: int = 64, **_) -> torch.Tensor:
    """A live model (cfg.causal) over a whole song exactly as it runs on a stream: frame by frame, each frame's
    time attention reaching `context` frames back through a cache of keys and values (Attention.stream). Frames
    go through `block` at a time, which gives the same masks as one at a time.

    Latency: frame t is centred on sample t·hop and needs the samples up to t·hop + n_fft/2, and output sample i
    is finished by the frames up to (i + n_fft/2) / hop, so each output sample is made from the music before it
    and n_fft samples after it (2048: 46 ms). Only the song's first n_fft/2 samples see reflect padding.
    A look-ahead model (cfg.ahead) answers frame t once frame t + ahead is in: ahead × hop more (4: 93 ms).

    The level: the network's input is the spectrum over the standard deviation of the last 4 s received (in
    training, of the whole 4 s chunk), and the masks go onto the spectrum as it is. The encoder's RMSNorm
    normalises each band of each frame, so the level only matters where a band is near silence.

    Unlike training's 4 s chunks, a stream has no chunk start: the deeper layers' keys carry more than 4 s of
    past (up to blocks × context frames). The mask's `context` limit keeps each layer's own reach as trained."""
    cfg = net.cfg
    context = cfg.context or 345  # a model trained without a limit: as far back as its 4 s chunks reached
    dev = next(net.parameters()).device
    real = next(net.parameters()).dtype
    c, n = mix.shape
    mix = mix.to(real).cpu()
    spec = net.stft(mix.to(dev))  # (C, F, T)
    t_all = spec.shape[-1]
    est_all = torch.zeros(cfg.stems, c, spec.shape[1], t_all, dtype=spec.dtype)
    caches = [{} for _ in net.blocks]
    half, past = cfg.n_fft // 2, 4 * RATE
    done = 0  # frames answered so far (behind the frames received by the first block's look-ahead)

    def answer(h: torch.Tensor, flush: bool = False):
        nonlocal done
        for blk, cache in zip(net.blocks, caches):
            h = blk.stream(h, cache, context, flush)
            if h.shape[2] == 0:  # the first block is still waiting for its look-ahead: nothing to pass on yet
                return
        t = h.shape[2]
        sp = spec[..., done:done + t]
        masks = [dec(h[:, i]).view(1, t, e - a, c, 2, cfg.stems) for i, (dec, (a, e)) in enumerate(zip(net.dec, net.edges))]
        mask = torch.cat(masks, 2).permute(0, 5, 3, 2, 1, 4).contiguous()[0]  # (S, C, F, T, 2)
        est = torch.view_as_complex(mask) * sp.unsqueeze(0)
        est = est + (sp.unsqueeze(0) - est.sum(0, keepdim=True)) / cfg.stems
        est_all[..., done:done + t] = est.cpu()
        done += t

    for t0 in range(0, t_all, block):
        t1 = min(t_all, t0 + block)
        end = min(n, (t1 - 1) * cfg.hop + half)  # the samples received when the block's last frame is complete
        scale = mix[:, max(0, end - past):end].std().clamp_min(1e-5).item()
        feats = torch.view_as_real(spec[..., t0:t1] / scale).permute(2, 1, 0, 3)[None]  # (1, T, F, C, 2)
        t = t1 - t0
        answer(torch.stack([enc(feats[:, :, a:e].reshape(1, t, -1)) for enc, (a, e) in zip(net.enc, net.edges)], 1))
    if done < t_all:  # the song's last frames: what future there is (the network does the same at a chunk's end)
        answer(torch.zeros(1, len(net.edges), 0, cfg.dim, device=dev, dtype=real), flush=True)
    assert done == t_all, (done, t_all)
    win = torch.hann_window(cfg.n_fft, dtype=real)
    return torch.stack([torch.istft(e, cfg.n_fft, cfg.hop, window=win, length=n) for e in est_all])  # a stem at a time
