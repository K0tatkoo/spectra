"""What the file model's trainer needs besides the model: the example stream, the loss, the score.

The stream builds a fresh made-up song for every example (ownstems/mixer.py),
in DataLoader worker processes, each with its own Library and seed. Nothing
is pre-rendered: every step hears songs nobody has heard before.
"""

from __future__ import annotations

import math

import os

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from . import RATE, STEMS
from .mixer import MixConfig, Mixer

# Floor of the per-stem score: a thousandth of the mix's energy (as the synth splitter's).
TAU = 1e-3


class MixStream(IterableDataset):
    """An endless stream of (mix (C, N), stems (S, C, N)) float32 tensors; with `flags` (v11) also a guard
    flag per example: 1.0 for an ordinary example, 0.0 for one built from what the base model never trained on
    (an EDM-processed vocal, a horn beside the vocal, the formant-lead contrast, v12's lead on the vocal's
    melody), where the guard stays off.
    A real song with none of those is 0.75 (live2): v11's guard (> 0.9) skips it, live2's --guard-real takes it."""

    def __init__(self, root, cfg: MixConfig, seed: int, flags: bool = False):
        self.root, self.cfg, self.seed, self.flags = root, cfg, seed, flags

    def __iter__(self):
        from .audio import Library

        info = get_worker_info()
        wid = info.id if info else 0
        torch.set_num_threads(1)
        mixer = Mixer(Library(self.root), self.cfg)
        rng = np.random.default_rng([self.seed, wid])
        while True:
            ex = mixer.example(rng)
            if self.flags:
                new = any(ex.info.get(k) for k in ("edm_vocal", "horn", "contrast", "vocal_lead"))
                flag = 0.0 if new else 0.75 if ex.info.get("real_song") else 1.0
                yield torch.from_numpy(ex.mix), torch.from_numpy(ex.stems), torch.tensor(flag)
            else:
                yield torch.from_numpy(ex.mix), torch.from_numpy(ex.stems)


def worker_init(_):
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def valid_signature(catalog, cfg: MixConfig) -> dict:
    """What a held-out set is drawn from: clips per source in its split, and the draw weights.

    A kept held-out set whose signature no longer matches (a source added, or the
    weights changed) no longer tests what training sees, so the trainer rebuilds it."""
    counts: dict[str, int] = {}
    for c in catalog.clips:
        if c.split == cfg.split:
            counts[c.source] = counts.get(c.source, 0) + 1
    return {"clips": dict(sorted(counts.items())), "weights": dict(sorted(cfg.source_weights.items()))}


def fixed_set(root, cfg: MixConfig, count: int, seed: int) -> dict:
    """A held-out set built once (split=valid) and kept, so every validation scores the same songs."""
    from .audio import Library

    lib = Library(root)
    mixer = Mixer(lib, cfg)
    rng = np.random.default_rng(seed)
    mixes, stems, hardstyle = [], [], []
    for _ in range(count):
        ex = mixer.example(rng)
        mixes.append(torch.from_numpy(ex.mix))
        stems.append(torch.from_numpy(ex.stems))
        hardstyle.append(bool(ex.info.get("generated")))
    return {"mix": torch.stack(mixes), "stems": torch.stack(stems), "hardstyle": torch.tensor(hardstyle),
            "signature": valid_signature(lib.catalog, cfg)}


def vocallead_set(root, seconds: float, count: int, seed: int) -> dict:
    """v12: held-out examples whose synth is a generated lead on the vocal's own melody, doubling or answering it
    (Mixer._vocal_lead), to score how vocals and synth come apart when they play the same notes. Built once and
    kept like the held-out set. {} when no held-out vocal sings a clear melody."""
    from .audio import Library

    lib = Library(root)
    cfg = MixConfig(seconds=seconds, split="valid", vocal_lead=1.0, generated_song=0.0, real_song=0.0,
                    gen_growl=0.0, absent={**MixConfig().absent, "vocals": 0.0})
    mixer = Mixer(lib, cfg)
    rng = np.random.default_rng(seed)
    mixes, stems = [], []
    for _ in range(count * 20):
        if len(mixes) >= count:
            break
        ex = mixer.example(rng)
        if ex.info.get("vocal_lead"):
            mixes.append(torch.from_numpy(ex.mix))
            stems.append(torch.from_numpy(ex.stems))
    if not mixes:
        return {}
    return {"mix": torch.stack(mixes), "stems": torch.stack(stems), "hardstyle": torch.zeros(len(mixes), dtype=torch.bool)}


def realsong_set(root, seconds: float, count: int, seed: int) -> dict:
    """Held-out real songs (v10): windows of ccMixter uploads whose own parts are mixed in time (the held-out
    uploaders' songs, Mixer._real_song), with no vocal added and no width or widener, so the check is the songs
    as their producers made them. v9's checks fell while the owner's songs got better (train/STEMS.md, "v9
    result"); generated songs and single parts were all they held. {} with no such songs."""
    from .audio import Library

    lib = Library(root)
    cfg = MixConfig(seconds=seconds, split="valid", real_song=1.0, real_song_vocals=0.0, mix_width=0.0, mix_diffuse=0.0)
    mixer = Mixer(lib, cfg)
    if not mixer.songs:
        return {}
    rng = np.random.default_rng(seed)
    mixes, stems = [], []
    for _ in range(count * 3):
        if len(mixes) >= count:
            break
        ex = mixer._real_song(rng)
        if ex is not None:
            mixes.append(torch.from_numpy(ex.mix))
            stems.append(torch.from_numpy(ex.stems))
    if not mixes:
        return {}
    return {"mix": torch.stack(mixes), "stems": torch.stack(stems), "hardstyle": torch.zeros(len(mixes), dtype=torch.bool),
            "songs": len(mixer.songs)}


def leak_set(root, seconds: float, count: int, seed: int) -> dict:
    """Music with no vocals at all, built once and kept like the held-out set: whatever the model
    puts in its vocals lane here is a leak. v5 scored far better than v4 on generated songs and put
    64 % of the owner's vocal-free passages in vocals (train/STEMS.md), so the checkpoint is no
    longer picked on generated-song scores alone.

    - "wide": generated hardstyle without vocals, every stem but bass through its own diffuser and
      the whole mix's side raised 5 dB, the probe that reproduced v5's failure (v4 5 %, v5 61 %).
    - "real": real instrumentals, the parts of one ccMixter upload summed from the start, from the
      held-out side's uploaders only (no model trains on them)."""
    from .audio import Library
    from .mixer import _db, diffuse, diffuser_irs, scale_side

    lib = Library(root)
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    cfg = MixConfig(seconds=seconds, split="valid", song_catalog={"vocals": 0.0, "other": 0.0},
                    mix_width=0.0, mix_diffuse=0.0)
    mixer = Mixer(lib, cfg)
    b = STEMS.index("bass")
    wide = []
    while len(wide) < count:
        ex = mixer._song(rng)
        if not np.any(ex.stems[STEMS.index("synth")]):
            continue
        st = ex.stems.astype(np.float64)
        for i in range(len(STEMS)):
            if i != b and np.any(st[i]):
                st[i] = diffuse(st[i], diffuser_irs(rng), 150.0)
        wide.append(scale_side(st.sum(0), _db(5.0), 150.0))
    uploads: dict[str, list] = {}
    for c in lib.catalog.select(split="valid", source="ccmixter-parts"):
        uploads.setdefault(c.artifact.split("/")[1], []).append(c)
    real = []
    for u in sorted(uploads, key=lambda k: rng.random()):
        parts = uploads[u]
        lens = [c.seconds for c in parts]
        if len(parts) < 2 or min(lens) < 0.95 * max(lens) or min(lens) < 2 * seconds + 10:
            continue
        half = (min(lens) - 5.0) / 2  # one window from each half of the take: few uploads are held out
        for lo in (5.0, 5.0 + half):
            if len(real) >= count:
                break
            start = float(rng.uniform(lo, lo + half - seconds))
            try:
                xs = [lib.open(c, start, seconds) for c in parts]
            except Exception:
                continue
            x = sum(np.repeat(a[:1], 2, 0) if a.shape[0] == 1 else a[:2] for a in xs)[:, :n]
            if x.shape[1] == n and np.sqrt(np.mean(x ** 2)) > 1e-3:
                real.append(x)
    out = {}
    for name, clips in (("wide", wide), ("real", real)):
        if clips:
            x = np.stack(clips)
            x = x / (np.sqrt(np.mean(x ** 2, axis=(1, 2), keepdims=True)) + 1e-9) * 10 ** (-12 / 20)
            out[name] = torch.from_numpy(x.astype(np.float32))
    return out


@torch.no_grad()
def leak_scores(net, leak: dict, batch: int = 4, skip: int = 0) -> dict:
    """Per kind in `leak`: the share (%) of the model's output between 0.3 and 16 kHz that lands in
    the vocals lane, over all its clips (after the first `skip` samples: see validate)."""
    net.eval()
    dev = next(net.parameters()).device
    out = {}
    v = STEMS.index("vocals")
    for name, clips in leak.items():
        energy = torch.zeros(len(STEMS), dtype=torch.float64)
        for i in range(0, len(clips), batch):
            est = net(clips[i:i + batch].to(dev)).float()[..., skip:]
            spec = torch.fft.rfft(est, dim=-1).abs().square()
            f = torch.fft.rfftfreq(est.shape[-1], 1 / RATE).to(dev)
            band = (f >= 300) & (f < 16000)
            energy += spec[..., band].sum((0, 2, 3)).double().cpu()
        out[f"leak_{name}"] = round(float(energy[v] / energy.sum() * 100), 1)
    net.train()
    return out


def synth_set(root, seconds: float, count: int, seed: int) -> dict:
    """Real synths in a mix, built once and kept like the held-out set (v7). v6 sent the owner's real
    anthem leads to "other" and lost synths under the kick (train/STEMS.md, "Where v6's synth goes"),
    and its held-out songs, all made up, could not see it. Each clip: a held-out ccMixter synth or
    synth-FX part (uploaders no model trains on), one window per uploader first (then more), over the drums and
    bass of a generated hardstyle song (no synth of its own, no vocals) at -6 to +3 dB against it; since
    v8 every other clip has a held-out ccMixter producer's drum part in place of the made-up drums.
    Returns {"mix": (K, 2, N), "synth": (K, 2, N), "drums": (K, 2, N)}, or {} with no such parts in the
    catalog. "drums" (v8) is the beat's drum stem as it sits in the mix, for the hats check: v7 gave the
    drums' hats and cymbals to synth (train/STEMS.md, "Where v7's drums go")."""
    from .audio import Library

    lib = Library(root)
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    pool = [c for c in lib.catalog.select(stem="synth", split="valid", source="ccmixter-synth") if c.seconds >= seconds + 1]
    if not pool:
        return {}
    by: dict[str, list] = {}
    for c in pool:
        by.setdefault(c.group, []).append(c)
    order = []
    for k in range(max(len(v) for v in by.values())):  # one per uploader, then a second each, ...
        for g in sorted(by, key=lambda g: rng.random()):
            if k < len(by[g]):
                order.append(by[g][int(rng.permutation(len(by[g]))[k])])
    cfg = MixConfig(seconds=seconds, split="valid", song_catalog={"vocals": 0.0, "other": 0.0}, mix_width=0.0,
                    mix_diffuse=0.0)
    mixer = Mixer(lib, cfg)
    s_i, d_i, b_i = STEMS.index("synth"), STEMS.index("drums"), STEMS.index("bass")
    # ccMixter producers' own drum parts (held-out uploaders): produced, sampled kits like the owner's songs
    # have, where E-GMD and Slakh are played kits. v6 and v7 tell apart only on these (2026-11-30).
    drum_pool = [c for c in lib.catalog.select(stem="drums", split="valid", source="ccmixter-parts") if c.seconds >= seconds]
    mixes, synths, drums = [], [], []
    for c in order * 3:  # few uploaders are held out (10 parts in v7), so up to three windows from each
        if len(mixes) >= count:
            break
        try:
            x = lib.open(c, float(rng.uniform(0, c.seconds - seconds)), seconds)
        except Exception:
            continue
        x = (np.repeat(x[:1], 2, 0) if x.shape[0] == 1 else x[:2]).astype(np.float64)[:, :n]
        if x.shape[1] < n or np.sqrt(np.mean(x ** 2)) < 1e-3:
            continue
        ex = mixer._song(rng)
        dr = ex.stems[d_i].astype(np.float64)
        if len(mixes) % 2 and drum_pool:  # v8: every other clip over held-out produced drums, not made-up ones
            got = mixer._clip_audio(drum_pool[int(rng.integers(len(drum_pool)))], rng, n)
            if got is not None:
                dr = got.astype(np.float64) / (np.sqrt(np.mean(got.astype(np.float64) ** 2)) + 1e-9) \
                    * np.sqrt(np.mean(dr ** 2) + 1e-12)
        beat = dr + ex.stems[b_i].astype(np.float64)
        if not np.any(beat) or not np.any(dr):
            continue
        x = x / np.sqrt(np.mean(x ** 2)) * np.sqrt(np.mean(beat ** 2)) * 10 ** (rng.uniform(-6, 3) / 20)
        mix = x + beat
        g = 10 ** (-12 / 20) / (np.sqrt(np.mean(mix ** 2)) + 1e-9)
        mixes.append(mix * g)
        synths.append(x * g)
        drums.append(dr * g)
    if not mixes:
        return {}
    return {"mix": torch.from_numpy(np.stack(mixes).astype(np.float32)),
            "synth": torch.from_numpy(np.stack(synths).astype(np.float32)),
            "drums": torch.from_numpy(np.stack(drums).astype(np.float32))}


def _top(x: torch.Tensor, lo: float = 6000.0, hi: float = 16000.0) -> torch.Tensor:
    """The STFT of (..., N) in lo..hi Hz (hats, cymbals, a snare's crack)."""
    w = torch.hann_window(2048, device=x.device)
    z = torch.stft(x.reshape(-1, x.shape[-1]), 2048, 512, window=w, return_complex=True)
    f = torch.fft.rfftfreq(2048, 1 / RATE).to(x.device)
    return z[:, (f >= lo) & (f < hi)]


@torch.no_grad()
def synth_scores(net, data: dict, batch: int = 4, skip: int = 0) -> dict:
    """On synth_set: the synth lane's SDR against the real part (floored, as validate's), and the share
    (%) of the part's band (0.2-8 kHz) the model leaves in the synth lane when it plays alone. With the
    beat's drums in the set (v8): "drums_top_sdr", the drum lane's SDR in 6-16 kHz over the whole set,
    and "hats_in_synth", how much of the drums' 6-16 kHz energy the synth lane wrongly holds (%).
    All after the first `skip` samples of each clip (see validate)."""
    net.eval()
    dev = next(net.parameters()).device
    s, d = STEMS.index("synth"), STEMS.index("drums")
    sdr, alone = [], torch.zeros(len(STEMS), dtype=torch.float64)
    top_ref = top_err = hat_leak = 0.0
    for i in range(0, len(data["mix"]), batch):
        mix, ref = data["mix"][i:i + batch], data["synth"][i:i + batch]
        est = net(mix.to(dev)).float().cpu()[..., skip:]
        alone_in = ref
        mix, ref = mix[..., skip:], ref[..., skip:]
        sdr.append(floored_sdr(est[:, s:s + 1], ref.unsqueeze(1), mix)[:, 0])
        if "drums" in data:
            dr = _top(data["drums"][i:i + batch][..., skip:])
            top_ref += float(dr.abs().square().sum())
            top_err += float((_top(est[:, d]) - dr).abs().square().sum())
            hat_leak += float((_top(est[:, s]) - _top(ref)).abs().square().sum())
        est = net(alone_in.to(dev)).float()[..., skip:]
        spec = torch.fft.rfft(est, dim=-1).abs().square()
        f = torch.fft.rfftfreq(est.shape[-1], 1 / RATE).to(dev)
        alone += spec[..., (f >= 200) & (f < 8000)].sum((0, 2, 3)).double().cpu()
    net.train()
    out = {"synth_real_sdr": round(float(torch.cat(sdr).mean()), 2),
           "synth_alone": round(float(alone[s] / alone.sum() * 100), 1)}
    if top_ref > 0:
        out["drums_top_sdr"] = round(10 * math.log10(top_ref / max(top_err, 1e-12)), 2)
        out["hats_in_synth"] = round(hat_leak / top_ref * 100, 1)
    return out


def _mag(x: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    """STFT magnitudes, with a floor of 1e-6 inside the square root.

    Not `.abs()`: its gradient is z * (1 / |z|), and where a generated synth's filter or reverb
    tail decays to denormal floats the reciprocal overflows to inf and 0 * inf gives NaN
    (seen on the server, 2026-11-16: about one batch in ten)."""
    w = torch.hann_window(n_fft, device=x.device)
    z = torch.stft(x.reshape(-1, x.shape[-1]), n_fft, hop, window=w, return_complex=True)
    return (torch.view_as_real(z).square().sum(-1) + 1e-12).sqrt()


RESOLUTIONS = ((2048, 512), (1024, 256), (512, 128))


def est_mags(x: torch.Tensor) -> list[torch.Tensor]:
    """_mag at each of RESOLUTIONS, shaped (*x.shape[:-1], F, T). Worked out once for an estimate and passed to every
    loss taken on it (the truth's, the guard's, the hat loss), its STFTs run and backpropagate once, not three
    times (train/STEMS.md, "Fewer small kernels")."""
    out = []
    for n, h in RESOLUTIONS:
        m = _mag(x, n, h)
        out.append(m.view(*x.shape[:-1], *m.shape[-2:]))
    return out


def stems_loss(est: torch.Tensor, ref: torch.Tensor, mags: list[torch.Tensor] | None = None) -> tuple[torch.Tensor, dict]:
    """L1 on the waveforms plus L1 on multi-resolution STFT magnitudes. est, ref: (B, S, C, N),
    already divided by each mix's level, so loud and quiet songs weigh the same. `mags`: est_mags(est), when
    it is shared with other losses on the same estimate (the same numbers as working them out here).
    The parts come back as detached tensors: float() them when reporting, not every step (each float() waits for
    the GPU to finish)."""
    time = (est - ref).abs().mean()
    mags = est_mags(est) if mags is None else mags
    spec = sum((m - _mag(ref, n, h).view_as(m)).abs().mean() for m, (n, h) in zip(mags, RESOLUTIONS)) / len(RESOLUTIONS)
    return time + spec, {"l1": time.detach(), "stft": spec.detach()}


def hat_band(lo: float = 6000.0, hi: float = 16000.0, n_fft: int = 2048) -> slice:
    """The bins k with lo <= k * RATE / n_fft < hi, as a slice (a boolean mask on the GPU would wait for it)."""
    return slice(math.ceil(lo * n_fft / RATE), math.ceil(hi * n_fft / RATE))


def hat_loss(est: torch.Tensor, ref: torch.Tensor, est_mag: torch.Tensor | None = None,
             lo: float = 6000.0, hi: float = 16000.0) -> torch.Tensor:
    """live2: L1 between the 6-16 kHz STFT magnitudes (hats, cymbals, a snare's crack) of one lane, est and ref
    (B, C, N). live1's drum lane held 38 % of the app's hats against SpectraGateV11's 46 %: the rest went to
    synth. The magnitude is _mag's (safe gradient). `est_mag`: est's 2048-point magnitudes (B, C, F, T) from
    est_mags (RESOLUTIONS[0]), when they are already worked out."""
    band = hat_band(lo, hi)

    def mag(x):
        return _mag(x, 2048, 512)[:, band]

    if est_mag is None:
        e = mag(est)
    else:
        assert RESOLUTIONS[0] == (2048, 512) and est_mag.shape[-2] == 1025, est_mag.shape
        e = est_mag[..., band, :]
    return (e - mag(ref).view_as(e)).abs().mean()


def floored_sdr(est: torch.Tensor, ref: torch.Tensor, mix: torch.Tensor, tau: float = TAU) -> torch.Tensor:
    """Per example and stem, in dB: est, ref (B, S, C, N), mix (B, C, N) -> (B, S).

    The floor (a thousandth of the mix's energy) makes a silent stem scorable: a silent
    answer scores 0 dB, anything else less. A playing stem scores its SDR, capped near +30."""
    floor = tau * mix.square().sum((-2, -1)).unsqueeze(1) + 1e-10
    err = (est - ref).square().sum((-2, -1))
    sig = ref.square().sum((-2, -1))
    return 10 * torch.log10(sig + floor) - 10 * torch.log10(err + floor)


@torch.no_grad()
def validate(net, data: dict, batch: int = 4, skip: int = 0) -> dict:
    """Scores on the held-out set: per stem, over the examples where it plays, the model's SDR and
    what "all of the mix is this stem" would score (the number to beat). Also the mean over the
    generated hardstyle songs alone.

    `skip` (live2): score only after the first `skip` samples of each example. A causal model run on a clip
    starts it with no past, which it never has on a stream; with a warm-up in front it is scored as it runs
    (train/STEMS.md, "live1 result", measured fairly)."""
    net.eval()
    dev = next(net.parameters()).device
    sdr, base = [], []
    for i in range(0, len(data["mix"]), batch):
        mix, stems = data["mix"][i:i + batch], data["stems"][i:i + batch]
        with torch.no_grad():
            est = net(mix.to(dev)).cpu()[..., skip:]
        mix, stems = mix[..., skip:], stems[..., skip:]
        sdr.append(floored_sdr(est, stems, mix))
        base.append(floored_sdr(mix.unsqueeze(1).expand_as(stems), stems, mix))
    sdr, base = torch.cat(sdr), torch.cat(base)
    playing = data["stems"][..., skip:].square().sum((-2, -1)) > 1e-8
    out: dict = {}
    means = []
    for j, s in enumerate(STEMS):
        p = playing[:, j]
        if p.any():
            out[f"{s}_sdr"] = round(float(sdr[p, j].mean()), 2)
            out[f"{s}_mix_sdr"] = round(float(base[p, j].mean()), 2)
            means.append(out[f"{s}_sdr"])
        if (~p).any():
            out[f"{s}_silent_sdr"] = round(float(sdr[~p, j].mean()), 2)
    out["mean_sdr"] = round(sum(means) / len(means), 3) if means else 0.0
    hs = data["hardstyle"]
    if hs.any():
        out["hardstyle_sdr"] = round(float(sdr[hs][playing[hs]].mean()), 2)
    net.train()
    return out
