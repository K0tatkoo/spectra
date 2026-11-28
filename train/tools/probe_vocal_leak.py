"""Which trait of a real song makes a model call music "vocals"? Music with no vocals at all is fed to
the model, changed one way at a time, and the table shows how much of it lands in the vocals lane
(everything there is a leak). v5 put 65 % of the owner's instrumental passages in vocals where v4
put 11 % and both scored well on generated songs (train/STEMS.md, "v5 result").

Three kinds of vocal-free music, 8 s each:
- generated hardstyle (the trainer's own generator, no catalog vocals or "other");
- catalog mixes (Slakh, E-GMD, GuitarSet... as the trainer mixes them, held-out side, no vocals,
  none of the sources indexed after v5);
- real instrumentals: the parts of one ccMixter upload summed, a real recording of a song without
  its singer (ccmixter-parts, which no model up to v5 trained on).

Each goes through: nothing; a 16 kHz low-pass (the top end an MP3 keeps); an MP3 round trip at
libsndfile's default quality and at a low one (codec damage, not only a filter); a loud clipped
master (+6 dB into a soft clipper: the mix itself distorted, which training never does); clipped
and then MP3 (a typical released and ripped song); a room reverb over the whole mix; a noise floor.

    python tools/probe_vocal_leak.py --root D:/stems-clean --ckpt v4=D:/stems-clean/runs/v4/best.pt \\
        --ckpt v5=D:/stems-clean/runs/v5/best.pt --device cuda
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ownstems import RATE, STEMS  # noqa: E402
from ownstems.audio import Library  # noqa: E402
from ownstems.mixer import Mixer, MixConfig, _reverb, lowpass_sos  # noqa: E402
from ownstems.model import net_from_checkpoint, separate  # noqa: E402

NEW_SOURCES = ("ccmixter-parts", "guitar-techs", "rendered-instruments")
SECONDS = 8.0


def mp3(x: np.ndarray, level: float | None = None) -> np.ndarray:
    """An MP3 round trip, trimmed or padded to length; `level` is libsndfile's compression level
    (0 best, 1 worst), None its default."""
    b = io.BytesIO()
    kw = {} if level is None else {"compression_level": level}
    sf.write(b, x.T.astype(np.float32), RATE, format="MP3", **kw)
    b.seek(0)
    y = sf.read(b, always_2d=True, dtype="float32")[0].T
    return y[:, :x.shape[-1]] if y.shape[-1] >= x.shape[-1] else np.pad(y, ((0, 0), (0, x.shape[-1] - y.shape[-1])))


def clipped(x: np.ndarray, db: float = 6.0) -> np.ndarray:
    p = float(np.max(np.abs(x))) + 1e-9
    return np.tanh(x / p * 10 ** (db / 20)) * 0.95


def noise(x: np.ndarray, r, db: float = -50.0) -> np.ndarray:
    w = r.standard_normal(x.shape)
    pink = signal.lfilter([0.049922, -0.095993, 0.050613, -0.004408], [1, -2.494956, 2.017265, -0.522189], w, axis=-1)
    pink *= 10 ** (db / 20) * np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(pink ** 2)) + 1e-12)
    return x + pink


VARIANTS = {
    "as is": lambda x, r: x,
    "low-passed 16 kHz": lambda x, r: signal.sosfilt(lowpass_sos(np.random.default_rng(0), 16000), x, axis=-1),
    "MP3, default quality": lambda x, r: mp3(x),
    "MP3, low quality": lambda x, r: mp3(x, 0.9),
    "clipped master (+6 dB)": lambda x, r: clipped(x),
    "clipped, then MP3": lambda x, r: mp3(clipped(x)),
    "reverb over the mix": lambda x, r: _reverb(x, r),
    "noise floor -50 dB": noise,
}


def level(x: np.ndarray, db: float = -12.0) -> np.ndarray:
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * 10 ** (db / 20)


def real_instrumentals(root: Path, count: int, rng) -> list[np.ndarray]:
    """The parts of one ccMixter upload summed from the start: songs as their makers played them,
    without the voice. Uploads whose parts differ in length by over 5 % are skipped (not one take)."""
    raw = root / "sources" / "instruments-raw"
    by_upload = defaultdict(list)
    for line in (raw / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("source") == "ccmixter":
            by_upload[r["upload_id"]].append(raw / r["file"])
    uploads = [u for u, fs in by_upload.items() if len(fs) >= 3]
    out = []
    for u in rng.permutation(uploads):
        if len(out) >= count:
            break
        try:
            parts = [sf.read(f, dtype="float32", always_2d=True) for f in by_upload[u]]
        except Exception:
            continue
        if any(rate != RATE for _, rate in parts):
            continue
        lens = [len(x) for x, _ in parts]
        n = int(SECONDS * RATE)
        if min(lens) < 0.95 * max(lens) or min(lens) < n + 10 * RATE:
            continue
        start = int(rng.uniform(5 * RATE, min(lens) - n))
        mix = sum((x if x.shape[1] == 2 else np.repeat(x[:, :1], 2, 1))[start:start + n].T for x, _ in parts)
        if np.sqrt(np.mean(mix ** 2)) < 1e-3:
            continue
        out.append(np.asarray(mix, np.float64))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="label=path (repeatable)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--clips", type=int, default=16)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    nets = {}
    for spec in args.ckpt:
        label, path = spec.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        nets[label] = net_from_checkpoint(ck).eval().to(args.device)

    lib = Library(args.root)
    zero = {s: 0.0 for s in NEW_SOURCES}
    gen_mixer = Mixer(lib, MixConfig(seconds=SECONDS, split="valid", song_catalog={"vocals": 0.0, "other": 0.0}))
    absent = {"vocals": 1.0, "synth": 0.3, "other": 0.2, "bass": 0.2, "drums": 0.2}
    cat_mixer = Mixer(lib, MixConfig(seconds=SECONDS, split="valid", absent=absent, source_weights=zero),
                      generators=False)
    rng = np.random.default_rng(2026)
    sets = {
        "generated hardstyle, no vocals": [level(gen_mixer._song(rng).mix.astype(np.float64))
                                           for _ in range(args.clips)],
        "catalog mixes, no vocals": [level(cat_mixer.example(rng).mix.astype(np.float64)) for _ in range(args.clips)],
        "real instrumentals (ccMixter parts summed)": [level(x) for x in real_instrumentals(args.root, args.clips, rng)],
    }

    @torch.inference_mode()
    def shares(net, x: np.ndarray) -> np.ndarray:
        est = separate(net, torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), chunk_s=4.0).numpy()
        return (est.astype(np.float64) ** 2).sum((1, 2))

    table: dict = {}
    labels = list(nets)
    last = labels[-1]
    for name, clips in sets.items():
        print(f"\n{name}, {len(clips)} x {SECONDS:.0f} s: % of all their energy in the vocals lane per model,"
              f" and {last}'s other lanes")
        print(f"  {'variant':26}" + "".join(f"{'vox ' + l:>9}" for l in labels)
              + "".join(f"{s[:6] + ' ' + last:>11}" for s in STEMS if s != "vocals"))
        for vn, fn in VARIANTS.items():
            acc = {l: np.zeros(len(STEMS)) for l in labels}
            for k, x in enumerate(clips):
                y = level(fn(x, np.random.default_rng(k)))
                for l, net in nets.items():
                    acc[l] += shares(net, y)
            sh = {l: a / a.sum() * 100 for l, a in acc.items()}
            table.setdefault(name, {})[vn] = {l: {s: round(float(v), 1) for s, v in zip(STEMS, sh[l])} for l in labels}
            print(f"  {vn:26}" + "".join(f"{sh[l][0]:9.0f}" for l in labels)
                  + "".join(f"{sh[last][j]:11.0f}" for j, s in enumerate(STEMS) if s != "vocals"), flush=True)
    if args.json:
        args.json.write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
