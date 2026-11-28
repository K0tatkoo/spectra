"""Does a model call wide stereo "vocals"? The owner's songs, only the passages where the app's
vocals lane is silent (> 20 dB under the mix) and the music is at least half its usual level,
fed to each model as they are, with their side turned down step by step, and in mono. Whatever
lands in vocals there is a leak. v5 put 64 % of these passages in vocals, 4 % in mono
(train/STEMS.md, "Why v5's vocals take everything"). Listening and diagnosis only: the owner's
songs are never training data.

    python tools/probe_width.py --songs D:/stems-clean/listen-stems-v5 --app D:/synthsplit/hardstyle-renders \\
        --ckpt v4=D:/stems-clean/runs/v4/best.pt --ckpt v6=D:/stems-clean/runs/v6/best.pt --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ownstems import RATE, STEMS  # noqa: E402
from ownstems.model import net_from_checkpoint, separate  # noqa: E402
from compare_listen import safe  # noqa: E402

STEPS = (("as is", 0.0), ("side -3 dB", -3.0), ("side -6 dB", -6.0), ("side -10 dB", -10.0), ("mono", None))


def passages(songs: Path, app: Path, splitter: str, per_song: int, seconds: float) -> list[np.ndarray]:
    w = int(seconds * RATE)
    out = []
    for d in sorted(p for p in songs.iterdir() if (p / "mix.wav").exists()):
        vox_path = app / safe(d.name) / f"vocals_without_synth_{splitter}.wav"
        if not vox_path.exists():
            continue
        mix = sf.read(d / "mix.wav", dtype="float32", always_2d=True)[0].T
        vox = sf.read(vox_path, dtype="float32", always_2d=True)[0].mean(1)
        rows = []
        for i in range(min(mix.shape[1], len(vox)) // w):
            m = float(np.mean(mix[:, i * w:(i + 1) * w] ** 2)) + 1e-12
            rows.append((10 * np.log10(float(np.mean(vox[i * w:(i + 1) * w] ** 2)) / m + 1e-12), m, i))
        if not rows:
            continue
        med = np.median([r[1] for r in rows])
        for _, _, i in sorted((r for r in rows if r[0] < -20 and r[1] >= 0.5 * med), key=lambda r: r[0])[:per_song]:
            out.append(mix[:, i * w:(i + 1) * w].astype(np.float64))
    return out


def side(x: np.ndarray, db: float | None) -> np.ndarray:
    m, s = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2
    s = s * (0.0 if db is None else 10 ** (db / 20))
    return np.stack([m + s, m - s])


def width_db(x: np.ndarray) -> float:
    x = signal.sosfilt(signal.butter(4, 300, "highpass", fs=RATE, output="sos"), x, axis=-1)
    m, s = x[0] + x[1], x[0] - x[1]
    return 10 * np.log10((np.mean(s ** 2) + 1e-15) / (np.mean(m ** 2) + 1e-15))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--songs", type=Path, required=True, help="a listen folder: one sub-folder per song with mix.wav")
    ap.add_argument("--app", type=Path, required=True, help="the app's renders of the same songs")
    ap.add_argument("--splitter", default="hs-last")
    ap.add_argument("--ckpt", action="append", required=True, help="label=path (repeatable)")
    ap.add_argument("--per-song", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    nets = {}
    for spec in args.ckpt:
        label, path = spec.split("=", 1)
        nets[label] = net_from_checkpoint(torch.load(path, map_location="cpu", weights_only=False)).eval().to(args.device)
    clips = passages(args.songs, args.app, args.splitter, args.per_song, args.seconds)
    print(f"{len(clips)} vocal-free passages of {args.seconds:.0f} s; width (side vs mid above 300 Hz) "
          f"median {np.median([width_db(x) for x in clips]):.1f} dB")

    @torch.inference_mode()
    def shares(net, x):
        est = separate(net, torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), chunk_s=4.0).numpy()
        f, _, z = signal.stft(est.mean(1), RATE, nperseg=4096, noverlap=2048)
        return (np.abs(z[:, (f >= 300) & (f < 16000)]) ** 2).sum((1, 2))

    labels = list(nets)
    print("% of 0.3-16 kHz in vocals per model, then each model's synth and drums")
    table = {}
    for name, db in STEPS:
        acc = {l: np.zeros(len(STEMS)) for l in labels}
        for x in clips:
            y = side(x, db)
            for l, net in nets.items():
                acc[l] += shares(net, y)
        sh = {l: a / a.sum() * 100 for l, a in acc.items()}
        table[name] = {l: {s: round(float(v), 1) for s, v in zip(STEMS, sh[l])} for l in labels}
        print(f"  {name:12} vocals " + " / ".join(f"{sh[l][0]:3.0f}" for l in labels)
              + "   synth " + " / ".join(f"{sh[l][1]:3.0f}" for l in labels)
              + "   drums " + " / ".join(f"{sh[l][4]:3.0f}" for l in labels) + f"   ({' / '.join(labels)})",
              flush=True)
    if args.json:
        args.json.write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
