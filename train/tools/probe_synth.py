"""Does a model know a real synth when it hears one? The app's synth lane of the owner's songs
(StemgenRT + the hs-last splitter: mostly the synth alone, with some artefacts) fed to each model on
its own, then with the app's drums under it, then the whole mix, in the passages where that synth
is loudest. If the synth alone already goes to "other" or drums, the model doesn't know that kind
of synth; if it only goes once the drums or the rest join, the model loses it in the mix.
The app renders its lanes in mono, so "synth alone" and "synth + drums" are mono; the mix is stereo.
Listening and diagnosis only: the owner's songs are never training data.

    python tools/probe_synth.py --songs C:/stems-listen/listen-stems-v6 --app D:/synthsplit/hardstyle-renders \\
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
from compare_listen import app_files, safe  # noqa: E402

LO, HI = 200.0, 8000.0


def read(p: Path) -> np.ndarray:
    x = sf.read(p, dtype="float32", always_2d=True)[0].T
    return np.repeat(x[:1], 2, 0) if x.shape[0] == 1 else x[:2]


def windows(songs: list[Path], app_roots: list[Path], splitter: str, per_song: int, seconds: float):
    """Per song, the windows where the app's synth is loudest against the mix: (name, t, synth, drums, mix)."""
    w = int(seconds * RATE)
    out = []
    for d in songs:
        app_dir = next((r / safe(d.name) for r in app_roots if (r / safe(d.name)).exists()), None)
        if app_dir is None:
            continue
        f = app_files(app_dir, splitter)
        syn, drm, mix = read(f["synth"]), read(f["drums"]), read(d / "mix.wav")
        n = min(syn.shape[1], drm.shape[1], mix.shape[1])
        rows = []
        for i in range(n // w):
            s = float(np.mean(syn[:, i * w:(i + 1) * w] ** 2))
            m = float(np.mean(mix[:, i * w:(i + 1) * w] ** 2)) + 1e-12
            rows.append((s / m, i))
        for _, i in sorted(rows, reverse=True)[:per_song]:
            sl = slice(i * w, (i + 1) * w)
            out.append((d.name, i * seconds, syn[:, sl].astype(np.float64), drm[:, sl].astype(np.float64),
                        mix[:, sl].astype(np.float64)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--songs", action="append", type=Path, required=True, help="listen folders with <song>/mix.wav")
    ap.add_argument("--app", action="append", type=Path, required=True)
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
    songs = sorted(p for root in args.songs for p in root.iterdir() if (p / "mix.wav").exists())
    clips = windows(songs, args.app, args.splitter, args.per_song, args.seconds)
    print(f"{len(clips)} windows of {args.seconds:.0f} s from {len(songs)} songs, where the app's synth is loudest")

    @torch.inference_mode()
    def lanes(net, x):
        """The model's lanes' energy in the band."""
        est = separate(net, torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), chunk_s=4.0).numpy()
        f, _, z = signal.stft(est.mean(1), RATE, nperseg=4096, noverlap=2048)
        e = np.abs(z[:, (f >= LO) & (f < HI)]) ** 2
        return e.sum((1, 2))

    tests = {"synth alone": lambda s, d, m: s, "synth + drums": lambda s, d, m: s + d,
             "the whole mix": lambda s, d, m: m}
    table: dict = {}
    print(f"% of {LO / 1000:g}-{HI / 1000:g} kHz in each lane (all windows summed)")
    print(f"  {'fed':16}{'model':>6}" + "".join(f"{s:>8}" for s in STEMS))
    for tn, fn in tests.items():
        for l, net in nets.items():
            acc = np.zeros(len(STEMS))
            for _, _, s, d, m in clips:
                x = fn(s, d, m)
                x = x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * 0.1
                acc += lanes(net, x)
            sh = acc / acc.sum() * 100
            table.setdefault(tn, {})[l] = {s: round(float(v), 1) for s, v in zip(STEMS, sh)}
            print(f"  {tn:16}{l:>6}" + "".join(f"{v:8.0f}" for v in sh), flush=True)
    last = list(nets)[-1]
    print(f"\n{last}, synth alone, per song (synth / other / vocals / drums %):")
    per: dict = {}
    for name, t, s, d, m in clips:
        x = s / (np.sqrt(np.mean(s ** 2)) + 1e-9) * 0.1
        e = lanes(nets[last], x)
        per.setdefault(name, np.zeros(len(STEMS)))
        per[name] += e
    for name, e in per.items():
        sh = e / e.sum() * 100
        print(f"  {name[:50]:50} {sh[1]:4.0f} {sh[2]:4.0f} {sh[0]:4.0f} {sh[4]:4.0f}")
    table["per_song_synth_alone"] = {k: {s: round(float(v / e.sum() * 100), 1) for s, v in zip(STEMS, e)} for k, e in per.items()}
    if args.json:
        args.json.write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
