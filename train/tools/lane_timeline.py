"""One song over time: per 5-s block, each lane's share of the power in a band, for the app and each model, and
the mix's level. Where a passage goes (a piano intro, a drop, a horn solo) when the summaries can't say.

    python tools/lane_timeline.py "One Chance" "v9f=C:/stems-listen/listen-new-v9f,v6=C:/stems-listen/listen-new-v6" \
        D:/synthsplit/new-music-renders 250,16000

The song is found by a piece of its folder name; the app's renders by the same name (compare_listen.safe)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, soundfile as sf
from ownstems import RATE, STEMS
from compare_listen import app_files, safe
BLK = 5 * RATE
LO, HI = (float(v) for v in (sys.argv[4] if len(sys.argv) > 4 else "30,16000").split(","))
from scipy import signal
SOS = signal.butter(4, [LO, HI], "bandpass", fs=RATE, output="sos")
def pw(p):
    x = sf.read(p, dtype="float32", always_2d=True)[0].mean(1).astype(np.float64)
    x = signal.sosfilt(SOS, x)
    k = len(x) // BLK
    return (x[:k * BLK].reshape(k, BLK) ** 2).mean(1)
def find(root, key):
    return next(d for d in Path(root).iterdir() if key.lower() in d.name.lower() and (d / "mix.wav").exists())
for key, roots, app in ((sys.argv[1], sys.argv[2].split(","), Path(sys.argv[3])),):
    models = {}
    for spec in roots:
        lab, root = spec.split("=")
        models[lab] = find(root, key)
    d0 = next(iter(models.values()))
    af = app_files(app / safe(d0.name), "hs-last")
    lanes = {"app": [pw(af[s]) for s in STEMS]}
    for lab, d in models.items():
        lanes[lab] = [pw(d / f"{s}.wav") for s in STEMS]
    mix = pw(d0 / "mix.wav")
    k = min(min(len(a) for a in v) for v in lanes.values())
    print(d0.name, f"| {LO:.0f}-{HI:.0f} Hz | per 5 s: mix dB, then per model the lanes' shares v/s/o/b/d (%)")
    print("  time  mixdB  " + "  ".join(f"{l:>15}" for l in lanes))
    for i in range(k):
        row = f"{i * 5 // 60}:{i * 5 % 60:02d}  {10 * np.log10(mix[i] + 1e-12):5.0f}  "
        for l, v in lanes.items():
            p = np.array([a[i] for a in v]); p = p / max(p.sum(), 1e-12) * 100
            row += "  " + "/".join(f"{x:2.0f}" for x in p).rjust(15)
        print(row)
