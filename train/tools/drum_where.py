"""What leaks into and out of a model's drums on the owner's songs, and where vocals and synth split.

The owner on v7 (train/STEMS.md, "v7 by ear"): drums leak a bit more than before nearly everywhere, and
on One Chance synth and vocals split each other. The lanes always sum to the mix, so this checks
both ways a drum lane can be wrong, and the vocal/synth split:

- "hats": frames where the app's drums carry the top band (6-16 kHz: hats, cymbals, the snare's
  crack), i.e. the app's drums hold >= 60 % of it and it is within 30 dB of its loud end. How the
  model splits that band. Drums giving it to synth is drums leaking out.
- "breaks": frames with music but no drums in the app (its drums > 30 dB under their loud end, the
  mix within 20 dB of its loud end): breakdowns, intros. The model's drum lane there is something
  else leaking in. Its share of the mix (the app's own share as the floor) and which lane the app
  gives those frames, so the leak can be named.
- "pulse": how much a lane's onsets (rises in 200 Hz-16 kHz, frame to frame) follow the app's drum
  onsets, as a correlation over the frames where the app's drums play. A synth lane full of hats
  pulses with the drums; the app's own synth lane gives the baseline (a rhythmic synth pulses too).
- "vs": over half-second blocks where the app's vocals + synth play (200 Hz-8 kHz, within 15 dB of
  their loud end), the vocals' part of vocals + synth. "split" = the share of blocks where neither
  holds 75 %, "flips/min" = how often the louder one changes; both for the app as well.

    python tools/drum_where.py --app D:/synthsplit/hardstyle-renders --app D:/synthsplit/new-music-renders \\
        --model v7=C:/stems-listen/listen-stems-v7,C:/stems-listen/listen-new-v7 --model v6=...

The app (StemgenRT + the hs-last splitter) is the reference, not the truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ownstems import RATE, STEMS  # noqa: E402
from compare_listen import app_files, safe  # noqa: E402

HOP = 1024
BANDS = {"full": (30.0, 16000.0), "top": (6000.0, 16000.0), "voc": (200.0, 8000.0), "on": (200.0, 16000.0)}
BLOCK = int(0.5 * RATE / HOP)
D, S, V = STEMS.index("drums"), STEMS.index("synth"), STEMS.index("vocals")


def bands(path: Path) -> dict[str, np.ndarray]:
    x = sf.read(path, dtype="float32", always_2d=True)[0].mean(1)
    f, _, z = signal.stft(x, RATE, nperseg=4096, noverlap=4096 - HOP, boundary=None, padded=False)
    p = np.abs(z) ** 2
    return {k: p[(f >= lo) & (f < hi)].sum(0) for k, (lo, hi) in BANDS.items()}


def db(p):
    return 10 * np.log10(p + 1e-12)


def onset(p: np.ndarray) -> np.ndarray:
    return np.maximum(np.diff(db(p), prepend=db(p[:1])), 0)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-12))


def pct(v):
    return {st: round(float(x), 1) for st, x in zip(STEMS, v)}


def song(d: Path, app_roots: list[Path], splitter: str) -> dict | None:
    app_dir = next((r / safe(d.name) for r in app_roots if (r / safe(d.name)).exists()), None)
    if app_dir is None:
        return None
    files = app_files(app_dir, splitter)
    As = [bands(files[s]) for s in STEMS]
    Ps = [bands(d / f"{s}.wav") for s in STEMS]
    m = min(len(x["full"]) for x in As + Ps)
    A = {k: np.stack([x[k][:m] for x in As]) for k in BANDS}
    P = {k: np.stack([x[k][:m] for x in Ps]) for k in BANDS}
    r: dict = {}
    fr = HOP / RATE

    top = A["top"].sum(0)
    hat = (A["top"][D] >= 0.6 * top) & (db(top) > np.percentile(db(top), 90) - 30)
    r["hat_s"] = round(float(hat.sum() * fr), 0)
    if hat.sum() >= 40:
        r["hats"] = pct(P["top"][:, hat].sum(1) / P["top"][:, hat].sum() * 100)

    dr, mix = db(A["full"][D]), db(A["full"].sum(0))
    brk = (dr < np.percentile(dr, 90) - 30) & (mix > np.percentile(mix, 90) - 20)
    r["break_s"] = round(float(brk.sum() * fr), 0)
    if brk.sum() >= 86:
        r["break_drums"] = round(float(P["full"][D, brk].sum() / P["full"][:, brk].sum() * 100), 2)
        r["break_drums_top"] = round(float(P["top"][D, brk].sum() / max(P["top"][:, brk].sum(), 1e-30) * 100), 2)
        r["break_drums_app"] = round(float(A["full"][D, brk].sum() / A["full"][:, brk].sum() * 100), 2)
        r["break_app_lanes"] = pct(A["full"][:, brk].sum(1) / A["full"][:, brk].sum() * 100)
        lvl = db(P["full"][D]) - db(P["full"].sum(0))
        r["break_drums_db"] = round(float(np.median(lvl[brk])), 1)

    play = dr > np.percentile(dr, 90) - 20
    if play.sum() >= 86:
        ref = onset(A["on"][D])[play]
        r["pulse"] = {st: round(corr(onset(P["on"][i])[play], ref), 3) for i, st in enumerate(STEMS)}
        r["pulse_app"] = {st: round(corr(onset(A["on"][i])[play], ref), 3) for i, st in enumerate(STEMS) if i != D}

    k = m // BLOCK
    blk = lambda x: x[:k * BLOCK].reshape(k, BLOCK).sum(1)  # noqa: E731
    av, as_, pv, ps = blk(A["voc"][V]), blk(A["voc"][S]), blk(P["voc"][V]), blk(P["voc"][S])
    act = db(av + as_) > np.percentile(db(av + as_), 90) - 15
    if act.sum() >= 20:
        def split(v, s):
            q = (v / np.maximum(v + s, 1e-30))[act]
            lead = q >= 0.5
            return (round(float(((q > 0.25) & (q < 0.75)).mean() * 100), 0),
                    round(float(np.sum(lead[1:] != lead[:-1]) / (act.sum() * 0.5 / 60)), 1),
                    round(float(q.mean() * 100), 0))
        r["vs"] = dict(zip(("split", "flips", "vocals_pct"), split(pv, ps)))
        r["vs_app"] = dict(zip(("split", "flips", "vocals_pct"), split(av, as_)))
        r["vs_s"] = round(float(act.sum() * 0.5), 0)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", action="append", type=Path, required=True, help="the app's renders (repeatable)")
    ap.add_argument("--model", action="append", required=True, help="label=dir[,dir...] of tools/separate.py output")
    ap.add_argument("--splitter", default="hs-last")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    res: dict = {}
    for spec in args.model:
        label, dirs = spec.split("=", 1)
        res[label] = {}
        for root in dirs.split(","):
            for d in sorted(p for p in Path(root).iterdir() if (p / "mix.wav").exists()):
                r = song(d, args.app, args.splitter)
                if r:
                    res[label][d.name] = r
                    print(f"  {label} {d.name[:40]}", file=sys.stderr)
    labels = list(res)
    names = list(res[labels[0]])

    print("HATS: where the app's drums carry 6-16 kHz, the share each model's lanes take (drums / synth / other / vocals)")
    print(f"  {'song':40}" + "".join(f"{l:>18}" for l in labels))
    for n in names:
        row = [res[l].get(n, {}).get("hats") for l in labels]
        if any(row):
            print(f"  {n[:40]:40}" + "".join(f"{x['drums']:6.0f}/{x['synth']:3.0f}/{x['other']:3.0f}/{x['vocals']:3.0f}" if x else f"{'':18}" for x in row))
    print("  all (by seconds)" + " " * 24 + "".join(f"{_avg(res[l], 'hats', 'hat_s', 'drums'):6.0f}/{_avg(res[l], 'hats', 'hat_s', 'synth'):3.0f}/"
                                                    f"{_avg(res[l], 'hats', 'hat_s', 'other'):3.0f}/{_avg(res[l], 'hats', 'hat_s', 'vocals'):3.0f}"
                                                    for l in labels))

    print("\nBREAKS: music with no drums in the app; the model's drum lane: % of the mix's power, % of the top band, "
          "median dB under the mix; the app's drums % there; the app's biggest lanes there")
    print(f"  {'song':40}{'s':>5}" + "".join(f"{l + ' %/top/dB':>20}" for l in labels) + f"{'app %':>7}  app lanes")
    for n in names:
        row = [res[l].get(n, {}) for l in labels]
        if "break_drums" not in row[0]:
            continue
        al = row[0]["break_app_lanes"]
        big = ", ".join(f"{s} {v:.0f}" for s, v in sorted(al.items(), key=lambda x: -x[1])[:2])
        print(f"  {n[:40]:40}{row[0]['break_s']:5.0f}" + "".join(
            f"{x['break_drums']:8.2f}/{x['break_drums_top']:5.1f}/{x['break_drums_db']:5.0f}" if "break_drums" in x else f"{'':20}" for x in row)
            + f"{row[0]['break_drums_app']:7.2f}  {big}")
    print("  all (by seconds)" + " " * 29 + "".join(
        f"{_avg1(res[l], 'break_drums', 'break_s'):8.2f}/{_avg1(res[l], 'break_drums_top', 'break_s'):5.1f}/{_avg1(res[l], 'break_drums_db', 'break_s'):5.0f}"
        for l in labels) + f"{_avg1(res[labels[0]], 'break_drums_app', 'break_s'):7.2f}")

    print("\nPULSE: how a lane's onsets follow the app's drum onsets where the app's drums play (correlation)")
    print(f"  {'model':8}" + "".join(f"{s:>8}" for s in STEMS))
    for l in labels:
        rows = [r["pulse"] for r in res[l].values() if "pulse" in r]
        print(f"  {l:8}" + "".join(f"{np.mean([x[s] for x in rows]):8.3f}" for s in STEMS))
    rows = [r["pulse_app"] for r in res[labels[0]].values() if "pulse_app" in r]
    print(f"  {'app':8}" + "".join(f"{np.mean([x[s] for x in rows]):8.3f}" if s != "drums" else f"{'1':>8}" for s in STEMS))
    print("  per song, synth lane:")
    for n in names:
        row = [res[l].get(n, {}).get("pulse") for l in labels]
        pa = res[labels[0]].get(n, {}).get("pulse_app")
        if pa:
            print(f"    {n[:40]:40}" + "".join(f"{l} {x['synth']:6.3f}  " if x else "" for l, x in zip(labels, row)) + f"app {pa['synth']:6.3f}")

    print("\nVOCALS vs SYNTH: where the app's vocals + synth play, % of half-second blocks where neither lane holds 75 %, "
          "flips/min of the louder, vocals' mean part (%)")
    print(f"  {'song':40}" + "".join(f"{l + ' split/flips/voc':>22}" for l in labels) + f"{'app split/flips/voc':>22}")
    for n in names:
        row = [res[l].get(n, {}).get("vs") for l in labels]
        va = res[labels[0]].get(n, {}).get("vs_app")
        if va:
            print(f"  {n[:40]:40}" + "".join(f"{x['split']:9.0f}/{x['flips']:5.1f}/{x['vocals_pct']:4.0f}" if x else f"{'':22}" for x in row)
                  + f"{va['split']:9.0f}/{va['flips']:5.1f}/{va['vocals_pct']:4.0f}")
    print("  all (by seconds)" + " " * 24 + "".join(
        f"{_avg(res[l], 'vs', 'vs_s', 'split'):9.0f}/{_avg(res[l], 'vs', 'vs_s', 'flips'):5.1f}/{_avg(res[l], 'vs', 'vs_s', 'vocals_pct'):4.0f}"
        for l in labels) + f"{_avg(res[labels[0]], 'vs_app', 'vs_s', 'split'):9.0f}/{_avg(res[labels[0]], 'vs_app', 'vs_s', 'flips'):5.1f}/"
                           f"{_avg(res[labels[0]], 'vs_app', 'vs_s', 'vocals_pct'):4.0f}")
    if args.json:
        args.json.write_text(json.dumps(res, indent=1))


def _avg(rows: dict, key: str, w: str, sub: str) -> float:
    xs = [(r[key][sub], r[w]) for r in rows.values() if key in r]
    return float(sum(a * b for a, b in xs) / max(sum(b for _, b in xs), 1e-9)) if xs else float("nan")


def _avg1(rows: dict, key: str, w: str) -> float:
    xs = [(r[key], r[w]) for r in rows.values() if key in r]
    return float(sum(a * b for a, b in xs) / max(sum(b for _, b in xs), 1e-9)) if xs else float("nan")


if __name__ == "__main__":
    main()
