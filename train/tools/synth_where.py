"""Where a model's synth goes on the owner's songs. The model's lanes always sum to the mix, so a
synth lane that goes quiet hands its sound to another lane; this finds which, song by song.

The owner on v6 (train/STEMS.md, "v6 by ear"): synth mostly goes quiet for whole passages (In The
Cold worst, One Chance nearly always), flips between synth and "other" on Oh Darling, and is right
on Inner City Life and at Sanctuary 1:40.

    python tools/synth_where.py --app D:/synthsplit/hardstyle-renders --app D:/synthsplit/new-music-renders \\
        --model v6=C:/stems-listen/listen-stems-v6,C:/stems-listen/listen-new-v6 --model v5=...

The app's synth lane (StemgenRT + the hs-last splitter) is the reference, not the truth. A frame
(23 ms, smoothed over ~93 ms) counts where the app's synth plays (within 15 dB of its loud end, in
200 Hz - 8 kHz). Per song: the model's synth level against the app's there (median, dB, no
normalising: a lane quiet for the whole song shows here), the share of frames where it sits
> 6 dB under, and how the band splits between the model's lanes in those frames. "flips/min" counts
how often, over half-second blocks, the louder of synth and "other" changes.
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
LO, HI = 200.0, 8000.0
BLOCK = int(0.5 * RATE / HOP)


def band(path: Path) -> np.ndarray:
    x = sf.read(path, dtype="float32", always_2d=True)[0].mean(1)
    f, _, z = signal.stft(x, RATE, nperseg=4096, noverlap=4096 - HOP, boundary=None, padded=False)
    return np.convolve((np.abs(z[(f >= LO) & (f < HI)]) ** 2).sum(0), np.ones(4) / 4, mode="same")


def db(p):
    return 10 * np.log10(p + 1e-12)


def song(d: Path, app_roots: list[Path], splitter: str) -> dict | None:
    app_dir = next((r / safe(d.name) for r in app_roots if (r / safe(d.name)).exists()), None)
    if app_dir is None:
        return None
    files = app_files(app_dir, splitter)
    As = [band(files[s]) for s in STEMS]
    Ps = [band(d / f"{s}.wav") for s in STEMS]
    m = min(len(x) for x in As + Ps)  # the app's lanes differ by a few frames
    A, P = np.stack([x[:m] for x in As]), np.stack([x[:m] for x in Ps])
    a = A[STEMS.index("synth")]
    act = db(a) > np.percentile(db(a), 90) - 15
    if act.sum() < 20:
        return None
    s, o = STEMS.index("synth"), STEMS.index("other")
    diff = db(P[s]) - db(a)
    dip = act & (diff < -6)
    share = P[:, act].sum(1) / P[:, act].sum() * 100
    share_app = A[:, act].sum(1) / A[:, act].sum() * 100
    share_dip = P[:, dip].sum(1) / max(P[:, dip].sum(), 1e-30) * 100
    k = m // BLOCK
    blk = P[:, :k * BLOCK].reshape(len(STEMS), k, BLOCK).sum(2)
    blk_act = act[:k * BLOCK].reshape(k, BLOCK).mean(1) > 0.5
    lead = (blk[s] >= blk[o])[blk_act]
    flips = int(np.sum(lead[1:] != lead[:-1])) if len(lead) > 1 else 0
    runs, i = [], 0
    fr = HOP / RATE
    while i < m:
        if dip[i]:
            j = i
            while j < m and dip[j:j + 3].any():
                j += 1
            runs.append(((j - i) * fr, i * fr))
            i = j
        else:
            i += 1
    return {"offset_db": round(float(np.median(diff[act])), 1), "dip_pct": round(float(dip.sum() / act.sum() * 100), 1),
            "share": {st: round(float(v), 1) for st, v in zip(STEMS, share)},
            "share_app": {st: round(float(v), 1) for st, v in zip(STEMS, share_app)},
            "share_in_dips": {st: round(float(v), 1) for st, v in zip(STEMS, share_dip)},
            "flips_per_min": round(flips / max(blk_act.sum() * 0.5 / 60, 1e-9), 1),
            "other_leads_pct": round(float((~lead).mean() * 100), 0) if len(lead) else 0.0,
            "longest": [{"s": round(r, 1), "at": round(t, 1)} for r, t in sorted(runs, reverse=True)[:3]],
            "act_s": round(float(act.sum() * fr), 0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", action="append", type=Path, required=True, help="the app's renders (repeatable)")
    ap.add_argument("--model", action="append", required=True, help="label=dir[,dir...] of tools/separate.py output")
    ap.add_argument("--splitter", default="hs-last")
    ap.add_argument("--detail", default=None, help="the label to print per song (default: the first)")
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
    labels = list(res)
    detail = args.detail or labels[0]
    tm = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"  # noqa: E731
    print(f"{detail}, per song, where the app's synth plays (200 Hz-8 kHz): synth level vs the app's (dB), "
          f"% of frames > 6 dB under, the band's split, flips between synth and other")
    print(f"  {'song':44}{'vs app':>7}{'under':>7}{'synth':>7}{'other':>7}{'vocals':>7}{'drums':>7}{'flips':>7}  app s/o/v/d  longest quiet")
    for name, r in res[detail].items():
        sh = r["share"]
        sa = r["share_app"]
        print(f"  {name[:44]:44}{r['offset_db']:7.1f}{r['dip_pct']:6.0f}%{sh['synth']:7.0f}{sh['other']:7.0f}"
              f"{sh['vocals']:7.0f}{sh['drums']:7.0f}{r['flips_per_min']:7.1f}  app {sa['synth']:3.0f}/{sa['other']:2.0f}/"
              f"{sa['vocals']:2.0f}/{sa['drums']:2.0f}  "
              + ", ".join(f"{x['s']:.0f} s at {tm(x['at'])}" for x in r["longest"][:2]))
    print("\nall songs (time-weighted), per model:")
    print(f"  {'model':8}{'songs':>6}{'vs app':>8}{'under':>7}{'synth':>7}{'other':>7}{'vocals':>7}{'bass':>6}{'drums':>7}"
          f"{'flips':>7}   in the quiet frames: synth/other/vocals/drums")
    for l in labels:
        rows = list(res[l].values())
        if not rows:
            continue
        w = np.array([r["act_s"] for r in rows])
        avg = lambda f: float(np.sum([f(r) for r in rows] * w) / w.sum())  # noqa: E731
        print(f"  {l:8}{len(rows):6}{avg(lambda r: r['offset_db']):8.1f}{avg(lambda r: r['dip_pct']):6.0f}%"
              + "".join(f"{avg(lambda r, s=s: r['share'][s]):{7 if s != 'bass' else 6}.0f}" for s in ("synth", "other", "vocals", "bass", "drums"))
              + f"{avg(lambda r: r['flips_per_min']):7.1f}   "
              + "/".join(f"{avg(lambda r, s=s: r['share_in_dips'][s] * r['dip_pct']) / max(avg(lambda r: r['dip_pct']), 1e-9):.0f}"
                         for s in ("synth", "other", "vocals", "drums")))
    rows = list(res[labels[0]].values())
    if rows:
        w = np.array([r["act_s"] for r in rows])
        print(f"  {'app':8}{len(rows):6}{'':15}" + "".join(
            f"{float(np.sum([r['share_app'][s] for r in rows] * w) / w.sum()):{7 if s != 'bass' else 6}.0f}"
            for s in ("synth", "other", "vocals", "bass", "drums")) + "   (its own split of the same frames)")
    if args.json:
        args.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
