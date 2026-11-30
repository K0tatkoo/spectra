"""Listens to every part of one catalog source with a trained model, to find parts that hold something
their label does not say (v8). The ccMixter synth parts were picked by their labels only
(prepare/instruments/ccm_pick_synth.py); a "synth" upload may carry a hat loop or a vocal chop too,
and v7, the first model to train on them, gave the drums' hats to synth (train/STEMS.md, "Where v7's
drums go").

Per part: up to --windows windows of --seconds (the loudest of evenly spaced ones), fed alone. Per
lane: the share of 30 Hz-16 kHz, of 6-16 kHz (hats, cymbals) and of 200 Hz-8 kHz. A model that
splits well keeps a clean synth part almost all in synth; drums taking much of a synth part's top
end, or vocals much of its middle, mark a part to hear and maybe drop.

    python tools/audit_parts.py --root D:/stems-clean --source ccmixter-synth --stem synth \\
        --ckpt D:/stems-clean/runs/v6/best.pt --device cuda --json audit.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ownstems import RATE, STEMS  # noqa: E402
from ownstems.audio import Library  # noqa: E402
from ownstems.model import net_from_checkpoint  # noqa: E402

BANDS = {"full": (30.0, 16000.0), "top": (6000.0, 16000.0), "mid": (200.0, 8000.0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--source", required=True)
    ap.add_argument("--stem", required=True)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    lib = Library(args.root)
    net = net_from_checkpoint(torch.load(args.ckpt, map_location="cpu", weights_only=False)).eval().to(args.device)
    clips = lib.catalog.select(stem=args.stem, source=args.source)
    n = int(args.seconds * RATE)
    f = torch.fft.rfftfreq(n, 1 / RATE)
    masks = {k: (f >= lo) & (f < hi) for k, (lo, hi) in BANDS.items()}
    rows = []
    for c in clips:
        try:
            x = lib.open(c)
        except Exception as e:  # noqa: BLE001
            print(f"  {c.artifact}: unreadable ({e})", file=sys.stderr)
            continue
        x = (np.repeat(x[:1], 2, 0) if x.shape[0] == 1 else x[:2]).astype(np.float32)
        if x.shape[1] < n:
            x = np.pad(x, ((0, 0), (0, n - x.shape[1])))
        k = max(1, x.shape[1] // n)
        starts = sorted(range(0, k * n, n), key=lambda a: -float(np.mean(x[:, a:a + n] ** 2)))[:args.windows]
        wins = np.stack([x[:, a:a + n] for a in starts])
        wins = wins / (np.sqrt(np.mean(wins ** 2, axis=(1, 2), keepdims=True)) + 1e-9) * 10 ** (-16 / 20)
        with torch.no_grad():
            est = net(torch.from_numpy(wins).to(args.device)).float().cpu()  # (W, S, 2, n)
        p = torch.fft.rfft(est, dim=-1).abs().square().sum((0, 2))  # (S, F)
        share = {b: (p[:, m].sum(1) / p[:, m].sum().clamp_min(1e-12) * 100).tolist() for b, m in masks.items()}
        rows.append({"artifact": c.artifact, "split": c.split, "group": c.group, "tags": c.tags,
                     "seconds": c.seconds, **{f"{b}_{s}": round(share[b][i], 1) for b in BANDS for i, s in enumerate(STEMS)}})
        print(f"  {len(rows):4} {c.artifact[:70]:70} drums {rows[-1]['full_drums']:5.1f} top {rows[-1]['top_drums']:5.1f}"
              f"  vocals {rows[-1]['mid_vocals']:5.1f}  {args.stem} {rows[-1][f'full_{args.stem}']:5.1f}", file=sys.stderr)
    for key in ("full_drums", "top_drums", "mid_vocals", f"full_{args.stem}"):
        v = np.array([r[key] for r in rows])
        print(f"{key:14} median {np.median(v):5.1f}  p75 {np.percentile(v, 75):5.1f}  p90 {np.percentile(v, 90):5.1f}"
              f"  max {v.max():5.1f}")
    print(f"\nby drums' share of the top band (6-16 kHz), the top 40 of {len(rows)}:")
    for r in sorted(rows, key=lambda r: -r["top_drums"])[:40]:
        print(f"  top drums {r['top_drums']:5.1f}  all drums {r['full_drums']:5.1f}  mid vocals {r['mid_vocals']:5.1f}"
              f"  {r['split']:5}  {r['artifact'][:60]}  {r['tags']}")
    print("\nby vocals' share of 200 Hz-8 kHz, the top 25:")
    for r in sorted(rows, key=lambda r: -r["mid_vocals"])[:25]:
        print(f"  mid vocals {r['mid_vocals']:5.1f}  top drums {r['top_drums']:5.1f}  {r['split']:5}  {r['artifact'][:60]}  {r['tags']}")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
