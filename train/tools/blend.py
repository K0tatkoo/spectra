"""Blends two checkpoints of the same model by averaging their weights, with no training.

v7 was trained from v6's weights, so the two sit close together and a weighted average of them is
itself a working model somewhere between them: often it keeps part of what the fine-tune learned
and part of what it lost (the "weight-space ensembling" result). The owner on v7 (train/STEMS.md,
"v7 by ear"): synth much better than v6, everything else a little worse; the blends test whether
some mix of the two keeps both.

    python tools/blend.py --a runs/v6/best.pt --b runs/v7/best.pt --wa 0.5 --out runs/blend/b50.pt

Writes a best.pt-shaped file (config, "ema") that tools/separate.py and train_stems.py --init read.
Averages the "ema" weights (the ones every tool uses); integer buffers come from --a.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, type=Path)
    ap.add_argument("--b", required=True, type=Path)
    ap.add_argument("--wa", required=True, type=float, help="the weight of --a (0..1); --b gets the rest")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    a = torch.load(args.a, map_location="cpu", weights_only=False)
    b = torch.load(args.b, map_location="cpu", weights_only=False)
    if a["config"] != b["config"]:
        raise SystemExit("the two checkpoints are different models")
    ea, eb = a["ema"], b["ema"]
    if ea.keys() != eb.keys():
        raise SystemExit("the two checkpoints have different weights")
    out = {}
    for k, va in ea.items():
        vb = eb[k]
        out[k] = (args.wa * va.double() + (1 - args.wa) * vb.double()).to(va.dtype) if va.is_floating_point() else va.clone()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"step": 0, "config": a["config"], "ema": out, "valid": {}, "seconds": a.get("seconds"),
                "blend": {"a": str(args.a), "b": str(args.b), "wa": args.wa}}, args.out)
    print(f"{args.out}: {args.wa:.2f} x {args.a} + {1 - args.wa:.2f} x {args.b}, {len(out)} tensors")


if __name__ == "__main__":
    main()
