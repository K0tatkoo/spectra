"""Checks the live model's plumbing (ModelConfig.causal): that nothing reaches the future.

    python tools/check_live.py --ckpt C:/stems-runs/v11f/best.pt [--device cuda] [--ahead 4]

Turns the checkpoint's model causal (context 256) and checks, on noise:
  1. the network on a 4 s chunk: changing the music after sample p changes nothing before p - 2048 (one STFT
     window); the same model without the mask, as a control, changes everywhere;
  2. separate_streaming on a 4 s chunk gives what the network gives (same past: the chunk starts the stream);
  3. separate_streaming on 20 s: the same test as 1;
  4. separate_streaming frame by frame (block 1) gives what it gives 64 frames at a time.
With --ahead N (live2: the first block looks N frames ahead), "2048" is 2048 + N x 512 throughout, and
  5. the look-ahead is really used: a change at p shows between p - 2048 - N x 512 and p - 2048. Random
     weights here, so the plumbing shows: weights trained without the look-ahead hardly use the new keys.
Run it on the CPU: on the GPU the network and the stream take different attention kernels, and check 2 differs
by ~1.6e-3 (the same with the code before the look-ahead, 2026-12-06).
Differences are relative to the output's peak. The level the network is normalised by is the one thing that
differs between the paths (whole chunk vs the last 4 s): the encoder's RMSNorm makes that ~1e-6.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ownstems.model import RATE, StemsNet, separate_streaming  # noqa: E402


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / a.abs().max().clamp_min(1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--ahead", type=int, default=0, help="frames the first block looks ahead (ModelConfig.ahead)")
    args = ap.parse_args()
    torch.manual_seed(0)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    from ownstems.model import ModelConfig

    base = ModelConfig(**ckpt["config"])
    nets = {}
    for causal in (False, True):
        net = StemsNet(dataclasses.replace(base, causal=causal, context=args.context if causal else 0,
                                           ahead=args.ahead if causal else 0))
        net.load_state_dict(ckpt["ema"])
        nets[causal] = net.eval().to(args.device)
    lat = base.n_fft + args.ahead * base.hop
    ok = True

    def check(name, value, limit, want_small=True):
        nonlocal ok
        good = value <= limit if want_small else value > limit
        ok &= good
        print(f"  {'ok  ' if good else 'FAIL'} {name}: {value:.2e} ({'<=' if want_small else '>'} {limit:g})", flush=True)

    with torch.inference_mode():
        n = 4 * RATE
        x = torch.randn(1, 2, n) * 0.1
        p = 120_000
        x2 = x.clone()
        x2[..., p:] = torch.randn(1, 2, n - p) * 0.3
        print("1. the network on a 4 s chunk, the music changed from sample", p)
        for causal in (True, False):
            y = nets[causal](x.to(args.device)).cpu()
            y2 = nets[causal](x2.to(args.device)).cpu()
            d = rel(y[..., :p - lat], y2[..., :p - lat])
            check(f"{'causal' if causal else 'control (not causal)'}, before p - {lat}", d, 1e-4, want_small=causal)

        print("2. streaming = the network on a 4 s chunk")
        y = nets[True](x.to(args.device)).cpu()[0]
        ys = separate_streaming(nets[True], x[0])
        check("streaming vs network", rel(y, ys), 1e-4)

        print("3. streaming over 20 s, the music changed from sample", p := 14 * RATE)
        n = 20 * RATE
        x = torch.randn(2, n) * 0.1
        x2 = x.clone()
        x2[:, p:] = torch.randn(2, n - p) * 0.3
        ys = separate_streaming(nets[True], x)
        ys2 = separate_streaming(nets[True], x2)
        check(f"before p - {lat}", rel(ys[..., :p - lat], ys2[..., :p - lat]), 1e-4)
        check("after p (the change shows)", rel(ys[..., p:], ys2[..., p:]), 1e-2, want_small=False)

        print("4. streaming frame by frame = 64 frames at a time (6 s)")
        x = x[:, :6 * RATE]
        check("block 1 vs block 64", rel(separate_streaming(nets[True], x, block=64),
                                         separate_streaming(nets[True], x, block=1)), 1e-4)

        if args.ahead:
            print(f"5. the look-ahead is used (random weights): a change at p shows between p - {lat} and "
                  f"p - {base.n_fft}, and without the look-ahead it does not")
            n = 4 * RATE
            x = torch.randn(1, 2, n) * 0.1
            x2 = x.clone()
            p = 120_000
            x2[..., p:] = torch.randn(1, 2, n - p) * 0.3
            lo, hi = p - lat + base.hop, p - base.n_fft - base.hop
            for ahead in (args.ahead, 0):
                torch.manual_seed(1)
                net = StemsNet(dataclasses.replace(base, causal=True, context=args.context, ahead=ahead)).eval()
                net = net.to(args.device)
                y, y2 = net(x.to(args.device)).cpu(), net(x2.to(args.device)).cpu()
                ys, ys2 = separate_streaming(net, x[0]), separate_streaming(net, x2[0])
                if ahead:
                    check("network, with the look-ahead", rel(y[..., lo:hi], y2[..., lo:hi]), 1e-4, want_small=False)
                    check("streaming, with the look-ahead", rel(ys[..., lo:hi], ys2[..., lo:hi]), 1e-4, want_small=False)
                    check("streaming = network (random weights)", rel(y[0], ys), 1e-4)
                else:
                    check("network, without (control)", rel(y[..., lo:hi], y2[..., lo:hi]), 1e-4)
    print("all good" if ok else "SOMETHING FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
