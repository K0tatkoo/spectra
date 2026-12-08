"""Trains the own-stems file model (ownstems/model.py) on the clean data (train/STEMS.md).

    python train_stems.py --root ~/stems-clean --out runs/v0 --preset small --steps 40000
    python train_stems.py --root ~/stems-clean --out runs/v0 --resume          # after a stop, crash or reboot
    python train_stems.py --bench --preset small --batch 4 --seconds 4         # seconds per step, no data needed

Every example is a fresh made-up song from the mixer, built by --workers
processes while the network trains on --threads threads. Sized for CPUs: the
server trains at reduced load for days (start it with tools/stems-train.sh,
which pins it to half the cores at the lowest priority).

Writes into --out: checkpoint.pt (every --save-minutes, and on SIGTERM / Ctrl-C),
best.pt (the averaged weights with the best held-out mean SDR), metrics.jsonl
(one line per report and per validation), status.json (where it is now, for
a quick look), valid.pt (the held-out songs, built once so every validation
scores the same ones). Touch <out>/PAUSE to pause it; delete the file to go on.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy/scipy in the workers: one thread each

import argparse
import copy
import dataclasses
import json
import math
import signal
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ownstems.mixer import MixConfig  # noqa: E402
from ownstems import STEMS  # noqa: E402
from ownstems.model import ModelConfig, StemsNet, net_from_checkpoint  # noqa: E402
from ownstems.ledger import Catalog, Ledger  # noqa: E402
from ownstems.training import (MixStream, est_mags, fixed_set, hat_loss, leak_scores, leak_set,  # noqa: E402
                               stems_loss, synth_scores, vocallead_set, synth_set, realsong_set, valid_signature, validate, worker_init)

RATE = 44100


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * t))


def normalised(mix: torch.Tensor, stems: torch.Tensor):
    """Divide each example by its mix's level: the loss then weighs every song the same."""
    s = mix.reshape(mix.shape[0], -1).std(-1).clamp_min(1e-5)
    return mix / s.view(-1, 1, 1), stems / s.view(-1, 1, 1, 1)


def atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def autocast(dev: torch.device, precision: str):
    """bf16 mixed precision (the weights, the STFTs and the loss stay float32), or nothing."""
    return torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=precision == "bf16")


def bench(args):
    """Times a training step on made-up audio (no data loading): the network, the loss, the backward pass and the
    optimiser, with --causal/--context as a live model and --bench-guard as a run with a guard model's forward."""
    torch.set_flush_denormal(True)
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    cfg = ModelConfig.preset(args.preset)
    if args.causal:
        cfg = dataclasses.replace(cfg, causal=True, context=args.context, ahead=args.ahead)
    net = StemsNet(cfg).to(dev)
    guard = StemsNet(ModelConfig.preset(args.preset)).to(dev).eval() if args.bench_guard else None
    params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    n = int(args.seconds * RATE)
    g = torch.Generator().manual_seed(0)
    mix_stems = (torch.randn(args.batch, cfg.stems, 2, n, generator=g) * 0.1).to(dev)
    mix = mix_stems.sum(1)
    times = []
    for i in range(args.bench_steps + 2):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        m, s = normalised(mix, mix_stems)
        with autocast(dev, args.precision):
            est = net(m)
            mags = est_mags(est)
            loss, _ = stems_loss(est, s, mags)
            if guard is not None:
                with torch.no_grad():
                    gt = guard(m)
                loss = loss + 0.5 * stems_loss(est, gt, mags)[0]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        if i >= 2:  # the first steps warm the allocator and kernels up
            times.append(time.perf_counter() - t0)
    per = sum(times) / len(times)
    print(json.dumps({"preset": args.preset, "params_m": round(params / 1e6, 2), "device": args.device,
                      "precision": args.precision, "causal": args.causal, "guard": args.bench_guard,
                      "threads": args.threads, "batch": args.batch, "seconds": args.seconds,
                      "s_per_step": round(per, 3), "audio_s_per_wall_s": round(args.batch * args.seconds / per, 2),
                      "steps_per_day": int(86400 / per),
                      **({"peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)} if dev.type == "cuda" else {})}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, help="the clean-data root (sources/, ledger/, catalog/)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--preset", default="small", choices=("tiny", "small", "base"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--steps", type=int, default=40000, help="length of the LR schedule; may change on --resume")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=4.0, help="length of each training example")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--threads", type=int, default=8, help="torch threads for the network")
    ap.add_argument("--workers", type=int, default=3, help="processes building examples")
    ap.add_argument("--report-every", type=int, default=50)
    ap.add_argument("--valid-every", type=int, default=1000)
    ap.add_argument("--valid-examples", type=int, default=32)
    ap.add_argument("--valid-seconds", type=float, default=6.0)
    ap.add_argument("--save-minutes", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--vocal-weights", default="vocalset=6,ccmixter=10",
                    help="source weights. The default draws vocals about 45 %% from ccMixter's 24 h of real "
                         "produced a cappellas, 28 %% from VocalSet's 8 h of singing, 27 %% from LibriTTS-R's "
                         "48 h of speech (a clip counts its length, capped at a minute)")
    ap.add_argument("--leak-clips", type=int, default=16,
                    help="vocal-free clips per kind for the leak check (0 = none); see training.leak_set")
    ap.add_argument("--leak-weight", type=float, default=0.05,
                    help="dB of held-out mean SDR one percent of vocals leak costs when picking best.pt")
    ap.add_argument("--synth-clips", type=int, default=16,
                    help="real held-out synth parts over generated beats for the synth check (0 = none); "
                         "see training.synth_set")
    ap.add_argument("--synth-weight", type=float, default=0.3,
                    help="dB of pick per dB of the synth lane's SDR on the real synth check")
    ap.add_argument("--vlead-clips", type=int, default=0,
                    help="v12: held-out examples whose synth plays the vocal's own melody (training.vocallead_set), "
                         "scored as vlead_vocals_sdr / vlead_synth_sdr; logged, not in the pick")
    ap.add_argument("--realsong-clips", type=int, default=0,
                    help="held-out real-song windows for the real-song check (0 = none); see training.realsong_set")
    ap.add_argument("--realsong-weight", type=float, default=0.0,
                    help="dB of pick per dB of mean SDR on the real-song check")
    ap.add_argument("--guard", type=Path,
                    help="v11's synth guard: a frozen base model (best.pt) whose synth lane the new one is held to "
                         "on ordinary examples, so new data can re-split vocals and \"other\" but not pull synth away")
    ap.add_argument("--guard-weight", type=float, default=0.5,
                    help="weight of the guard's loss (stems_loss on the synth lane against the guard's) in the total")
    ap.add_argument("--guard-lanes", default="synth", choices=("synth", "all"),
                    help="the lanes the guard holds: v11's synth only, or (live2) all five, the guard as the teacher")
    ap.add_argument("--guard-real", action="store_true",
                    help="live2: the guard also teaches on real-song examples (MixStream flag 0.75), not only on "
                         "ordinary ones")
    ap.add_argument("--hat-loss", type=float, default=0.0,
                    help="live2: weight of an extra L1 on the drum lane's 6-16 kHz STFT magnitudes (training.hat_loss)")
    ap.add_argument("--mix-config", default="",
                    help="MixConfig overrides for training and held-out examples, e.g. \"edm_vocals=0.25,horn_weight=1.5\"")
    ap.add_argument("--hat-weight", type=float, default=0.0,
                    help="dB of pick per dB of the drum lane's 6-16 kHz SDR on the synth check (v8: v7 gave the "
                         "drums' hats to synth); 0 = not in the pick")
    ap.add_argument("--init", type=Path,
                    help="start a new run from these weights (a best.pt or checkpoint.pt), with a fresh optimiser "
                         "and schedule: v7 on starts from v6 (the owner's rule, 2026-11-29)")
    ap.add_argument("--causal", action="store_true",
                    help="the live model: attention along time sees only the past (ModelConfig.causal); with --init "
                         "from a non-causal model, its weights are the start and only the mask is new")
    ap.add_argument("--context", type=int, default=0,
                    help="with --causal: frames of the past each frame may attend to (256 = 2.97 s); 0 = all of the chunk")
    ap.add_argument("--ahead", type=int, default=0,
                    help="with --causal (live2): frames the first block may look ahead (ModelConfig.ahead); "
                         "each adds a hop (11.6 ms) of latency")
    ap.add_argument("--valid-warm", type=float, default=None,
                    help="seconds of warm-up in front of every check clip, not scored (validate's skip); default "
                         "3 for a causal model (a stream always has its past), 0 otherwise")
    ap.add_argument("--device", default="cpu", help="cpu, or cuda for the GPU (measured: 49x the server's CPUs)")
    ap.add_argument("--precision", default="auto", choices=("auto", "fp32", "bf16"),
                    help="bf16: mixed precision on the GPU's tensor cores (weights, STFTs and loss stay float32); "
                         "auto: bf16 on CUDA (learns the same, 1.29x faster on the desktop, STEMS.md), fp32 on a CPU")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-steps", type=int, default=5)
    ap.add_argument("--bench-guard", action="store_true", help="--bench: add a guard model's forward, as live2")
    args = ap.parse_args()
    if args.precision == "auto":
        args.precision = "bf16" if args.device.startswith("cuda") else "fp32"
    if args.bench:
        return bench(args)
    if not (args.root and args.out):
        ap.error("--root and --out are needed to train")

    # Denormal floats (decaying synth tails) are slow on x86 and broke a gradient once: flush them.
    torch.set_flush_denormal(True)
    torch.set_num_threads(args.threads)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "checkpoint.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False) if args.resume and ckpt_path.exists() else None
    if args.resume and ckpt is None:
        print("no checkpoint to resume; starting fresh", flush=True)

    init = None
    if not ckpt and args.init:
        init = torch.load(args.init, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"]) if ckpt else ModelConfig(**init["config"]) if init else ModelConfig.preset(args.preset)
    if args.causal and not ckpt:  # a resumed run keeps its own config
        cfg = dataclasses.replace(cfg, causal=True, context=args.context, ahead=args.ahead)
    dev = torch.device(args.device)
    if dev.type == "cuda":  # TF32 matrix maths on the GPU's tensor cores: same results to ~3 digits
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    net = StemsNet(cfg).to(dev)  # before the optimiser, so a resumed optimiser state lands on the same device
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=args.weight_decay)
    step, best = 0, -1e9
    if ckpt:
        net.load_state_dict(ckpt["net"])
        opt.load_state_dict(ckpt["opt"])
        step, best = ckpt["step"], ckpt.get("best", -1e9)
    if init:  # the starting weights are the earlier run's averaged ones (best.pt keeps only those)
        net.load_state_dict(init["ema"])
        print(f"weights from {args.init} (its step {init.get('step')})", flush=True)
    ema = copy.deepcopy(net)
    if ckpt:
        ema.load_state_dict(ckpt["ema"])
    ema.requires_grad_(False)
    params = sum(p.numel() for p in net.parameters())
    print(f"model {dataclasses.asdict(cfg)}: {params / 1e6:.2f} M parameters, {len(net.edges)} bands; "
          f"step {step} of {args.steps}, {args.precision} on {args.device}", flush=True)

    weights = {}
    for item in filter(None, args.vocal_weights.split(",")):
        k, v = item.split("=")
        weights[k.strip()] = float(v)
    over = {}
    for item in filter(None, args.mix_config.split(",")):
        k, v = (x.strip() for x in item.split("="))
        kind = type(getattr(MixConfig(), k))  # an unknown name fails here, not silently
        over[k] = (v.lower() in ("1", "true", "yes")) if kind is bool else kind(v)
    if over:
        print(f"mix config overrides: {over}", flush=True)
    mix_cfg = MixConfig(seconds=args.seconds, split="train", source_weights=weights, **over)

    # live2: a causal model is scored after a warm-up, as it runs on a stream (training.validate's skip)
    warm = args.valid_warm if args.valid_warm is not None else (3.0 if cfg.causal else 0.0)
    skip = int(warm * RATE)
    if warm:
        print(f"check clips: {warm:g} s of warm-up, then {args.valid_seconds:g} s scored", flush=True)
    valid_cfg = MixConfig(seconds=args.valid_seconds + warm, split="valid", source_weights=weights, **over)
    valid_path = out / "valid.pt"
    valid = torch.load(valid_path, weights_only=False) if valid_path.exists() else None
    new_set = None
    if valid is not None:
        now = valid_signature(Catalog(args.root, Ledger(args.root)), valid_cfg)
        if valid.get("signature") != now:
            # New held-out data or new weights: the old set no longer tests what training sees.
            # Both it and the best weights chosen on it are kept, renamed; "best" starts over.
            os.replace(valid_path, out / f"valid-until-{step}.pt")
            if (out / "best.pt").exists():
                os.replace(out / "best.pt", out / f"best-until-{step}.pt")
            new_set = {"was": valid.get("signature"), "now": now}
            valid, best = None, -1e9
    if valid is None:
        t0 = time.time()
        valid = fixed_set(args.root, valid_cfg, args.valid_examples, seed=12345)
        atomic_save(valid, valid_path)
        print(f"held-out set: {len(valid['mix'])} songs ({int(valid['hardstyle'].sum())} hardstyle) "
              f"in {time.time() - t0:.0f} s, from {valid['signature']['clips']}", flush=True)

    leak_path = out / "leak.pt"
    leak = {}
    if args.leak_clips > 0:
        if leak_path.exists():
            leak = torch.load(leak_path, weights_only=False)
        else:
            t0 = time.time()
            leak = leak_set(args.root, 8.0, args.leak_clips, seed=777)
            atomic_save(leak, leak_path)
            print(f"leak check: {', '.join(f'{k} {len(v)}' for k, v in leak.items())} vocal-free clips "
                  f"in {time.time() - t0:.0f} s", flush=True)

    synth_path = out / "synth.pt"
    synth = {}
    if args.synth_clips > 0:
        if synth_path.exists():
            synth = torch.load(synth_path, weights_only=False)
        else:
            t0 = time.time()
            synth = synth_set(args.root, 8.0, args.synth_clips, seed=778)
            if synth:
                atomic_save(synth, synth_path)
            print(f"synth check: {len(synth.get('mix', []))} real held-out synth clips in {time.time() - t0:.0f} s",
                  flush=True)

    realsong_path = out / "realsong.pt"
    realsong = {}
    if args.realsong_clips > 0:
        if realsong_path.exists():
            realsong = torch.load(realsong_path, weights_only=False)
        else:
            t0 = time.time()
            realsong = realsong_set(args.root, args.valid_seconds + warm, args.realsong_clips, seed=779)
            if realsong:
                atomic_save(realsong, realsong_path)
            print(f"real-song check: {len(realsong.get('mix', []))} windows of {realsong.get('songs', 0)} held-out songs "
                  f"in {time.time() - t0:.0f} s", flush=True)

    vlead_path = out / "vlead.pt"
    vlead = {}
    if args.vlead_clips > 0:
        if vlead_path.exists():
            vlead = torch.load(vlead_path, weights_only=False)
        else:
            t0 = time.time()
            vlead = vocallead_set(args.root, args.valid_seconds + warm, args.vlead_clips, seed=780)
            if vlead:
                atomic_save(vlead, vlead_path)
            print(f"vocal-lead check: {len(vlead.get('mix', []))} held-out examples with a lead on the vocal's "
                  f"melody in {time.time() - t0:.0f} s", flush=True)

    def vlead_scores(model) -> dict:
        v = validate(model, vlead, skip=skip)
        return {f"vlead_{k}": v[k] for k in ("vocals_sdr", "synth_sdr", "mean_sdr") if k in v}

    # A new seed per start, so a resumed run hears new songs rather than the first ones again.
    guard = None
    s_i = STEMS.index("synth")
    if args.guard:
        guard = net_from_checkpoint(torch.load(args.guard, map_location="cpu", weights_only=False)).eval().to(dev)
        guard.requires_grad_(False)
        with torch.no_grad():  # the guard's synth on the held-out set, once, for guard_synth_sdr
            gm = normalised(valid["mix"], valid["stems"])[0]
            valid_guard = torch.cat([guard(gm[i:i + 4].to(dev))[:, s_i].cpu() for i in range(0, len(gm), 4)])
        print(f"guard: {args.guard} at weight {args.guard_weight}, lanes {args.guard_lanes}"
              + (", real songs too" if args.guard_real else ""), flush=True)
    stream = MixStream(args.root, mix_cfg, seed=args.seed * 1_000_003 + step, flags=guard is not None)
    loader = iter(DataLoader(stream, batch_size=args.batch, num_workers=args.workers, worker_init_fn=worker_init,
                             prefetch_factor=4, persistent_workers=False,
                             pin_memory=dev.type == "cuda"))

    stop = {"now": False}

    def on_signal(signum, _):
        print(f"signal {signum}: saving and stopping", flush=True)
        stop["now"] = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    def save():
        atomic_save({"step": step, "steps": args.steps, "config": dataclasses.asdict(cfg), "net": net.state_dict(),
                     "ema": ema.state_dict(), "opt": opt.state_dict(), "best": best, "args": vars(args) | {
                         "root": str(args.root), "out": str(out)}}, ckpt_path)

    metrics = open(out / "metrics.jsonl", "a")

    def log(row: dict):
        metrics.write(json.dumps(row) + "\n")
        metrics.flush()
        print(json.dumps(row), flush=True)

    def run_valid():
        nonlocal best
        t0 = time.time()
        row = {"step": step, "valid": validate(ema, valid, skip=skip)}
        if leak:  # the pick: held-out mean SDR, less what leaks into vocals from music with none
            row["valid"].update(leak_scores(ema, leak, skip=skip))
            leaks = [row["valid"][f"leak_{k}"] for k in leak]
            row["valid"]["pick"] = round(row["valid"]["mean_sdr"] - args.leak_weight * sum(leaks) / len(leaks), 3)
        if synth:  # and (v7) the synth lane on real synths over a beat
            row["valid"].update(synth_scores(ema, synth, skip=skip))
            row["valid"]["pick"] = round(row["valid"].get("pick", row["valid"]["mean_sdr"])
                                         + args.synth_weight * row["valid"]["synth_real_sdr"]
                                         + args.hat_weight * row["valid"].get("drums_top_sdr", 0.0), 3)
        if realsong:  # v10: and real held-out songs, as their producers mixed them
            rs = validate(ema, realsong, skip=skip)
            row["valid"].update({f"real_{k}": v for k, v in rs.items() if not k.startswith("hardstyle")})
            row["valid"]["pick"] = round(row["valid"].get("pick", row["valid"]["mean_sdr"])
                                         + args.realsong_weight * rs["mean_sdr"], 3)
        if vlead:  # v12: vocals and synth on the same notes (logged only)
            row["valid"].update(vlead_scores(ema))
        if guard is not None:  # how far the synth lane has moved from the guard's on the held-out set (dB)
            with torch.no_grad():
                gm = normalised(valid["mix"], valid["stems"])[0]
                e = torch.cat([ema(gm[i:i + 4].to(dev))[:, s_i].cpu() for i in range(0, len(gm), 4)])[..., skip:]
            vg = valid_guard[..., skip:]
            row["valid"]["guard_synth_sdr"] = round(float(10 * torch.log10(vg.square().sum()
                                                                           / ((e - vg).square().sum() + 1e-12))), 2)
        row["valid_seconds"] = round(time.time() - t0)
        log(row)
        score = row["valid"].get("pick", row["valid"]["mean_sdr"])
        if score > best:
            best = score
            atomic_save({"step": step, "config": dataclasses.asdict(cfg), "ema": ema.state_dict(),
                         "valid": row["valid"], "seconds": args.seconds}, out / "best.pt")
        save()

    if new_set and step > 0:
        # A score on the new set now, so its curve starts where the training is, not 1000 steps on.
        log({"step": step, "event": "new held-out set", **new_set})
        run_valid()
    if step == 0 and not ckpt:
        # live2: where the run starts from, on exactly its own checks: the guard (the file model) once, and the
        # starting weights as step 0, so every later row compares with both.
        if guard is not None:
            ref = {"model": str(args.guard), "valid": validate(guard, valid, skip=skip)}
            if synth:
                ref["valid"].update(synth_scores(guard, synth, skip=skip))
            if realsong:
                ref["valid"].update({f"real_{k}": v for k, v in validate(guard, realsong, skip=skip).items()
                                     if not k.startswith("hardstyle")})
            if vlead:
                ref["valid"].update(vlead_scores(guard))
            guard.eval()
            log({"step": 0, "event": "reference: the guard", **ref})
        if init:
            run_valid()

    net.train()
    last_save = time.time()
    run_loss = run_l1 = run_spec = run_guard = run_hat = 0.0
    seen = n_guard = 0
    d_i = STEMS.index("drums")
    ema_p, net_p = list(ema.parameters()), [p.detach() for p in net.parameters()]  # the EMA's in-place sums
    t_data = t_step = 0.0
    t_report = time.time()
    skipped = saved_bad = 0
    while step < args.steps and not stop["now"]:
        if (out / "PAUSE").exists():
            print("paused (delete PAUSE to go on)", flush=True)
            save()
            while (out / "PAUSE").exists() and not stop["now"]:
                time.sleep(30)
            print("going on", flush=True)
            t_report = time.time()
            continue
        t0 = time.perf_counter()
        batch = next(loader)
        mix, stems = batch[0].to(dev, non_blocking=True), batch[1].to(dev, non_blocking=True)
        t1 = time.perf_counter()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        m, s = normalised(mix, stems)
        # The step waits for the GPU once (the finite check): the running sums stay on it, the guard's examples
        # are picked on the CPU, and the estimate's STFT magnitudes are shared by its losses (train/STEMS.md,
        # "Fewer small kernels").
        with autocast(dev, args.precision):
            est = net(m)
            mags = est_mags(est)
            loss, parts = stems_loss(est, s, mags)
            if guard is not None:  # v11: hold the synth lane to the base model's on ordinary examples (live2: more)
                keep = (batch[2] > (0.5 if args.guard_real else 0.9)).nonzero().flatten()
                if len(keep):
                    keep = keep.to(dev, non_blocking=True)
                    with torch.no_grad():
                        g = guard(m[keep])
                    if args.guard_lanes == "all":
                        g_loss, _ = stems_loss(est[keep], g, [x[keep] for x in mags])
                    else:
                        lane = slice(s_i, s_i + 1)
                        g_loss, _ = stems_loss(est[keep][:, lane], g[:, lane], [x[keep][:, lane] for x in mags])
                    loss = loss + args.guard_weight * g_loss
                    run_guard += g_loss.detach()
                    n_guard += 1
            if args.hat_loss > 0:  # live2: the drums' top end stays in the drum lane
                h_loss = hat_loss(est[:, d_i], s[:, d_i], mags[0][:, d_i])
                loss = loss + args.hat_loss * h_loss
                run_hat += h_loss.detach()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
        if bool(torch.isfinite(grad) & torch.isfinite(loss)):
            opt.step()
        else:  # skip it, and keep the batch with the weights that choked on it, to find out why
            skipped += 1
            if saved_bad < 5:
                atomic_save({"mix": mix, "stems": stems, "step": step, "loss": float(loss.detach()),
                             "grad": float(grad), "net": net.state_dict(), "config": dataclasses.asdict(cfg)},
                            out / f"nonfinite-{step}.pt")
                saved_bad += 1
        with torch.no_grad():  # the same sums as a loop over the parameters, in a few kernels instead of ~1100
            torch._foreach_mul_(ema_p, args.ema)
            torch._foreach_add_(ema_p, net_p, alpha=1 - args.ema)
        step += 1
        t_data += t1 - t0
        t_step += time.perf_counter() - t1
        run_loss += loss.detach()
        run_l1 += parts["l1"]
        run_spec += parts["stft"]
        seen += 1

        if step % args.report_every == 0:
            wall = time.time() - t_report
            row = {"step": step, "loss": round(float(run_loss) / seen, 5), "l1": round(float(run_l1) / seen, 5),
                   "stft": round(float(run_spec) / seen, 5), "lr": float(f"{lr_at(step, args):.3g}"),
                   **({"guard": round(float(run_guard) / max(n_guard, 1), 5)} if guard is not None else {}),
                   **({"hat": round(float(run_hat) / seen, 5)} if args.hat_loss > 0 else {}),
                   "grad": round(float(grad), 3), "skipped": skipped, "s_per_step": round(wall / seen, 2),
                   "data_wait": round(t_data / seen, 2), "net": round(t_step / seen, 2),
                   "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            log(row)
            per = wall / seen
            (out / "status.json").write_text(json.dumps({
                **row, "steps": args.steps, "best_mean_sdr": best,
                "eta_hours": round((args.steps - step) * per / 3600, 1)}, indent=1) + "\n")
            run_loss = run_l1 = run_spec = run_guard = run_hat = 0.0
            seen = n_guard = 0
            t_data = t_step = 0.0
            t_report = time.time()

        if step % args.valid_every == 0 or step == args.steps:
            t0 = time.time()
            run_valid()
            last_save = time.time()
            t_report += time.time() - t0  # validation time is not training speed

        if time.time() - last_save > args.save_minutes * 60:
            save()
            last_save = time.time()

    save()
    print(f"stopped at step {step}" + (" (done)" if step >= args.steps else ""), flush=True)
    metrics.close()
    # Workers are daemonic; exiting the interpreter takes them down.
    sys.exit(0 if step >= args.steps or stop["now"] else 1)


if __name__ == "__main__":
    main()
