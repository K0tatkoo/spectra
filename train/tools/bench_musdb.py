"""SpectraGate on MUSDB18-HQ's test set: the field's standard benchmark, measured the standard way.

MUSDB18-HQ has four stems: vocals, drums, bass, other. SpectraGate has five; its synth and "other"
(instruments) together are MUSDB's "other". One difference stays: SpectraGate gives a drum's sub (below
120 Hz, from the hit on) to the bass lane (train/STEMS.md, v4), where MUSDB counts a kick's whole body as
drums, which costs SpectraGate some drums and bass SDR here; `score --relabel` scores against references
relabelled to SpectraGate's convention, to see how much (that is not the benchmark's number).

Two steps, in two environments (the scorer's packages stay out of the training venv):

    python tools/bench_musdb.py separate --ckpt C:/stems-runs/v11f/best.pt --musdb C:/musdb18hq --out C:/musdb-est/SpectraGateV11
    python tools/bench_musdb.py score --musdb C:/musdb18hq --est C:/musdb-est/SpectraGateV11 --json C:/musdb-est/SpectraGateV11.json

`separate` runs the model exactly as tools/separate.py does (4 s chunks, a quarter overlapped and
crossfaded) and writes <out>/<song>/{vocals,drums,bass,other}.wav (24-bit). `score` is BSS Eval v4
(museval, the SiSEC 2018 setup): SDR, SIR, SAR and ISR over 1 s windows, the median over each song's
windows, then the median over the 50 songs per stem; the headline is the mean of the four stems' medians.
It also gives the whole-song SDR (10·log10 of the stem's energy over the error's, averaged over songs: the
MDX challenge's "uSDR").
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

TARGETS = ("vocals", "drums", "bass", "other")
RATE = 44_100


def cmd_separate(args):
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ownstems import STEMS  # noqa: E402
    from ownstems.model import net_from_checkpoint, separate  # noqa: E402

    torch.set_flush_denormal(True)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net = net_from_checkpoint(ckpt).eval().to(args.device)
    chunk = float(ckpt.get("seconds") or ckpt.get("args", {}).get("seconds") or 4.0)
    songs = sorted(p for p in (args.musdb / "test").iterdir() if (p / "mixture.wav").exists())
    print(f"{len(songs)} songs, chunks of {chunk:g} s", flush=True)
    for song in songs:
        d = args.out / song.name
        if all((d / f"{t}.wav").exists() for t in TARGETS):
            continue
        x, rate = sf.read(song / "mixture.wav", dtype="float32", always_2d=True)
        assert rate == RATE, f"{song}: {rate} Hz"
        t0 = time.time()
        est = separate(net, torch.from_numpy(np.ascontiguousarray(x.T)), chunk_s=chunk).numpy()  # (S, C, N)
        lane = {name: est[i] for i, name in enumerate(STEMS)}
        out = {"vocals": lane["vocals"], "drums": lane["drums"], "bass": lane["bass"], "other": lane["synth"] + lane["other"]}
        d.mkdir(parents=True, exist_ok=True)
        for t in TARGETS:
            sf.write(d / f"{t}.wav", out[t].T, RATE, subtype="PCM_24")
        print(f"{song.name}: {x.shape[0] / RATE:.0f} s in {time.time() - t0:.1f} s", flush=True)


def _bsseval():
    """museval's BSS Eval v4 code (museval/metrics.py: numpy and scipy only), loaded on its own: the museval
    package imports musdb and stempeg first, which refuse to import without ffmpeg, needed only for .mp4 stems."""
    import importlib.util
    import sysconfig

    path = Path(sysconfig.get_paths()["purelib"]) / "museval" / "metrics.py"
    spec = importlib.util.spec_from_file_location("museval_metrics", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def evaluate(refs: np.ndarray, ests: np.ndarray):
    """museval.evaluate(refs, ests, win=1 s, hop=1 s, mode="v4"), as museval/__init__.py calls bss_eval."""
    sdr, isr, sir, sar, _ = _bsseval().bss_eval(refs, ests, compute_permutation=False, window=RATE, hop=RATE,
                                                framewise_filters=False, bsseval_sources_version=False)
    return sdr, isr, sir, sar


def score_one(job):
    song, est_dir, relabel = job
    refs = np.stack([sf.read(song / f"{t}.wav", dtype="float64", always_2d=True)[0] for t in TARGETS])
    if relabel:
        # SpectraGate's own convention (ownstems/mixer.drum_sub): a drum's sub below 120 Hz is the bass lane's.
        from scipy import signal

        d, b = TARGETS.index("drums"), TARGETS.index("bass")
        sub = signal.sosfiltfilt(signal.butter(4, 120.0, "lowpass", fs=RATE, output="sos"), refs[d], axis=0)
        refs[d] = refs[d] - sub
        refs[b] = refs[b] + sub
    ests = np.stack([sf.read(est_dir / song.name / f"{t}.wav", dtype="float64", always_2d=True)[0] for t in TARGETS])
    n = min(refs.shape[1], ests.shape[1])
    refs, ests = refs[:, :n], ests[:, :n]
    sdr, isr, sir, sar = evaluate(refs, ests)
    usdr = [float(10 * np.log10((refs[i] ** 2).sum() / max(((refs[i] - ests[i]) ** 2).sum(), 1e-12))) for i in range(len(TARGETS))]
    med = lambda a: [float(np.nanmedian(r)) for r in a]  # noqa: E731
    return song.name, {"SDR": med(sdr), "SIR": med(sir), "SAR": med(sar), "ISR": med(isr), "uSDR": usdr}


def cmd_score(args):
    from multiprocessing import Pool

    songs = sorted(p for p in (args.musdb / "test").iterdir() if (p / "mixture.wav").exists())
    jobs = [(s, args.est, args.relabel) for s in songs if all((args.est / s.name / f"{t}.wav").exists() for t in TARGETS)]
    print(f"scoring {len(jobs)} of {len(songs)} songs on {args.workers} processes", flush=True)
    per: dict[str, dict] = {}
    t0 = time.time()
    with Pool(args.workers) as pool:
        for name, r in pool.imap_unordered(score_one, jobs):
            per[name] = r
            print(f"  {len(per)}/{len(jobs)} {name}: SDR " + " ".join(f"{t} {v:.2f}" for t, v in zip(TARGETS, r["SDR"]))
                  + f" ({time.time() - t0:.0f} s)", flush=True)
    summary = {}
    for metric in ("SDR", "SIR", "SAR", "ISR"):
        meds = {t: float(np.nanmedian([per[s][metric][i] for s in per])) for i, t in enumerate(TARGETS)}
        summary[metric] = {**meds, "mean": float(np.mean(list(meds.values())))}
    usdr = {t: float(np.mean([per[s]["uSDR"][i] for s in per])) for i, t in enumerate(TARGETS)}
    summary["uSDR"] = {**usdr, "mean": float(np.mean(list(usdr.values())))}
    print("\nMUSDB18-HQ test, BSS Eval v4 (median over 1 s windows, then over songs), dB:")
    print(f"  {'':6}" + "".join(f"{t:>9}" for t in TARGETS) + f"{'mean':>9}")
    for metric in ("SDR", "SIR", "SAR", "ISR", "uSDR"):
        row = summary[metric]
        print(f"  {metric:6}" + "".join(f"{row[t]:9.2f}" for t in TARGETS) + f"{row['mean']:9.2f}")
    if args.json:
        args.json.write_text(json.dumps({"songs": len(per), "summary": summary, "per_song": per}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("separate")
    s.add_argument("--ckpt", required=True, type=Path)
    s.add_argument("--musdb", required=True, type=Path)
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--device", default="cuda")
    c = sub.add_parser("score")
    c.add_argument("--musdb", required=True, type=Path)
    c.add_argument("--est", required=True, type=Path)
    c.add_argument("--json", type=Path)
    c.add_argument("--workers", type=int, default=6)
    c.add_argument("--relabel", action="store_true",
                   help="score against the references relabelled to SpectraGate's convention (drums below 120 Hz "
                        "are bass), to see what that convention costs; not the benchmark's number")
    args = ap.parse_args()
    {"separate": cmd_separate, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
