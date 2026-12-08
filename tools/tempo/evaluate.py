"""Measure the tempo tracker on the labelled test sets (measuring only: the
audio is never trained on, shipped or committed).

    ~/datasets/tempo/.venv/bin/python tools/tempo/evaluate.py [--sets giantsteps,gtzan,ballroom]

TEMPO_DATA overrides the data folder (default ~/datasets/tempo). Onset curves are
cached per track, so trying new settings for steps 2-4 takes seconds.
Accuracy 1 = within 4 % of the label; accuracy 2 = also at 1/3, 1/2, 2 or 3 times it.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import tempo as T  # noqa: E402

DATA = os.path.expanduser(os.environ.get("TEMPO_DATA", "~/datasets/tempo"))
SR = 44100


def tracks(name):
    """[(id, audio path, label bpm, genre)]"""
    out = []
    if name in ("giantsteps", "giantsteps-v1"):
        # v2 = Schreiber & Müller's crowdsourced corrections (the default);
        # v1 = the original Beatport forum labels, several of them wrong.
        lab = f"{DATA}/labels/giantsteps-tempo-dataset/annotations"
        tempo_dir = f"{lab}/tempo" if name == "giantsteps-v1" else f"{lab}_v2/tempo"
        for a in sorted(glob.glob(f"{DATA}/giantsteps/audio/*.mp3")):
            base = os.path.basename(a)[:-4]
            f = f"{tempo_dir}/{base}.bpm"
            if not os.path.exists(f):
                continue
            bpm = float(open(f).read().split()[0])
            g = f"{lab}/genre/{base}.genre"
            genre = open(g).read().strip() if os.path.exists(g) else "?"
            out.append((base, a, bpm, genre))
    elif name == "gtzan":
        lab = f"{DATA}/labels/gtzan_tempo_beat/tempo"
        for a in sorted(glob.glob(f"{DATA}/gtzan/genres/*/*.wav")):
            genre, num = os.path.basename(a)[:-4].split(".")
            f = f"{lab}/gtzan_{genre}_{num}.bpm"
            if os.path.exists(f) and f"{genre}.{num}" != "jazz.00054":   # a known broken file
                out.append((f"{genre}.{num}", a, float(open(f).read().split()[0]), genre))
    elif name == "ballroom":
        labels = {}
        for f in glob.glob(f"{DATA}/ballroom/labels/**/*.bpm", recursive=True):
            labels[os.path.basename(f)[:-4]] = float(open(f).read().split()[0])
        for a in sorted(glob.glob(f"{DATA}/ballroom/audio/**/*.wav", recursive=True)):
            base = os.path.basename(a)[:-4]
            if base in labels:
                out.append((base, a, labels[base], os.path.basename(os.path.dirname(a))))
    return out


def load(path, sr=SR):
    import soundfile as sf
    from scipy.signal import resample_poly
    x, r = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if r != sr:
        g = np.gcd(r, sr)
        x = resample_poly(x, sr // g, r // g).astype(np.float32)
    return x


def cache_path(name, tid, tag):
    d = f"{DATA}/cache/{tag}/{name.split('-')[0]}"
    os.makedirs(d, exist_ok=True)
    return f"{d}/{tid}.npy"


def onset_job(args):
    name, tid, path, tag = args
    cp = cache_path(name, tid, tag)
    if not os.path.exists(cp):
        try:
            x = load(path)
        except Exception as e:  # GTZAN's jazz.00054 is a known broken file
            print(f"skipped {tid}: {e}", flush=True)
            return None
        env, fps = T.onsets_of(x, SR)
        np.save(cp, env)
    return tid


def librosa_job(args):
    name, tid, path = args
    cp = cache_path(name, tid, "librosa")
    if not os.path.exists(cp):
        import librosa
        y = load(path, 22050)
        t = librosa.feature.tempo(y=y, sr=22050)[0]
        np.save(cp, np.array([t]))
    return float(np.load(cp)[0])


def acc(est, ref):
    est, ref = np.asarray(est), np.asarray(ref)
    a1 = np.abs(est - ref) <= 0.04 * ref
    a2 = a1.copy()
    for f in (1 / 3, 1 / 2, 2, 3):
        a2 |= np.abs(est - f * ref) <= 0.04 * f * ref
    return a1, a2


def onset_tag():
    return f"onsets5-{SR}-{T.BANDS_PER_OCTAVE}b-{int(T.LOG_GAIN)}g-" + "-".join(str(int(e)) for e in T.GROUP_EDGES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="giantsteps,gtzan,ballroom")
    ap.add_argument("--params", default="{}", help="JSON overrides for tempo.Params")
    ap.add_argument("--librosa", action="store_true")
    ap.add_argument("--genres", action="store_true")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    p = T.Params(**{k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(a.params).items()})
    tag = onset_tag()
    for name in a.sets.split(","):
        tr = tracks(name)
        if not tr:
            print(f"{name}: no tracks"); continue
        t0 = time.time()
        with ProcessPoolExecutor(a.jobs) as ex:
            done = set(ex.map(onset_job, [(name, t[0], t[1], tag) for t in tr], chunksize=4))
        tr = [t for t in tr if t[0] in done]
        fps = SR / T.stft_layout(SR)[0]
        est, oth, conf = [], [], []
        for tid, _, ref, _ in tr:
            e = T.song_tempo(np.load(cache_path(name, tid, tag)), fps, p)
            est.append(e.bpm); oth.append(e.other); conf.append(e.confidence)
        ref = np.array([t[2] for t in tr])
        a1, a2 = acc(est, ref)
        o1, _ = acc(oth, ref)
        line = f"{name:11s} n={len(tr):4d}  acc1 {a1.mean()*100:5.1f}  acc2 {a2.mean()*100:5.1f}  either-count {((a1|o1).mean())*100:5.1f}"
        if a.librosa:
            with ProcessPoolExecutor(a.jobs) as ex:
                lb = list(ex.map(librosa_job, [(name, t[0], t[1]) for t in tr], chunksize=4))
            l1, l2 = acc(lb, ref)
            line += f"   | librosa acc1 {l1.mean()*100:5.1f} acc2 {l2.mean()*100:5.1f}"
        print(line + f"   ({time.time()-t0:.0f} s)", flush=True)
        if a.genres:
            genres = sorted(set(t[3] for t in tr))
            for g in genres:
                m = np.array([t[3] == g for t in tr])
                print(f"    {g:24s} n={m.sum():3d} acc1 {a1[m].mean()*100:5.1f} acc2 {a2[m].mean()*100:5.1f}")


if __name__ == "__main__":
    main()
