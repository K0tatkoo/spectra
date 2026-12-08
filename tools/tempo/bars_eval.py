"""Beats per bar and beat 1 on GTZAN and Ballroom (labels give every beat's
place in the bar). With the labelled beats ("oracle", to judge the bar
finding alone) or Spectra's own (file mode, what the app shows)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import tempo as T, bars as BR, evaluate as E, beat_eval as BE
from concurrent.futures import ProcessPoolExecutor

def labelled(name, tid):
    if name == "gtzan":
        g, n = tid.split(".")
        f = f"{E.DATA}/labels/gtzan_tempo_beat/beats/gtzan_{g}_{n}.beats"
    else:
        f = f"{E.DATA}/labels/BallroomAnnotations/{tid}.beats"
    if not os.path.exists(f): return None
    rows = [l.split() for l in open(f) if len(l.split()) > 1]
    return np.array([float(r[0]) for r in rows]), np.array([int(float(r[1])) for r in rows])

def features(args):
    name, tid, path, mode = args
    lab = labelled(name, tid)
    if lab is None: return None
    t, num = lab
    if len(num) < 8: return None
    meter = int(num.max())
    if meter not in (3, 4): return None
    env = np.load(E.cache_path(name, tid, E.onset_tag()))
    fps = 100.0
    beats = t if mode == "oracle" else T.analyse_song(env, fps).beats_s
    x = E.load(path)
    spec, chroma, bass = BR.beat_spectra(x, E.SR, beats)
    frames = np.round(beats * fps).astype(int)
    return tid, meter, t, num, beats, spec, chroma, frames, bass

def score(rows, p, envs):
    mok, dbf, ph = [], [], []
    for (tid, meter, t, num, beats, spec, chroma, frames, bass), env in zip(rows, envs):
        ks = np.array([BR.onset_at(env, f) for f in frames])
        b = BR.find_bars(spec, chroma, bass, ks[:, 0], ks[:, 1], p)
        mok.append(b.per_bar == meter)
        est_down = beats[b.first::b.per_bar]
        ref_down = t[num == 1]
        dbf.append(BE.fmeasure(est_down, ref_down))
    return np.mean(mok) * 100, np.mean(dbf) * 100

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "oracle"
    sets = {}
    for name in ("gtzan", "ballroom"):
        tr = E.tracks(name)
        with ProcessPoolExecutor() as ex:
            rows = [r for r in ex.map(features, [(name, t[0], t[1], mode) for t in tr], chunksize=4) if r]
        envs = [np.load(E.cache_path(name, r[0], E.onset_tag())) for r in rows]
        sets[name] = (rows, envs)
        # baseline: 4 beats a bar, beat 1 = the first beat
        base = np.mean([BE.fmeasure(r[4][0::4], r[2][r[3] == 1]) for r in rows]) * 100
        m, d = score(rows, BR.BarParams(), envs)
        print(f"{mode} {name:9s} n={len(rows)}  meter right {m:5.1f}%  downbeat F {d:5.1f}   (always 4, first beat: F {base:5.1f})", flush=True)
    import pickle
    pickle.dump({k: (v[0],) for k, v in sets.items()}, open(f"{E.DATA}/cache/bars_{mode}.pkl", "wb"))
