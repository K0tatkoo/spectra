"""Try settings for steps 3-4 fast: each track's song-average ACF is computed
once (per window/high-pass/power), then combs and priors are instant."""
import sys, os, json, itertools, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import tempo as T, evaluate as E
from concurrent.futures import ProcessPoolExecutor
fps = E.SR / T.stft_layout(E.SR)[0]
SETS = ["giantsteps", "giantsteps-v1", "gtzan", "ballroom"]

def _acf(args):
    name, tid, pj = args
    p = T.Params(**pj)
    return T.song_acf(np.load(E.cache_path(name, tid, E.onset_tag())), fps, p)

def load_acfs(base: dict):
    out = {}
    for name in SETS:
        tr = [t for t in E.tracks(name) if os.path.exists(E.cache_path(name, t[0], E.onset_tag()))]
        with ProcessPoolExecutor() as ex:
            rs = list(ex.map(_acf, [(name, t[0], base) for t in tr], chunksize=8))
        out[name] = (tr, rs)
    return out

def score(acfs, pj, detail=False):
    p = T.Params(**pj)
    grid = T.bpm_grid()
    res = {}
    for name, (tr, rs) in acfs.items():
        est, oth = [], []
        for r in rs:
            e = T.choose(T.comb_scores(r, fps, p, grid), p, grid)
            est.append(e.bpm); oth.append(e.other)
        ref = np.array([t[2] for t in tr])
        a1, a2 = E.acc(est, ref); o1, _ = E.acc(oth, ref)
        res[name] = (a1.mean() * 100, a2.mean() * 100, (a1 | o1).mean() * 100)
    return res

def fmt(res):
    return "  ".join(f"{n[:5]} {a:5.1f}/{b:5.1f}/{c:5.1f}" for n, (a, b, c) in res.items())
