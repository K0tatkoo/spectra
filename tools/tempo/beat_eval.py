"""Beat placement on GTZAN and Ballroom (their hand-tapped beats): F-measure
with a 70 ms window, at the labelled count and at any count (ours may be
double or half theirs by convention). File mode = analyse_song; live mode =
the BeatClock fed every 0.5 s, scored after the first 10 s."""
import sys, os, glob, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import tempo as T, evaluate as E
from concurrent.futures import ProcessPoolExecutor

DATA = E.DATA

def ref_beats(name, tid):
    if name == "gtzan":
        g, n = tid.split(".")
        f = f"{DATA}/labels/gtzan_tempo_beat/beats/gtzan_{g}_{n}.beats"
    else:
        f = f"{DATA}/labels/BallroomAnnotations/{tid}.beats"
    if not os.path.exists(f):
        return None
    return np.array([float(l.split()[0]) for l in open(f) if l.strip()])

def fmeasure(est, ref, tol=0.07):
    if len(est) == 0 or len(ref) == 0:
        return 0.0
    used = np.zeros(len(ref), bool); hit = 0
    for b in est:
        d = np.abs(ref - b); d[used] = 9
        j = int(np.argmin(d))
        if d[j] <= tol:
            used[j] = True; hit += 1
    p, r = hit / len(est), hit / len(ref)
    return 0 if hit == 0 else 2 * p * r / (p + r)

def any_level(est, ref):
    """Best F over the labelled count, double it, half it (both phases)."""
    cands = [ref]
    mids = (ref[:-1] + ref[1:]) / 2
    cands.append(np.sort(np.concatenate([ref, mids])))
    cands += [ref[::2], ref[1::2]]
    return max(fmeasure(est, c) for c in cands)

OPTS = {}

def run(args):
    name, tid, mode, opts = args
    T.BEAT_WEIGHTS = tuple(opts.get("w", (1, 1, 1, 1)))
    ref = ref_beats(name, tid)
    if ref is None:
        return None
    env = np.load(E.cache_path(name, tid, E.onset_tag()))
    fps = 100.0
    if mode == "file":
        est = T.analyse_song(env, fps).beats_s
    else:
        p = T.Params()
        o = T.beat_curve(env, fps)   # (causal enough: high-pass of 0.5 s, std over the clip)
        clock = T.BeatClock(fps, opts.get("look", 4.0), opts.get("pull", 0.35))
        cstep = opts.get("cstep", 50)
        est = []
        step = int(p.update_s * fps); win = int(p.window_s * fps)
        avg = None; shown = None; g = T.bpm_grid(); pr = T.prior(g, p)
        for now in range(step, env.shape[0] + 1):
            if now % step == 0 and now >= win // 2:
                w = env[max(0, now - win):now]
                s = T.comb_scores(T.acf(w, fps, p), fps, p, g)
                a = np.exp(-p.update_s / p.smooth_s)
                avg = s if avg is None else a * avg + (1 - a) * s
                pos = np.maximum(avg, 0) * pr
                if shown is not None:
                    d = np.log(g / shown) / np.log1p(p.hold_width)
                    pos = pos * (1 + p.hold * np.exp(-0.5 * d * d))
                e = T.choose_at(avg, int(np.argmax(pos)), p, g)
                shown = e.bpm
            if shown is not None and now % cstep == 0:
                clock.update(o[:now], now, shown)
            if clock.next is not None and clock.next < now:
                est.append(clock.next / fps)
                clock.next += clock.period
        est = np.array(est)
    m = ref >= 10.0 if mode == "live" else ref >= 0
    est = est[est >= 10.0] if mode == "live" else est
    return fmeasure(est, ref[m]), any_level(est, ref[m])

if __name__ == "__main__":
    import json
    mode = sys.argv[1] if len(sys.argv) > 1 else "file"
    opts = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    for name in ("gtzan", "ballroom"):
        tr = E.tracks(name)[:: int(sys.argv[2]) if len(sys.argv) > 2 else 1]
        with ProcessPoolExecutor() as ex:
            res = [r for r in ex.map(run, [(name, t[0], mode, opts) for t in tr], chunksize=4) if r]
        f = np.array(res)
        print(f"{mode} {opts} {name:9s} n={len(f)}  F {f[:,0].mean()*100:5.1f}   F any count {f[:,1].mean()*100:5.1f}", flush=True)
