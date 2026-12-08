"""Live (causal) mode on the test sets: accuracy of what the screen would show
at several moments, how long until it first shows the right tempo, and how
often the number changes once it has."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import tempo as T, evaluate as E
from concurrent.futures import ProcessPoolExecutor

CHECK = (6, 10, 20, 29, 60, 119)

def run(args):
    name, tid, path, ref, pj = args
    p = T.Params(**pj)
    x = E.load(path)
    lt = T.LiveTracker(E.SR, p)
    blk = 1024
    for i in range(0, len(x), blk):
        lt.push(x[i:i + blk])
    h = [(t, e.bpm, e.other, e.confidence) for t, e in lt.history]
    return tid, ref, h

def main():
    sets = sys.argv[1].split(",")
    pj = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    pj = {k: tuple(v) if isinstance(v, list) else v for k, v in pj.items()}
    for name in sets:
        tr = E.tracks(name)
        if len(sys.argv) > 3: tr = tr[:: int(sys.argv[3])]
        with ProcessPoolExecutor() as ex:
            res = list(ex.map(run, [(name, t[0], t[1], t[2], pj) for t in tr], chunksize=2))
        line = f"{name:11s} n={len(res)}"
        for c in CHECK:
            est, oth, refs = [], [], []
            for tid, ref, h in res:
                hh = [x for x in h if x[0] <= c]
                if not hh or h[-1][0] < c - 1: continue
                est.append(hh[-1][1]); oth.append(hh[-1][2]); refs.append(ref)
            if not refs: continue
            a1, a2 = E.acc(est, refs); o1, _ = E.acc(oth, refs)
            line += f" | {c:3d}s {a1.mean()*100:4.1f}/{a2.mean()*100:4.1f}/{(a1|o1).mean()*100:4.1f}"
        flips = []
        for tid, ref, h in res:
            v = [x[1] for x in h]
            flips.append(sum(1 for a, b in zip(v, v[1:]) if abs(b / a - 1) > 0.04) / max(1, (h[-1][0] - h[0][0]) / 60) if len(v) > 1 else 0)
        print(line + f" | changes/min {np.mean(flips):.2f}", flush=True)

if __name__ == "__main__":
    main()
