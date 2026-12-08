"""Live bars on GTZAN and Ballroom: the live tracker's own beats, LiveBars fed
each one, scored on the beats after 15 s (downbeat F, 70 ms) and the meter at
the end."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import tempo as T, bars as BR, evaluate as E, beat_eval as BE, bars_eval as BV
from concurrent.futures import ProcessPoolExecutor

def run(args):
    name, tid, path = args
    lab = BV.labelled(name, tid)
    if lab is None or len(lab[1]) < 8 or lab[1].max() not in (3, 4): return None
    t, num = lab
    x = E.load(path)
    lt = T.LiveTracker(E.SR)
    import json
    lb = BR.LiveBars(E.SR, BR.BarParams(**json.loads(os.environ.get("BARS", "{}"))))
    seen = 0
    downs = []
    hop = lt.onsets.hop
    for i in range(0, len(x), 1024):
        lt.push(x[i:i + 1024])
        while seen < len(lt.beats):
            b = lt.beats[seen]
            before = lb.count
            lb.tick(b, lt.clock.period, lambda a, c: x[int(a * hop):int(c * hop)], lt.env, lt.frames_seen)
            if lb.count != before and lb.newest_position() == 0:
                downs.append(b / lt.fps)
            seen += 1
    downs = np.array(downs)
    m = lb.shown[0] if lb.shown else 0
    ref = t[num == 1]
    return BE.fmeasure(downs[downs >= 15], ref[ref >= 15]), m == num.max()

if __name__ == "__main__":
    step = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    for name in ("gtzan", "ballroom"):
        tr = E.tracks(name)[::step]
        with ProcessPoolExecutor() as ex:
            r = [x for x in ex.map(run, [(name, t[0], t[1]) for t in tr], chunksize=2) if x]
        r = np.array(r, dtype=float)
        print(f"live {name:9s} n={len(r)}  downbeat F after 15 s {r[:,0].mean()*100:5.1f}   meter right {r[:,1].mean()*100:5.1f}%", flush=True)
