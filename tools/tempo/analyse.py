"""Where the misses go: est/label ratios of the tracks accuracy 1 gets wrong."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import tempo as T, evaluate as E
from collections import Counter
p = T.Params(**{k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(sys.argv[2] if len(sys.argv) > 2 else "{}").items()})
fps = E.SR / T.stft_layout(E.SR)[0]
RATIOS = {"x1/2": .5, "x2": 2, "x1/3": 1/3, "x3": 3, "x2/3": 2/3, "x3/2": 1.5, "x3/4": .75, "x4/3": 4/3, "x1/4": .25, "x4": 4}
for name in sys.argv[1].split(","):
    tr = [t for t in E.tracks(name) if os.path.exists(E.cache_path(name, t[0], E.onset_tag()))]
    c = Counter(); by = {}
    for tid, _, ref, g in tr:
        e = T.song_tempo(np.load(E.cache_path(name, tid, E.onset_tag())), fps, p)
        r = e.bpm / ref
        if abs(r - 1) <= .04: k = "ok"
        else:
            k = next((n for n, v in RATIOS.items() if abs(r - v) <= .04 * v), "other")
        c[k] += 1; by.setdefault(g, Counter())[k] += 1
    print(name, len(tr), {k: f"{v/len(tr)*100:.1f}%" for k, v in c.most_common()})
    if "-g" in sys.argv:
        for g, cc in sorted(by.items()):
            n = sum(cc.values())
            if n >= 10: print(f"   {g:22s}", {k: v for k, v in cc.most_common() if k != 'ok'})
