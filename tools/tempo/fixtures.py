"""Writes the reference results the Swift port is tested against:
ios/SpectraCore/Tests/SpectraCoreTests/Fixtures/tempo.json + tempo.bin, in the
format of Tests/SpectraFixtures/Fixture.swift. The input is synthetic (no
recording goes into the public repository): 12 s of a house beat at 128 BPM,
then 12 s of a drum & bass beat at 174.

    ~/datasets/tempo/.venv/bin/python tools/tempo/fixtures.py
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import tempo as T
import bars as BR

SR = 22050
BLOCK = 1000      # not a multiple of the hop, so the streaming seams get tested
OUT = os.path.join(os.path.dirname(__file__), "../../ios/SpectraCore/Tests/SpectraCoreTests/Fixtures")


def drums(seconds, bpm, pattern, rng):
    """pattern: list of (beat position, instrument) per bar of four beats."""
    n = int(seconds * SR)
    x = np.zeros(n, np.float32)
    beat = 60.0 / bpm
    t = np.arange(int(0.4 * SR)) / SR
    kick = (np.sin(2 * np.pi * (45 * t + 60 * (1 - np.exp(-t * 30)) / 30)) * np.exp(-t * 9)).astype(np.float32)
    snare = (rng.standard_normal(len(t)) * np.exp(-t * 22) * 0.5 + np.sin(2 * np.pi * 190 * t) * np.exp(-t * 18) * 0.4).astype(np.float32)
    hat = (np.diff(rng.standard_normal(len(t) + 1)) * np.exp(-t * 60) * 0.15).astype(np.float32)
    sounds = {"k": kick, "s": snare, "h": hat}
    bar = 0
    while bar * 4 * beat < seconds:
        for pos, ins in pattern:
            i = int(round((bar * 4 + pos) * beat * SR))
            if i < n:
                s = sounds[ins][: n - i]
                x[i:i + len(s)] += s * (0.8 + 0.2 * rng.random())
        bar += 1
    pad_t = np.arange(n) / SR
    x += 0.05 * np.sin(2 * np.pi * 110 * pad_t).astype(np.float32)    # a held bass note
    return x


def signal():
    rng = np.random.default_rng(7)
    house = [(b, "k") for b in range(4)] + [(1, "s"), (3, "s")] + [(b + 0.5, "h") for b in range(4)]
    dnb = [(0, "k"), (2.5, "k"), (1, "s"), (3, "s")] + [(b * 0.5, "h") for b in range(8)]
    x = np.concatenate([drums(12, 128, house, rng), drums(12, 174, dnb, rng)])
    return (x / np.abs(x).max() * 0.7).astype(np.float32)


class Writer:
    def __init__(self):
        self.meta, self.arrays, self.blob = {}, {}, bytearray()

    def add(self, key, a, kind):
        a = np.ascontiguousarray(a, dtype={"f32": "<f4", "f64": "<f8", "i32": "<i4", "i64": "<i8"}[kind]).ravel()
        self.arrays[key] = {"type": kind, "offset": len(self.blob), "count": int(a.size)}
        self.blob += a.tobytes()

    def save(self, name):
        os.makedirs(OUT, exist_ok=True)
        with open(f"{OUT}/{name}.json", "w") as f:
            json.dump({"meta": self.meta, "arrays": self.arrays}, f, indent=1, sort_keys=True)
        with open(f"{OUT}/{name}.bin", "wb") as f:
            f.write(self.blob)


def main():
    x = signal()
    w = Writer()
    w.meta.update(sampleRate=SR, block=BLOCK)
    w.add("input", x, "f32")

    o = T.Onsets(SR)
    env = np.vstack([o.frames(x[i:i + BLOCK]) for i in range(0, len(x), BLOCK)])
    w.meta.update(hop=o.hop, fftSize=o.n_fft, bandCount=len(o.centres))
    w.add("onsets", env, "f32")
    w.add("bandCentres", o.centres, "f64")

    lt = T.LiveTracker(SR)
    for i in range(0, len(x), BLOCK):
        lt.push(x[i:i + BLOCK])
    h = lt.history
    w.add("liveSeconds", [s for s, _ in h], "f64")
    w.add("liveBpm", [e.bpm for _, e in h], "f64")
    w.add("liveOther", [e.other for _, e in h], "f64")
    w.add("liveConfidence", [e.confidence for _, e in h], "f64")
    w.add("liveActivity", [e.activity for _, e in h], "f64")
    w.add("liveSteady", [int(e.steady) for _, e in h], "i32")
    w.add("liveTempogram", lt.avg, "f64")
    w.add("liveBeats", lt.beats, "f64")

    s = T.analyse_song(env, o.fps)
    w.meta.update(songBpm=s.tempo.bpm, songOther=s.tempo.other, songConfidence=s.tempo.confidence,
                  songActivity=s.tempo.activity)
    w.add("curveSeconds", s.curve_s, "f64")
    w.add("curveBpm", s.curve_bpm, "f64")
    w.add("curveConfidence", s.curve_conf, "f64")
    w.add("songBeats", s.beats_s, "f64")

    # bars, file mode: the song's beats, their spectra and the judgement
    frames = np.round(s.beats_s * o.fps).astype(int)
    spec, chroma, bass = BR.beat_spectra(x, SR, s.beats_s)
    ks = np.array([BR.onset_at(env, f) for f in frames])
    b = BR.find_bars(spec, chroma, bass, ks[:, 0], ks[:, 1])
    w.add("songBeatFrames", frames, "i32")
    w.add("beatSpec", spec, "f64")
    w.add("beatChroma", chroma, "f64")
    w.add("beatBass", bass, "f64")
    w.add("beatKick", ks[:, 0], "f64")
    w.add("beatSnare", ks[:, 1], "f64")
    w.meta.update(barsPerBar=b.per_bar, barsFirst=b.first, barsSim3=b.sim3, barsSim4=b.sim4,
                  barsStrength=b.strength, specBands=spec.shape[1])

    # bars, live: the live tracker's ticks fed to LiveBars
    lt2 = T.LiveTracker(SR)
    lb = BR.LiveBars(SR)
    seen, counts, per_bar, phase = 0, [], [], []
    for i in range(0, len(x), BLOCK):
        lt2.push(x[i:i + BLOCK])
        while seen < len(lt2.beats):
            lb.tick(lt2.beats[seen], lt2.clock.period, lambda a, c: x[int(a * o.hop):int(c * o.hop)],
                    lt2.env, lt2.frames_seen)
            counts.append(lb.count)
            per_bar.append(lb.shown[0] if lb.shown else 0)
            phase.append(lb.shown[1] if lb.shown else -1)
            seen += 1
    w.add("liveBarCount", counts, "i32")
    w.add("liveBarPerBar", per_bar, "i32")
    w.add("liveBarPhase", phase, "i32")
    w.save("tempo")
    print(f"bars: file {b.per_bar} a bar, first {b.first} (sim3 {b.sim3:.3f} sim4 {b.sim4:.3f}); live ends {lb.shown} after {lb.count} beats")
    print(f"tempo fixture: {len(x)/SR:.0f} s, {env.shape[0]} frames, {len(h)} updates, "
          f"live ends {h[-1][1].bpm:.2f}, song {s.tempo.bpm:.2f}, {len(s.beats_s)} beats, {len(w.blob)/1e6:.1f} MB")
    print("live:", " ".join(f"{t:.1f}:{e.bpm:.1f}" for t, e in h[::4]))
    print("curve:", " ".join(f"{t:.0f}:{b:.1f}" for t, b in zip(s.curve_s, s.curve_bpm)))


if __name__ == "__main__":
    main()
