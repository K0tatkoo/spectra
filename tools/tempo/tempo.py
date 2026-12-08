"""Spectra's tempo tracker, the reference version (numpy only).

The iPhone engine (ios/SpectraCore/Sources/SpectraCore/dsp/TempoTracker.swift) is
a port of this file and is checked against results it writes; Android and
Windows will port the Swift. Everything is defined in seconds and hertz, so it
runs at any sample rate.

The method, in four steps:

1. Onsets. A 46 ms Hann STFT every 10 ms (100 frames a second), log-spaced
   bands, log-compressed, and the rise of each band since the previous frame
   (SuperFlux: the previous frame is max-filtered across neighbouring bands, so
   vibrato and glides don't count as new notes). The rises are summed into
   four groups: kick/bass, low mids, high mids (snare crack), and hats.
2. Periodicity. Over the newest few seconds, each group's onset curve is
   high-passed, windowed and autocorrelated; the four normalised
   autocorrelations are averaged, so a song whose pulse is all in the hats
   counts as much as one whose pulse is all in the kick.
3. Tempo candidates. Each tempo on a fine log grid (40-250 BPM) is scored by
   the autocorrelation at one, two, three and four beats: a pulse train, so a
   real tempo collects support from its own multiples.
4. The count. Half and double time score alike, so which one to show is a
   convention: DJ convention (drum & bass 174, dubstep 140, hip-hop 90),
   a plateau of preference over 88-178 BPM falling off outside it. The
   other count is offered beside it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

FPS_TARGET = 100.0           # onset frames per second
WINDOW_S = 0.046             # STFT window
BANDS_PER_OCTAVE = 6
F_LO, F_HI = 30.0, 16000.0
GROUP_EDGES = (150.0, 800.0, 4000.0)   # kick/bass | low mids | high mids | hats
LOG_GAIN = 1000.0
BPM_LO, BPM_HI = 40.0, 250.0
GRID_STEP = 0.002            # log-grid step (0.2 %)
NO_BEAT_CONF = 0.03          # below: "no steady beat" (acc2 ~40-75 % there)
GOOD_CONF = 0.08             # at or above: a confident reading (acc2 ~95 %)
MIN_ACTIVITY = 0.003         # onsets per unit of level; steady pads sit near 0.001


def stft_layout(sr: int):
    hop = int(round(sr / FPS_TARGET))
    n_fft = 1 << int(math.ceil(math.log2(WINDOW_S * sr)))
    return hop, n_fft


def band_matrix(sr: int, n_fft: int):
    """Triangular log-spaced bands over the rfft bins; bands narrower than a
    bin are merged. Returns (matrix [bands, bins], centre Hz per band)."""
    hi = min(F_HI, sr / 2 * 0.95)
    n = int(math.floor(math.log2(hi / F_LO) * BANDS_PER_OCTAVE))
    edges = F_LO * 2.0 ** (np.arange(n + 2) / BANDS_PER_OCTAVE)
    freqs = np.arange(n_fft // 2 + 1) * sr / n_fft
    rows, centres = [], []
    for b in range(n):
        lo, c, up = edges[b], edges[b + 1], edges[b + 2]
        w = np.zeros_like(freqs)
        rise = (freqs >= lo) & (freqs <= c)
        fall = (freqs > c) & (freqs <= up)
        w[rise] = (freqs[rise] - lo) / (c - lo)
        w[fall] = (up - freqs[fall]) / (up - c)
        if w.sum() == 0:            # narrower than a bin: the nearest bin
            w[int(round(c * n_fft / sr))] = 1.0
        w /= w.sum()
        if rows and np.argmax(w) == np.argmax(rows[-1]) and w.max() == 1.0:
            continue                # the same single bin as the band below
        rows.append(w)
        centres.append(c)
    return np.array(rows, dtype=np.float32), np.array(centres)


class Onsets:
    """Streaming onset groups: push samples, read 5 values per 10 ms frame: the
    four groups' rises, then the frame's level (the sum of its log bands),
    which says whether there is anything to have a beat at all."""

    def __init__(self, sr: int):
        self.sr = sr
        self.hop, self.n_fft = stft_layout(sr)
        self.fps = sr / self.hop
        self.window = np.hanning(self.n_fft + 1)[:-1].astype(np.float32)
        self.scale = 2.0 / self.window.sum()
        self.bands, self.centres = band_matrix(sr, self.n_fft)
        self.group_of = np.searchsorted(GROUP_EDGES, self.centres)
        self.buf = np.zeros(self.n_fft, dtype=np.float32)
        self.fill = self.n_fft - self.hop
        self.prev = None

    def frames(self, x: np.ndarray) -> np.ndarray:
        """All complete frames in x (with what was pushed before), [frames, 4]."""
        x = np.asarray(x, dtype=np.float32)
        joined = np.concatenate([self.buf[: self.fill], x])
        count = max(0, (len(joined) - self.n_fft) // self.hop + 1)
        out = np.zeros((count, 5), dtype=np.float32)
        if count:
            idx = np.arange(self.n_fft)[None, :] + self.hop * np.arange(count)[:, None]
            spec = np.abs(np.fft.rfft(joined[idx] * self.window, axis=1)) * self.scale
            logb = np.log1p(LOG_GAIN * (spec @ self.bands.T))          # [frames, bands]
            prev = np.vstack([self.prev if self.prev is not None else logb[:1], logb[:-1]])
            pm = prev.copy()                                           # max over neighbours
            pm[:, 1:] = np.maximum(pm[:, 1:], prev[:, :-1])
            pm[:, :-1] = np.maximum(pm[:, :-1], prev[:, 1:])
            rise = np.maximum(0.0, logb - pm)
            for g in range(4):
                out[:, g] = rise[:, self.group_of == g].sum(axis=1)
            out[:, 4] = logb.sum(axis=1)
            self.prev = logb[-1:]
        keep = len(joined) - count * self.hop
        tail = joined[count * self.hop:]
        self.buf[: len(tail)] = tail
        self.fill = keep
        return out


def onsets_of(x: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    o = Onsets(sr)
    return o.frames(x), o.fps


# ---------------------------------------------------------------- periodicity

def bpm_grid():
    n = int(math.floor(math.log(BPM_HI / BPM_LO) / GRID_STEP)) + 1
    return BPM_LO * np.exp(GRID_STEP * np.arange(n))


@dataclass
class Params:
    window_s: float = 8.0
    highpass_s: float = 0.5
    comb: tuple = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)  # weight of the ACF at 1..6 beats
    group_weights: tuple = (1.0, 1.0, 1.0, 1.0)
    plateau: tuple = (76.0, 178.0)            # DJ convention
    falloff_oct: float = 0.18                 # Gaussian width outside the plateau, octaves
    acf_power: float = 1.0                    # generalized autocorrelation exponent
    sub_beat: float = 1.0                     # weight of the ACF at half a beat
    # live mode
    update_s: float = 0.5                     # a new estimate this often
    smooth_s: float = 4.0                     # time constant of the averaged tempogram
    hold: float = 0.15                        # bonus for staying near the shown tempo
    hold_width: float = 0.03                  # ... within this fraction of it
    clock_s: float = 0.1                      # the beat clock re-aligns this often
    clock_look_s: float = 6.0                 # ... to this many seconds of onsets
    clock_pull: float = 0.5                   # ... moving this share of the way


def _movavg(x, n):
    if n <= 1:
        return x
    k = np.ones(n) / n
    pad = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def acf(env: np.ndarray, fps: float, p: Params) -> np.ndarray:
    """Average normalised autocorrelation of the groups' onset curves, [lags]."""
    n = env.shape[0]
    w = np.hanning(n + 2)[1:-1]
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    total = np.zeros(n)
    wsum = 0.0
    for g in range(4):
        gw = p.group_weights[g]
        if gw == 0:
            continue
        e = env[:, g].astype(np.float64)
        e = e - _movavg(e, int(round(p.highpass_s * fps)))
        e *= w
        f = np.fft.rfft(e, nfft)
        pw = np.abs(f) ** (2 * p.acf_power)
        r = np.fft.irfft(pw, nfft)[:n]
        if r[0] <= 1e-12:
            continue
        total += gw * r / r[0]
        wsum += gw
    return total / wsum if wsum else total


def _at(r, lag):
    """r at fractional lags (linear interpolation); 0 past the end."""
    out = np.zeros_like(lag)
    ok = lag < len(r) - 1
    i = np.floor(lag[ok]).astype(int)
    frac = lag[ok] - i
    out[ok] = r[i] * (1 - frac) + r[i + 1] * frac
    return out


def comb_scores(r: np.ndarray, fps: float, p: Params, grid=None) -> np.ndarray:
    """Pulse-train score per tempo: the autocorrelation at 1..4 beats, plus
    the half beat (sub_beat), which a dotted or triplet period lacks."""
    grid = bpm_grid() if grid is None else grid
    beat = 60.0 * fps / grid
    s = np.zeros_like(grid)
    for k, a in enumerate(p.comb, start=1):
        if a:
            s += a * _at(r, k * beat)
    if p.sub_beat:
        s += p.sub_beat * _at(r, 0.5 * beat)
    return s / (sum(p.comb) + p.sub_beat)


def prior(grid: np.ndarray, p: Params) -> np.ndarray:
    lo, hi = p.plateau
    lg = np.log2(grid)
    d = np.maximum(0.0, np.maximum(np.log2(lo) - lg, lg - np.log2(hi)))
    return np.exp(-0.5 * (d / p.falloff_oct) ** 2)


def _refine(grid, s, i):
    if 0 < i < len(s) - 1:
        a, b, c = s[i - 1], s[i], s[i + 1]
        den = a - 2 * b + c
        if den < 0:
            off = 0.5 * (a - c) / den
            return float(grid[i] * math.exp(GRID_STEP * off))
    return float(grid[i])


@dataclass
class Estimate:
    bpm: float
    other: float          # the other count (half or double)
    confidence: float
    scores: np.ndarray = field(repr=False, default=None)
    activity: float = 1.0

    @property
    def steady(self) -> bool:
        return self.confidence >= NO_BEAT_CONF and self.activity >= MIN_ACTIVITY


def activity(env: np.ndarray) -> float:
    """How much rises compared with how much sound: near zero for a held chord."""
    return float(env[:, :4].sum(axis=1).mean() / max(1e-9, env[:, 4].mean()))


def choose(scores: np.ndarray, p: Params, grid=None) -> Estimate:
    grid = bpm_grid() if grid is None else grid
    pos = np.maximum(scores, 0.0)
    i = int(np.argmax(pos * prior(grid, p)))
    bpm = _refine(grid, scores, i)
    # the other count: half or double, whichever the music supports more
    cands = []
    for f in (0.5, 2.0):
        t = bpm * f
        if BPM_LO <= t <= BPM_HI:
            j = int(round(math.log(t / BPM_LO) / GRID_STEP))
            lo, hi = max(0, j - 3), min(len(grid), j + 4)
            jj = lo + int(np.argmax(scores[lo:hi]))
            cands.append((scores[jj], _refine(grid, scores, jj)))
    other = max(cands)[1] if cands else bpm
    conf = float(scores[i] - np.median(scores))
    return Estimate(bpm, other, conf, scores)


def song_acf(env: np.ndarray, fps: float, p: Params) -> np.ndarray:
    """The windowed autocorrelation averaged over the whole song, a window
    every second (the comb is linear, so this equals averaging tempograms)."""
    win = int(round(p.window_s * fps))
    hop = int(round(1.0 * fps))
    if env.shape[0] <= win:
        return acf(env, fps, p)
    acc = np.zeros(win)
    count = 0
    for start in range(0, env.shape[0] - win + 1, hop):
        acc += acf(env[start:start + win], fps, p)
        count += 1
    return acc / count


def song_tempo(env: np.ndarray, fps: float, p: Params = Params()) -> Estimate:
    """Whole-song tempo (file mode)."""
    grid = bpm_grid()
    e = choose(comb_scores(song_acf(env, fps, p), fps, p, grid), p, grid)
    e.activity = activity(env)
    return e


class LiveTracker:
    """Causal tempo for the mic and other apps: a fresh tempogram over the newest
    window every update_s, averaged with a time constant of smooth_s, and a
    small bonus for staying near the tempo on screen, so the count doesn't
    flip between 87 and 174 from one update to the next."""

    def __init__(self, sr: int, p: Params = Params()):
        self.p = p
        self.onsets = Onsets(sr)
        self.fps = self.onsets.fps
        self.win = int(round(p.window_s * self.fps))
        self.step = int(round(p.update_s * self.fps))
        self.clock_step = int(round(p.clock_s * self.fps))
        self.clock = BeatClock(self.fps, p.clock_look_s, p.clock_pull)
        self.keep = max(self.win, self.clock.look)
        self.env = np.zeros((0, 5), dtype=np.float32)
        self.grid = bpm_grid()
        self.prior = prior(self.grid, p)
        self.avg = None
        self.shown = None
        self.current = None        # the newest Estimate
        self.frames_seen = 0
        self.history = []          # (seconds, Estimate)
        self.beats = []            # frames the clock ticked on (for tests)

    def push(self, x: np.ndarray):
        """Frame by frame, so updates land on the same frames whatever the
        block size: the tempo every update_s, the beat clock every clock_s."""
        f = self.onsets.frames(x)
        for row in f:
            self.env = np.vstack([self.env, row[None, :]])[-self.keep:]
            self.frames_seen += 1
            now = self.frames_seen
            if now % self.step == 0 and self.env.shape[0] >= self.win // 2:   # 4 s before the first guess
                self._update()
            if now % self.clock_step == 0 and self.current is not None and self.current.steady:
                self.clock.update(beat_curve(self.env, self.fps), now, self.current.bpm)
            if self.current is not None and self.current.steady and self.clock.next is not None:
                while self.clock.next < now:
                    self.beats.append(self.clock.next)
                    self.clock.next += self.clock.period

    def _update(self):
        p, g = self.p, self.grid
        s = comb_scores(acf(self.env[-self.win:], self.fps, p), self.fps, p, g)
        a = math.exp(-p.update_s / p.smooth_s)
        self.avg = s if self.avg is None else a * self.avg + (1 - a) * s
        pos = np.maximum(self.avg, 0.0) * self.prior
        if self.shown is not None:
            d = np.log(g / self.shown) / math.log1p(p.hold_width)
            pos = pos * (1.0 + p.hold * np.exp(-0.5 * d * d))
        i = int(np.argmax(pos))
        e = choose_at(self.avg, i, p, g)
        e.activity = activity(self.env[-self.win:])
        self.shown = e.bpm if e.steady else None
        if not e.steady:
            self.clock.next = None
        self.current = e
        self.history.append((self.frames_seen / self.fps, e))
        return e


def choose_at(scores, i, p, grid):
    """Estimate for grid index i (the same as choose(), with i given)."""
    bpm = _refine(grid, scores, i)
    cands = []
    for f in (0.5, 2.0):
        t = bpm * f
        if BPM_LO <= t <= BPM_HI:
            j = int(round(math.log(t / BPM_LO) / GRID_STEP))
            lo, hi = max(0, j - 3), min(len(grid), j + 4)
            jj = lo + int(np.argmax(scores[lo:hi]))
            cands.append((scores[jj], _refine(grid, scores, jj)))
    other = max(cands)[1] if cands else bpm
    return Estimate(bpm, other, float(scores[i] - np.median(scores)), None)


# ------------------------------------------------------------------ beats

BEAT_WEIGHTS = (1.0, 1.0, 1.0, 1.0)


def beat_curve(env: np.ndarray, fps: float, weights=None) -> np.ndarray:
    """One onset curve for placing beats: the four groups, each scaled to unit
    spread, weighted, summed, high-passed over half a second and rectified."""
    e = env[:, :4].astype(np.float64)
    e = e / np.maximum(1e-9, e.std(axis=0))
    o = e @ np.asarray(BEAT_WEIGHTS if weights is None else weights)
    o = np.maximum(0.0, o - _movavg(o, int(round(0.5 * fps))))
    return o / max(1e-9, o.std())


def tempo_curve(env: np.ndarray, fps: float, p: Params = Params(),
                step_cost: float = 30.0, jump_cost: float = 4.0, band: float = 0.05):
    """Tempo over the song (file mode): a tempogram every second, then the
    path through it (Viterbi) that best follows each window's peaks while
    paying step_cost per octave of drift and jump_cost for a sudden change
    (a DJ transition, a new section). Returns (seconds, bpm, confidence)."""
    g = bpm_grid()
    win, hop = int(round(p.window_s * fps)), int(round(fps))
    starts = list(range(0, max(1, env.shape[0] - win + 1), hop))
    pr = np.log(prior(g, p) + 1e-6)
    S = np.array([comb_scores(acf(env[s:s + win], fps, p), fps, p, g) for s in starts])
    conf = np.array([s.max() - np.median(s) for s in S])
    E = np.log(np.maximum(S / np.maximum(1e-9, S.max(axis=1, keepdims=True)), 1e-3)) + pr
    B = int(round(math.log1p(band) / GRID_STEP))
    per_step = step_cost * GRID_STEP / math.log(2)
    V = E[0].copy()
    back = np.zeros(S.shape, dtype=np.int32)
    for w in range(1, len(S)):
        best = np.full_like(V, -np.inf)
        arg = np.zeros(len(V), dtype=np.int32)
        for d in range(-B, B + 1):
            src = np.roll(V, d) - per_step * abs(d)
            idx = (np.arange(len(V)) - d)
            if d > 0:
                src[:d] = -np.inf
            elif d < 0:
                src[d:] = -np.inf
            better = src > best
            best[better] = src[better]
            arg[better] = idx[better]
        j = int(np.argmax(V))
        jump = V[j] - jump_cost
        jumped = jump > best
        best[jumped] = jump
        arg[jumped] = j
        V = best + E[w]
        back[w] = arg
    path = np.zeros(len(S), dtype=np.int32)
    path[-1] = int(np.argmax(V))
    for w in range(len(S) - 1, 0, -1):
        path[w - 1] = back[w, path[w]]
    secs = (np.array(starts) + win / 2) / fps
    bpm = np.array([_refine(g, S[w], path[w]) for w in range(len(S))])
    return secs, bpm, conf


def track_beats(o: np.ndarray, period: np.ndarray, tightness: float = 100.0) -> np.ndarray:
    """Beat frames by dynamic programming (Ellis 2007): each frame's best
    chain of beats, where a beat's predecessor should sit one local period
    back. period[t] is the local beat period in frames."""
    n = len(o)
    score = o.copy()
    back = np.full(n, -1)
    for t in range(n):
        P = period[t]
        lo, hi = int(round(t - 2 * P)), int(round(t - P / 2))
        if hi <= 0:
            continue
        taus = np.arange(max(0, lo), hi)
        cand = score[taus] - tightness * np.log((t - taus) / P) ** 2
        k = int(np.argmax(cand))
        score[t] = o[t] + cand[k]
        back[t] = taus[k]
    P = period[-1]
    tail = np.arange(max(0, n - int(round(P))), n)
    t = int(tail[np.argmax(score[tail])])
    beats = []
    while t >= 0:
        beats.append(t)
        t = back[t]
    return np.array(beats[::-1])


@dataclass
class SongTempo:
    tempo: Estimate
    curve_s: np.ndarray
    curve_bpm: np.ndarray
    curve_conf: np.ndarray
    beats_s: np.ndarray


def analyse_song(env: np.ndarray, fps: float, p: Params = Params()) -> SongTempo:
    """Everything file mode shows: the song's tempo, the tempo over time, and
    every beat."""
    est = song_tempo(env, fps, p)
    secs, bpm, conf = tempo_curve(env, fps, p)
    # keep the curve at the song's count (the Viterbi may sit an octave off)
    fold = np.where(bpm > est.bpm * 1.41, 0.5, np.where(bpm < est.bpm / 1.41, 2.0, 1.0))
    bpm = bpm * fold
    frames = np.arange(env.shape[0]) / fps
    local = np.interp(frames, secs, bpm) if len(secs) > 1 else np.full(len(frames), est.bpm)
    beats = track_beats(beat_curve(env, fps), 60.0 * fps / local)
    return SongTempo(est, secs, bpm, conf, beats / fps)


class BeatClock:
    """The live beat flash: a clock that ticks once a beat, pulled into phase
    with the music at every update. measure() finds where the beats of the
    newest seconds fall (a comb over the onset curve, recent beats counting
    most); the clock moves a share of the way there, so one smeared beat
    can't make it jump."""

    def __init__(self, fps: float, look_s: float = 4.0, pull: float = 0.35):
        self.fps, self.look, self.pull = fps, int(round(look_s * fps)), pull
        self.next = None          # frame of the next beat
        self.period = None

    def update(self, o: np.ndarray, now: int, bpm: float):
        """o: the beat curve's newest frames, ending at frame `now` (exclusive)."""
        P = 60.0 * self.fps / bpm
        o = o[-self.look:]
        n = len(o)
        if n < 2 * P:
            return
        phases = np.arange(0, P, 0.25)
        score = np.zeros_like(phases)
        k = 0
        while True:
            pos = n - 1 - phases - k * P
            if pos[-1] < 0:
                break
            ok = pos >= 0
            i = np.floor(pos[ok]).astype(int)
            fr = pos[ok] - i
            nxt = np.minimum(i + 1, n - 1)
            score[ok] += math.exp(-k * P / (2.0 * self.fps)) * (o[i] * (1 - fr) + o[nxt] * fr)
            k += 1
        last = now - 1 - phases[int(np.argmax(score))]
        measured_next = last + P * math.ceil((now - last) / P)
        if self.next is None or self.period is None or abs(P / self.period - 1) > 0.04:
            self.next, self.period = measured_next, P
            return
        self.period = P
        while self.next < now:
            self.next += P
        err = (measured_next - self.next + P / 2) % P - P / 2
        self.next += self.pull * err
