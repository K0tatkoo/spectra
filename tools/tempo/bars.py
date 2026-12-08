"""Beats per bar and where beat 1 falls: the reference version (numpy).

Given the beats (tempo.analyse_song in file mode, the beat clock live), each
beat gets a few numbers from the sound between it and the next:
  - how much the spectrum changes going into it (sections, chords and bass
    lines change at the start of a bar),
  - how much the pitch content (chroma) changes going into it,
  - how strong the kick and the snare are on it (in most 4/4 music the kick
    is on 1 and the snare on 2 and 4).
Beats per bar: the beat-by-beat spectra repeat every bar, so whether they look
more alike 3 beats apart or 4 apart. Beat 1: of the 3 or 4 places in the bar,
the one where the weighted numbers stand out most.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SPEC_LO, SPEC_HI, SPEC_PER_OCT = 40.0, 8000.0, 3
CHROMA_LO, CHROMA_HI = 55.0, 1760.0
BASS_HI = 220.0


def beat_spectra(x: np.ndarray, sr: int, beats_s: np.ndarray, whole: bool = False):
    """Per beat interval: log band spectrum [n, bands], chroma [n, 12] and the
    bass's chroma (55-220 Hz) [n, 12]."""
    n = len(beats_s)
    nb = int(math.floor(math.log2(SPEC_HI / SPEC_LO) * SPEC_PER_OCT))
    edges = SPEC_LO * 2.0 ** (np.arange(nb + 1) / SPEC_PER_OCT)
    spec = np.zeros((n, nb))
    chroma = np.zeros((n, 12))
    bass = np.zeros((n, 12))
    period = np.median(np.diff(beats_s)) if n > 1 else 0.5
    for i in range(n):
        a = beats_s[i]
        b = beats_s[i + 1] if i + 1 < n else a + period
        i0, i1 = (0, len(x)) if whole else (int(a * sr), min(len(x), int(b * sr)))
        if i1 - i0 < 64:
            continue
        seg = x[i0:i1] * np.hanning(i1 - i0)
        nfft = 1 << int(math.ceil(math.log2(i1 - i0)))
        mag = np.abs(np.fft.rfft(seg, nfft)) * 2.0 / (i1 - i0)
        f = np.arange(len(mag)) * sr / nfft
        k = np.searchsorted(edges, f, side="right") - 1
        ok = (k >= 0) & (k < nb)
        np.add.at(spec[i], k[ok], mag[ok] ** 2)
        cnt = np.bincount(k[ok], minlength=nb)
        spec[i] = np.log1p(1e4 * spec[i] / np.maximum(1, cnt))
        c = (f >= CHROMA_LO) & (f <= CHROMA_HI)
        pc = np.mod(np.round(12 * np.log2(f[c] / 440.0)) + 9, 12).astype(int)   # 0 = C
        np.add.at(chroma[i], pc, mag[c] ** 2)
        s = chroma[i].sum()
        if s > 0:
            chroma[i] /= s
        cb = c & (f <= BASS_HI)
        pb = np.mod(np.round(12 * np.log2(f[cb] / 440.0)) + 9, 12).astype(int)
        np.add.at(bass[i], pb, mag[cb] ** 2)
        s = bass[i].sum()
        if s > 0:
            bass[i] /= s
    return spec, chroma, bass


def _z(v):
    v = np.asarray(v, float)
    sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-12 else v * 0


@dataclass
class BarParams:
    w_spec: float = 0.5       # spectrum change going into the beat
    w_chroma: float = 0.5     # chroma change going into the beat
    w_bass: float = 1.0       # bass-note change going into the beat
    w_kick: float = 0.5
    w_snare: float = 0.0      # snares sit on 2 and 4 (in pop, not in ballroom)
    three_bias: float = 0.15  # how much more alike 3 apart than 4 apart before calling it 3
    # live
    window_beats: int = 32    # the newest beats judged
    min_beats: int = 12       # before the first judgement
    switch_after: int = 4     # beats a new answer must hold before it is shown


def _cos_change(m):
    n = len(m)
    d = np.zeros(n)
    for i in range(1, n):
        a, b = m[i], m[i - 1]
        na, nb_ = np.linalg.norm(a), np.linalg.norm(b)
        d[i] = 1 - (a @ b) / (na * nb_) if na > 0 and nb_ > 0 else 0
    if n > 1:
        d[0] = d[1:].mean()
    return d


def onset_at(env, frame, start=0):
    """Kick and snare strength on a beat: the onset groups' peaks within 30 ms.
    `start` is the stream frame env's first row is."""
    lo, hi = max(0, frame - start - 3), min(env.shape[0], frame - start + 4)
    if hi <= lo:
        return 0.0, 0.0
    return float(env[lo:hi, 0].max()), float(env[lo:hi, 2].max())


def beat_cues(spec, chroma, bass, kick, snare):
    n = len(kick)
    dspec = np.zeros(n)
    for i in range(1, n):
        dspec[i] = np.abs(spec[i] - spec[i - 1]).mean()
    if n > 1:
        dspec[0] = dspec[1:].mean()
    dchroma = _cos_change(chroma)
    dbass = _cos_change(bass)
    return {"spec": _z(dspec), "chroma": _z(dchroma), "bass": _z(dbass), "kick": _z(kick), "snare": _z(snare)}


def bar_similarity(spec, lag):
    """How alike the beat spectra are `lag` beats apart (mean cosine)."""
    n = len(spec)
    if n <= lag + 2:
        return 0.0
    a = spec[lag:] - spec.mean(axis=0)
    b = spec[:-lag] - spec.mean(axis=0)
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    ok = den > 1e-12
    return float((num[ok] / den[ok]).mean()) if ok.any() else 0.0


@dataclass
class Bars:
    per_bar: int          # beats per bar, 3 or 4
    first: int            # index of a beat that is beat 1
    sim3: float
    sim4: float
    strength: float       # how clearly beat 1 stood out


def find_bars(spec, chroma, bass, kick, snare, p: BarParams = BarParams(), per_bar=None) -> Bars:
    cues = beat_cues(spec, chroma, bass, np.asarray(kick, float), np.asarray(snare, float))
    c = (p.w_spec * cues["spec"] + p.w_chroma * cues["chroma"] + p.w_bass * cues["bass"]
         + p.w_kick * cues["kick"] + p.w_snare * cues["snare"])
    s3, s4 = bar_similarity(spec, 3), bar_similarity(spec, 4)
    m = per_bar or (3 if s3 > s4 + p.three_bias else 4)
    best, first, means = -1e9, 0, []
    for ph in range(m):
        v = c[ph::m].mean() if len(c[ph::m]) else 0
        means.append(v)
        if v > best:
            best, first = v, ph
    others = [v for k, v in enumerate(means) if k != first]
    strength = best - (np.mean(others) if others else 0)
    return Bars(m, first, s3, s4, float(strength))


class LiveBars:
    """Bars for live mode: each beat the clock ticks, the sound since the beat
    before is summed into that beat's spectra, and the newest window_beats
    are judged. A new answer (3 or 4 a bar, or where 1 falls) is shown only
    once it has held for switch_after beats in a row."""

    def __init__(self, sr: int, p: BarParams = BarParams()):
        self.sr, self.p = sr, p
        self.spec, self.chroma, self.bass, self.kick, self.snare = [], [], [], [], []
        self.count = 0             # beats judged
        self.shown = None          # (per_bar, phase): beat k is a 1 when k % per_bar == phase
        self.pending, self.held = None, 0
        self.last = None           # frame of the newest beat, not judged yet
        self.locked = False        # the listener set where 1 is

    def tick(self, frame: float, period: float, audio, env: np.ndarray, env_end: int):
        """The beat clock ticked on `frame` (period in frames). The clock can skip
        a tick when the tempo shifts, or tick twice close together; beats are
        counted by time, so a gap of three periods is three beats (its sound
        split evenly), and a tick under half a period after the last is ignored.
        `audio(a, b)` gives the sound between two frames."""
        if self.last is None:
            self.last = frame
            return self.shown
        k = int(round((frame - self.last) / period))
        if k < 1:
            return self.shown
        step = (frame - self.last) / k
        for j in range(k):
            a = self.last + j * step
            self.beat(audio(a, a + step), int(round(a)), env, env_end)
        self.last = frame
        return self.shown
    def beat(self, segment: np.ndarray, frame: int, env: np.ndarray, env_end: int):
        """A beat whose sound is complete: `segment` is the sound from it to the
        beat after it (as in file mode), `frame` its onset frame, and `env` the
        onset rows ending at frame env_end (exclusive). Called when the beat
        after it arrives, so the newest beat is always one ahead."""
        s, c, b = beat_spectra(segment, self.sr, np.array([0.0]), whole=True)
        k, sn = onset_at(env, frame, env_end - env.shape[0])
        keep = self.p.window_beats
        for lst, v in ((self.spec, s[0]), (self.chroma, c[0]), (self.bass, b[0]), (self.kick, k), (self.snare, sn)):
            lst.append(v)
            del lst[:-keep]
        self.count += 1
        n = len(self.kick)
        if n < self.p.min_beats:
            return self.shown
        r = find_bars(np.array(self.spec), np.array(self.chroma), np.array(self.bass), self.kick, self.snare, self.p)
        first_abs = self.count - n + r.first          # absolute index of a beat 1
        guess = (r.per_bar, first_abs % r.per_bar)
        if self.locked:
            return self.shown
        if self.shown is None:
            self.shown = guess
        elif guess != self.shown:
            if guess == self.pending:
                self.held += 1
            else:
                self.pending, self.held = guess, 1
            if self.held >= self.p.switch_after:
                self.shown, self.pending, self.held = guess, None, 0
        else:
            self.pending, self.held = None, 0
        return self.shown

    def set_one(self, k: int):
        """The listener says beat k is a 1: shown from now on, until reset."""
        if self.shown is None:
            return
        m = self.shown[0]
        self.shown = (m, k % m)
        self.locked = True

    def newest_position(self):
        """Where the newest beat (one after the last fed) falls in its bar, 0 = beat 1."""
        return self.position(self.count)

    def position(self, k: int):
        """Where beat k (0 = the first beat fed) falls in its bar, 0 = beat 1."""
        if self.shown is None:
            return None
        m, ph = self.shown
        return (k - ph) % m
