"""The notes a vocal line sings, so a generated synth lead can play them (v12, train/STEMS.md, "v12").

In real hardstyle the lead synth often plays the vocal's own melody, or answers it in the gaps in the same key.
Every training mix so far was a made-up song or a stack of parts from unrelated songs, and the mixer's synths
play their own tunes at their own tempo: the model never heard a voice and a synth on the same notes, so it
could tell them apart by "these two do not fit together", a cue real songs do not give. live2a's vocals hold
37 % of the vocal band against the app's 50 %, and in One Chance vocals and synth swap the sound 17.5 times a
minute (the app 10).

- `track`: YIN pitch (de Cheveigné & Kawahara 2002) every 10 ms at 16 kHz, 70-1000 Hz, with a voiced flag.
- `sung_notes`: the line as notes: the singer's own tuning taken out, rounded to semitones, runs of one pitch
  at least 80 ms long, or nothing when the line is not a melody (rap, speech, chops, a layered choir). Read speech
  still passes about one 8 s window in six (LibriTTS-R, 2026-12-08), so the mixer never offers it (mixer.is_speech).
- `answer_notes`: call and response: the end of each phrase played again in the gap after it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

RATE = 44100
PITCH_RATE = 16000
HOP = 160          # 10 ms at 16 kHz
WIN = 640          # 40 ms of signal compared with itself
FMIN, FMAX = 70.0, 1000.0
THRESHOLD = 0.15   # YIN's absolute threshold on the normalised difference
VOICED = 0.25      # a frame whose best dip is above this is not pitched
FRAME = HOP / PITCH_RATE


@dataclass
class SungNote:
    start: float   # seconds
    dur: float
    midi: int
    legato: bool   # it follows the note before with no gap: a slide, as the voice did


def track(x: np.ndarray, rate: int = RATE) -> tuple[np.ndarray, np.ndarray]:
    """Per 10 ms frame: (MIDI pitch, voiced). x: (C, N) or (N,) at `rate`."""
    mono = x.mean(0) if x.ndim == 2 else x
    y = signal.resample_poly(np.asarray(mono, dtype=np.float64), PITCH_RATE, rate)
    tau_max = int(PITCH_RATE / FMIN)
    tau_min = int(PITCH_RATE / FMAX)
    length = WIN + tau_max
    count = (len(y) - length) // HOP + 1
    if count <= 0:
        return np.zeros(0), np.zeros(0, dtype=bool)
    frames = y[np.arange(length)[None, :] + HOP * np.arange(count)[:, None]]
    nfft = 1 << int(np.ceil(np.log2(length + WIN)))
    # d(tau) = sum_{j<W} (x_j - x_{j+tau})^2 = e0 + e(tau) - 2 r(tau), r by FFT
    r = np.fft.irfft(np.conj(np.fft.rfft(frames[:, :WIN], nfft)) * np.fft.rfft(frames, nfft), nfft)[:, :tau_max + 1]
    sq = np.concatenate([np.zeros((count, 1)), np.cumsum(frames ** 2, axis=1)], axis=1)
    taus = np.arange(tau_max + 1)
    e_tau = sq[:, taus + WIN] - sq[:, taus]
    d = np.maximum(sq[:, WIN:WIN + 1] + e_tau - 2 * r, 0.0)
    cum = np.cumsum(d[:, 1:], axis=1)
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] * taus[1:] / np.maximum(cum, 1e-12)
    energy = sq[:, WIN] / WIN
    loud = energy > np.percentile(energy, 95) * 10 ** (-35 / 10) + 1e-12
    midi = np.zeros(count)
    voiced = np.zeros(count, dtype=bool)
    for i in range(count):
        c = cmnd[i]
        under = np.nonzero(c[tau_min:] < THRESHOLD)[0]
        if len(under):
            t = tau_min + int(under[0])
            while t + 1 <= tau_max and c[t + 1] < c[t]:  # down to the bottom of that dip
                t += 1
        else:
            t = tau_min + int(np.argmin(c[tau_min:]))
        if c[t] > VOICED or not loud[i] or t >= tau_max:
            continue
        if 0 < t < tau_max:  # parabolic interpolation of the dip
            a, b, e = c[t - 1], c[t], c[t + 1]
            den = a - 2 * b + e
            t = t + (0.5 * (a - e) / den if abs(den) > 1e-12 else 0.0)
        midi[i] = 69 + 12 * np.log2(PITCH_RATE / t / 440.0)
        voiced[i] = True
    return midi, voiced


def sung_notes(x: np.ndarray, rate: int = RATE, min_note: float = 0.08) -> list[SungNote]:
    """The melody a vocal line sings, or [] when it does not sing one clearly enough to play along with."""
    midi, voiced = track(x, rate)
    if voiced.sum() < 20:
        return []
    m = midi.copy()
    # Octave errors and wobble: a 5-frame median over the voiced frames of each run.
    runs = _runs(voiced)
    for a, b in runs:
        if b - a >= 3:
            m[a:b] = signal.medfilt(m[a:b], 5 if b - a >= 5 else 3)
    # The singer's own tuning (an a cappella is rarely at A = 440 Hz): the circular mean of the cents.
    ang = 2 * np.pi * m[voiced]
    tune = np.angle(np.mean(np.exp(1j * ang))) / (2 * np.pi)
    q = np.round(m - tune).astype(int)
    notes: list[SungNote] = []
    for a, b in runs:
        i = a
        while i < b:
            j = i + 1
            while j < b and q[j] == q[i]:
                j += 1
            if (j - i) * FRAME >= min_note:
                start = float(i * FRAME)
                legato = bool(notes) and abs(notes[-1].start + notes[-1].dur - start) < 0.03
                notes.append(SungNote(start, float((j - i) * FRAME), int(q[i]), bool(legato)))
            i = j
    # One pitch broken by a blip: join it back.
    joined: list[SungNote] = []
    for n in notes:
        if joined and joined[-1].midi == n.midi and n.start - (joined[-1].start + joined[-1].dur) < 0.06:
            joined[-1].dur = n.start + n.dur - joined[-1].start
        else:
            joined.append(n)
    sung = sum(n.dur for n in joined)
    seconds = len(midi) * FRAME
    if (len(joined) < 4 or sung < 0.2 * seconds or sung < 0.5 * voiced.sum() * FRAME
            or max(n.midi for n in joined) - min(n.midi for n in joined) > 24):
        return []  # rap, speech, chops or a choir: no single line to double
    return joined


def answer_notes(notes: list[SungNote], seconds: float, rng) -> list[SungNote]:
    """Call and response: in each gap of at least 0.4 s after a phrase, the phrase's last 2-5 notes again,
    squeezed to fit the gap if they must."""
    out: list[SungNote] = []
    phrases: list[list[SungNote]] = []
    for n in notes:
        if phrases and n.start - (phrases[-1][-1].start + phrases[-1][-1].dur) < 0.25:
            phrases[-1].append(n)
        else:
            phrases.append([n])
    for k, ph in enumerate(phrases):
        gap0 = ph[-1].start + ph[-1].dur
        gap1 = phrases[k + 1][0].start if k + 1 < len(phrases) else seconds
        if gap1 - gap0 < 0.4:
            continue
        tail = ph[-int(rng.integers(2, 6)):]
        t0 = gap0 + float(rng.uniform(0.0, 0.1))
        span = tail[-1].start + tail[-1].dur - tail[0].start
        room = gap1 - t0 - 0.05
        if room <= 0.15:
            continue
        squeeze = min(1.0, room / max(span, 1e-3))
        for n in tail:
            out.append(SungNote(t0 + (n.start - tail[0].start) * squeeze, n.dur * squeeze, n.midi, n.legato))
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of each run of True."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]))
