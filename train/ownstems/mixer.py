"""Made-up songs for training: every example is a fresh mix of clean stems.

One example = five stereo stems of `seconds` each, and their sum, the mix:

- Each stem is drawn from the catalog (one clip, sometimes two layered), from
  a different source and song than the others, at a random level, and is
  sometimes left out altogether: a model must hear songs without vocals,
  drums or synth as often as songs with them.
- Or, now and then, a made-up hardstyle song: drums, reverse bass and synths
  from one generated song (synthsplit/hardstyle.py, synthsplit/procsynth.py) at
  145-158 BPM in a minor key, the synths ducked by the kick, mixed with a
  hardstyle balance and always mastered loud. Its parts are never mixed with
  catalog drums, bass or synth (a pop bass at another tempo made the first
  renders a mess); only a vocal now and then, and rarely, low, an "other" part.
- Stems are levelled by perceived loudness (LUFS, ownstems/loudness.py), not
  RMS: at equal RMS a bright guitar sounds up to ~12 dB louder than a bass.
- Each stem gets its own colour: random EQ, a pan or width, polarity, and for
  vocals a production chain (doubling, delay, reverb, saturation), since free
  singing data is dry exercises and real vocals never are.
- No stem owns a frequency range. The free sources differ in their top end
  (E-GMD and Slakh drums reach 20 kHz; ccMixter's MP3s stop near 15, VocalSet
  near 12, LibriTTS-R at 11, Slakh's synths near 9), and v1 learned "sound
  above 16 kHz is drums" from that alone (train/STEMS.md). So whole examples
  are band-limited as MP3s and streams are, single stems are band-limited at
  random, dark catalog synths and "other" parts are driven bright now and
  then, and drums, synth and "other" get a reverb as vocals do.
- A drum's sub is bass. Everything a drum stem holds below 120 Hz goes to the
  bass label, from the hit on, and drums keep what is above it (the app's lanes
  split the owner's hardstyle so: its drums hold almost no sub). v3 judged each
  kick "held 808 or short kick" and flipped whole passages of the owner's songs
  to drums; it had also never learned that a steady low tone is bass, so
  generated songs get a sub-bass line now and then, and clean and held kicks.
- Stereo space is every lane's (v6). v5 learned "wide, diffuse sound is vocals":
  in training, mostly vocals went through a reverb whose left and right are
  unrelated, and whole mixes sat far narrower than released masters
  (train/STEMS.md, "Why v5's vocals take everything"). So any stem but bass
  may go through a short decorrelating diffuser above a low crossover (as
  stereo recordings, wideners and spaced mics leave it), generated synths and
  drums get the mixer's reverb too, a share of vocals stays dry and centred,
  and whole mixes get a random width: their side, above the crossover, scaled
  the same on every stem, up to as wide as the owner's masters and past them.
- A master bus: compression and limiting to a random loudness, as released
  music has (hardstyle masters run near -6 dB RMS). The gain is worked out on
  the mix and applied to every stem alike, so the stems still sum to the mix
  exactly. Nothing non-linear touches the mix itself.

- A drop's growl is synth above ~120 Hz and bass below (v9): a share of
  examples is a generated growl or wobble bass with no catalog bass, its sub
  moved to the bass label as a drum's is (train/STEMS.md, "v9").
- Real songs (v10). A share of examples is one ccMixter upload's own parts
  mixed together in time, as its producer recorded them: the only coherent,
  non-hardstyle songs the model hears (train/STEMS.md, "v10").
- Horns and reeds are "other" (v10): weighted up, sometimes through a harmon
  mute, and often next to a rapped or sung vocal in the same example.
- EDM-processed vocal lines are vocals (v10): pitched with their formants,
  driven, squashed, pumped, filtered.
- Vocal chops are vocals (v8). A share of catalog vocals is cut into chops, as
  EDM and hardstyle drops use them: short slices of the take, pitched by speed,
  gated, placed on the beat grid in a repeating pattern. v7's formant leads
  taught "vowels are synth", and the owner heard One Chance's vocals and synth
  split each other (train/STEMS.md, "v7 by ear").

The ground truth is always the stems as they sit in the mix, after their own
processing: what a listener would call "the vocals" of that song.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy import ndimage, signal

from . import RATE, STEMS, melody
from .audio import Library
from .ledger import Clip
from .loudness import lufs


@dataclass
class MixConfig:
    seconds: float = 6.0
    split: str = "train"
    # Chance that a stem is left out of an example.
    absent: dict[str, float] = field(default_factory=lambda: {
        "vocals": 0.3, "synth": 0.4, "other": 0.3, "bass": 0.25, "drums": 0.2})
    # Chance of layering a second clip of the same stem (two guitars, a choir over a lead…).
    layered: dict[str, float] = field(default_factory=lambda: {
        "vocals": 0.15, "synth": 0.3, "other": 0.4, "bass": 0.0, "drums": 0.2})
    # Share of examples whose synth, bass and drums come from the generators.
    # 0.25 for v0; 0.35 since the owner's songs are hardstyle and v0 never learned its percussion.
    generated_song: float = 0.35
    # Relative weight of each source when a stem is drawn from the catalog; 1 if unlisted.
    source_weights: dict[str, float] = field(default_factory=dict)
    # Each stem's loudness against -20 LUFS. Wide, so the model hears every balance, but as in
    # real songs the accompaniment ("other") usually sits under the vocals and drums.
    stem_gain_db: dict[str, tuple[float, float]] = field(default_factory=lambda: {
        "vocals": (-9.0, 0.0), "synth": (-10.0, 0.0), "other": (-15.0, -3.0), "bass": (-10.0, -1.0),
        "drums": (-9.0, 0.0)})
    loudness_db: tuple[float, float] = (-18.0, -6.0)  # RMS of the finished mix, dBFS
    master: float = 0.85  # share of examples that go through the master bus
    # A clip quieter than this over the chosen window is redrawn (silence is not "vocals").
    min_rms_db: float = -50.0
    # Generated hardstyle songs: each stem's loudness against -20 LUFS (the kick leads, the
    # lead sits just under it, an "other" part sits well back), the chance a catalog stem
    # joins the song, and how loud the master is (RMS, dBFS).
    song_gain_db: dict[str, tuple[float, float]] = field(default_factory=lambda: {
        "drums": (-1.0, 1.0), "synth": (-5.0, 0.0), "bass": (-8.0, -2.0), "vocals": (-7.0, 0.0),
        "other": (-16.0, -8.0)})
    song_catalog: dict[str, float] = field(default_factory=lambda: {"vocals": 0.5, "other": 0.15})
    song_loudness_db: tuple[float, float] = (-10.0, -6.0)
    # The top end (v2): share of examples low-passed as a whole, where the cut-off falls, the
    # chance each stem is low-passed on its own, and, for catalog stems only, the chance a
    # synth or "other" part is driven bright and that drums, synth or "other" get a reverb.
    band_limit: float = 0.5
    band_limit_hz: tuple[float, float] = (11000.0, 20000.0)
    stem_band_limit: dict[str, float] = field(default_factory=lambda: {
        "vocals": 0.0, "synth": 0.15, "other": 0.15, "bass": 0.0, "drums": 0.35})
    bright: dict[str, float] = field(default_factory=lambda: {"synth": 0.35, "other": 0.25})
    # (v6: 0.3 each before; vocals get one 70 % of the time, dry vocals aside.)
    stem_reverb: dict[str, float] = field(default_factory=lambda: {"synth": 0.55, "other": 0.55, "drums": 0.45})
    # v4: everything a drum stem holds below this goes to the bass label, from the hit on (0 = off).
    # (v3 brightened catalog vocals too, and the vocals lane took the owner's driven leads.)
    sub_to_bass_hz: float = 120.0
    # v4: share of generated songs with a sub-bass line under the kicks (hardstyle.sub_bass).
    sub_bass: float = 0.4
    # v3: generated songs also get clean 808-style kicks and kicks with a held tail.
    kick_styles: bool = True
    # v6, stereo space (see the module notes). The chance each stem's upper range goes through a
    # decorrelating diffuser (catalog and generated stems alike), the chance a generated synth or
    # drum stem gets the mixer's reverb on top of its own, the chance a vocal stays dry and centred
    # (no double, delay or reverb), the share of examples whose whole width is set to a random
    # target (side against mid above 300 Hz, dB) within a side-gain range, and the share whose
    # whole mix goes through one diffuser (a mastering widener). Zeros give v5's mixer.
    diffuse: dict[str, float] = field(default_factory=lambda: {
        "vocals": 0.3, "synth": 0.45, "other": 0.45, "bass": 0.0, "drums": 0.35})
    song_reverb: dict[str, float] = field(default_factory=lambda: {"synth": 0.4, "drums": 0.3})
    dry_vocals: float = 0.2
    mix_width: float = 0.7
    mix_width_db: tuple[float, float] = (-14.0, 1.0)
    mix_width_gain_db: tuple[float, float] = (-9.0, 12.0)
    mix_diffuse: float = 0.15
    # v7 (train/STEMS.md, "v7"): the chance a non-hardstyle example's synth is a generated part (every
    # procsynth kind, any tempo) rather than a catalog clip, so generated synths are not heard only
    # over hardstyle beats; and how many synth parts a generated hardstyle song stacks (1, 2, 3).
    gen_synth: float = 0.3
    # (v7-v8: (0.4, 0.4, 0.2); v9 goes back to v6's odds, one of the suspects for the owner's hats in synth)
    song_synth_count_p: tuple[float, float, float] = (0.55, 0.35, 0.1)
    # v8: the chance a catalog vocal is cut into chops (vocal_chops), in made-up songs and catalog mixes alike.
    vocal_chops: float = 0.2
    # v9 (train/STEMS.md, "v9"): the share of catalog examples that are a drop: a generated growl or wobble
    # bass (procsynth.render_growl) whose sub below `growl_split_hz` is the bass label and whose body is synth,
    # with no catalog bass, over made-up drums at its tempo half the time. v8 sent One Chance's drop to drums.
    gen_growl: float = 0.08
    growl_split_hz: float = 120.0
    # v9: made-up hardstyle kits get sampled noise hats and shakers too (hardstyle.render_drums).
    sampled_hats: bool = True
    # v10 (train/STEMS.md, "v10"), all OFF since the owner rolled back to v9 final (2026-12-03: "v10 is much
    # worse", In The Cold's synth stays quiet after the drop). The v10 run used: real_song 0.18, real_song_vocals
    # 0.5, horn_weight 2.0, horn_with_vocals 0.3, horn_mute 0.3, edm_vocals 0.25, edm_contrast 0.3.
    # The share of examples that are a real song (one ccMixter upload's own parts mixed in time, _real_song),
    # and the chance one without vocals gets a catalog vocal on top.
    real_song: float = 0.0
    real_song_vocals: float = 0.5
    # Horns and reeds in "other": their draw weight times this, the chance a catalog example with vocals takes
    # its "other" from them, and the chance a brass part goes through a harmon mute (harmon_mute).
    horn_weight: float = 1.0
    horn_with_vocals: float = 0.0
    horn_mute: float = 0.0
    # The chance a catalog vocal line gets EDM processing (edm_vocal), and then the chance its example's synth
    # is a voice-like formant lead, so the two are heard side by side.
    edm_vocals: float = 0.0
    edm_contrast: float = 0.0
    # v12 (train/STEMS.md, "v12"): the chance a catalog example whose vocal sings a clear melody takes for its
    # synth a generated lead on that melody (Mixer._vocal_lead, ownstems/melody.py), and then the chance the
    # lead answers the phrases in the gaps instead of doubling them. Hardstyle leads play the vocal's hook;
    # until now every synth in training played its own tune at its own tempo. Never on read speech (is_speech).
    vocal_lead: float = 0.0
    vocal_lead_answer: float = 0.35


def _db(x: float) -> float:
    return 10 ** (x / 20)


def rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0
    return 20 * math.log10(r) if r > 0 else -200.0


def to_stereo(x: np.ndarray, rng) -> np.ndarray:
    """(c, n) -> (2, n): a mono clip is panned, a stereo one gets a random width."""
    if x.shape[0] == 1:
        pan = rng.uniform(-0.6, 0.6) if rng.random() < 0.5 else 0.0
        lg, rg = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
        return np.stack([x[0] * lg * math.sqrt(2), x[0] * rg * math.sqrt(2)])
    x = x[:2]
    mid, side = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2
    side *= rng.uniform(0.3, 1.4)
    return np.stack([mid + side, mid - side])


def _peaking(fc: float, gain_db: float, q: float) -> np.ndarray:
    a = _db(gain_db / 2)
    w = 2 * math.pi * fc / RATE
    alpha = math.sin(w) / (2 * q)
    c = math.cos(w)
    b = [1 + alpha * a, -2 * c, 1 - alpha * a]
    den = [1 + alpha / a, -2 * c, 1 - alpha / a]
    return np.array([b[0] / den[0], b[1] / den[0], b[2] / den[0], 1.0, den[1] / den[0], den[2] / den[0]])


def _shelf(fc: float, gain_db: float, high: bool) -> np.ndarray:
    a = _db(gain_db / 2)
    w = 2 * math.pi * fc / RATE
    c, s = math.cos(w), math.sin(w)
    alpha = s / 2 * math.sqrt(2)
    sa = 2 * math.sqrt(a) * alpha
    if high:
        b = [a * ((a + 1) + (a - 1) * c + sa), -2 * a * ((a - 1) + (a + 1) * c), a * ((a + 1) + (a - 1) * c - sa)]
        den = [(a + 1) - (a - 1) * c + sa, 2 * ((a - 1) - (a + 1) * c), (a + 1) - (a - 1) * c - sa]
    else:
        b = [a * ((a + 1) - (a - 1) * c + sa), 2 * a * ((a - 1) - (a + 1) * c), a * ((a + 1) - (a - 1) * c - sa)]
        den = [(a + 1) + (a - 1) * c + sa, -2 * ((a - 1) + (a + 1) * c), (a + 1) + (a - 1) * c - sa]
    return np.array([b[0] / den[0], b[1] / den[0], b[2] / den[0], 1.0, den[1] / den[0], den[2] / den[0]])


def random_eq(x: np.ndarray, rng) -> np.ndarray:
    sos = [_shelf(rng.uniform(60, 300), rng.uniform(-6, 6), high=False),
           _shelf(rng.uniform(3000, 12000), rng.uniform(-6, 6), high=True)]
    for _ in range(int(rng.integers(0, 3))):
        sos.append(_peaking(rng.uniform(150, 8000), rng.uniform(-6, 6), rng.uniform(0.5, 3.0)))
    return signal.sosfilt(np.stack(sos), x, axis=-1)


def lowpass_sos(rng, hz: float) -> np.ndarray:
    """A steep low-pass at `hz`, as an MP3 encoder or a stream leaves the top end: an elliptic
    filter of order 6-10 with 50-90 dB of stop band."""
    hz = min(hz, 0.95 * RATE / 2)
    return signal.ellip(int(rng.integers(6, 11)), 0.1, rng.uniform(50, 90), hz, "lowpass", fs=RATE, output="sos")


def brighten(x: np.ndarray, rng) -> np.ndarray:
    """A dark part driven and opened up, the way hardstyle leads are: a tanh drive of 3-20 at twice
    the rate (so its new overtones do not fold back), then a 6-15 dB high shelf. A Slakh synth
    low-passed at 3 kHz goes from ~0.003 % of its energy above 6 kHz to ~0.3-3 %, where a
    supersaw lead sits. Level is set later."""
    peak = float(np.max(np.abs(x))) + 1e-9
    up = signal.resample_poly(x / peak, 2, 1, axis=-1)
    drive = 10 ** rng.uniform(math.log10(3.0), math.log10(20.0))
    y = signal.resample_poly(np.tanh(drive * up), 1, 2, axis=-1)[..., :x.shape[-1]]
    shelf = _shelf(rng.uniform(2000, 6000), rng.uniform(6.0, 15.0), high=True)[None]
    return signal.sosfilt(shelf, y, axis=-1) * peak


def drum_sub(x: np.ndarray, hz: float) -> np.ndarray:
    """What a drum stem (2, n) holds below `hz`, zero-phase, so the rest is x minus it exactly."""
    return signal.sosfiltfilt(signal.butter(4, hz, "lowpass", fs=RATE, output="sos"), x, axis=-1)


def _reverb(x: np.ndarray, rng, wet: tuple[float, float] = (0.1, 0.45), send_hp: float = 0.0) -> np.ndarray:
    """A stereo reverb: each channel convolved with its own decaying noise, so the tail is fully
    diffuse. `send_hp` > 0 high-passes what goes into it (kicks and bass stay out of the room)."""
    send = x if send_hp <= 0 else signal.sosfilt(signal.butter(2, send_hp, "highpass", fs=RATE, output="sos"),
                                                 x, axis=-1)
    t60 = rng.uniform(0.3, 3.0)
    n = int(min(t60, 2.5) * RATE)
    t = np.arange(n) / RATE
    ir = rng.standard_normal((2, n)) * np.exp(-6.9 * t / t60)
    k = 1.0 - math.exp(-2 * math.pi * rng.uniform(2500, 10000) / RATE)
    ir = signal.lfilter([k], [1, k - 1], ir, axis=-1)
    pre = int(rng.uniform(0.0, 0.05) * RATE)
    ir = np.concatenate([np.zeros((2, pre)), ir], axis=1)
    ir /= np.sqrt(np.sum(ir ** 2, axis=1, keepdims=True)) + 1e-9
    out = np.stack([signal.oaconvolve(send[c], ir[c])[: x.shape[-1]] for c in range(2)])
    return x + rng.uniform(*wet) * out


def split_low(x: np.ndarray, hz: float) -> tuple[np.ndarray, np.ndarray]:
    """(low, rest) of x at `hz`: a zero-phase low-pass and x minus it, so low + rest is x exactly."""
    lo = signal.sosfiltfilt(signal.butter(2, hz, "lowpass", fs=RATE, output="sos"), x, axis=-1)
    return lo, x - lo


def diffuser_irs(rng) -> np.ndarray:
    """Two short impulses (2, m), one per channel: a direct tap and a burst of decaying noise
    (2-10 ms), each of unit energy. Left and right keep the same spectrum on average but are no
    longer copies of each other, as a widener, a stereo sample or two spaced mics leave them."""
    tau = rng.uniform(0.002, 0.010) * RATE
    m = int(6 * tau)
    direct = rng.uniform(0.0, 0.8)
    irs = rng.standard_normal((2, m)) * np.exp(-np.arange(m) / tau)
    irs /= np.sqrt(np.sum(irs ** 2, axis=1, keepdims=True)) + 1e-12
    irs *= math.sqrt(1 - direct ** 2)
    irs[:, 0] += direct
    return irs


def diffuse(x: np.ndarray, irs: np.ndarray, hz: float) -> np.ndarray:
    """x (2, n) with everything above `hz` through the two impulses; below stays as it was."""
    lo, hi = split_low(x, hz)
    return lo + np.stack([signal.oaconvolve(hi[c], irs[c])[: x.shape[-1]] for c in range(2)])


def side_db(x: np.ndarray, above_hz: float = 300.0) -> float:
    """How wide x (2, n) is: its side's energy against its mid's above `above_hz`, in dB."""
    _, hi = split_low(x, above_hz)
    mid, side = hi[0] + hi[1], hi[0] - hi[1]
    return 10 * math.log10((float(np.mean(side ** 2)) + 1e-15) / (float(np.mean(mid ** 2)) + 1e-15))


def scale_side(x: np.ndarray, k: float, hz: float) -> np.ndarray:
    """x (..., 2, n) with its side above `hz` times k. Linear and the same for every stem, so
    stems scaled alike still sum to the mix scaled so."""
    lo, hi = split_low(x, hz)
    mid, side = (hi[..., 0, :] + hi[..., 1, :]) / 2, (hi[..., 0, :] - hi[..., 1, :]) / 2 * k
    return lo + np.stack([mid + side, mid - side], axis=-2)


def _delay(x: np.ndarray, rng) -> np.ndarray:
    d = int(rng.uniform(0.12, 0.5) * RATE)
    fb = rng.uniform(0.15, 0.5)
    wet = np.zeros_like(x)
    g = 1.0
    for k in range(1, 8):
        g *= fb
        if g < 0.03 or k * d >= x.shape[-1]:
            break
        tap = np.zeros_like(x)
        tap[:, k * d:] = x[:, :-k * d]
        wet += g * (tap[::-1] if k % 2 and rng.random() < 0.5 else tap)
    return x + rng.uniform(0.1, 0.4) * wet


def vocal_chain(x: np.ndarray, rng) -> np.ndarray:
    """Make a dry vocal sound produced: doubling, saturation, delay, reverb, in some mix of them."""
    if rng.random() < 0.35:  # a double: the same take, a little late and panned apart
        lag = int(rng.uniform(0.012, 0.035) * RATE)
        dbl = np.zeros_like(x)
        dbl[:, lag:] = x[:, :-lag]
        w = rng.uniform(0.3, 0.7)
        x = np.stack([x[0] + w * dbl[1], x[1] + w * dbl[0]]) / (1 + w)
    if rng.random() < 0.3:
        peak = float(np.max(np.abs(x))) + 1e-9
        x = np.tanh(rng.uniform(1.5, 6.0) * x / peak) * peak
    if rng.random() < 0.35:
        x = _delay(x, rng)
    if rng.random() < 0.7:
        x = _reverb(x, rng)
    return x


def vocal_chops(x: np.ndarray, rng, bpm: float | None = None) -> np.ndarray:
    """A vocal cut into chops (v8): 2-5 short slices of the take, each pitched by speed (0 to +-12
    semitones), gated with short fades and placed on a 16th, 8th or quarter grid in a one- or two-bar
    pattern that repeats, now and then stuttered. Same length and RMS as `x`; `x` itself when it holds
    too little voice to cut."""
    n = x.shape[-1]
    beat = 60.0 / (bpm or float(rng.uniform(100, 160)))
    step = int(beat * float(rng.choice([0.25, 0.5, 0.5, 1.0])) * RATE)
    # (a running mean of squares can dip a hair under zero in floating point: clip before the root)
    env = np.sqrt(np.maximum(ndimage.uniform_filter1d(x.mean(0).astype(np.float64) ** 2, int(0.02 * RATE)), 0.0))
    voiced = np.flatnonzero(env > env.max() * 0.1)
    if len(voiced) < RATE // 10 or step < 256:
        return x
    slices = []
    for _ in range(int(rng.integers(2, 6))):
        ln = int(step * float(rng.choice([0.5, 1.0, 1.0, 2.0])) * rng.uniform(0.6, 1.0))
        ratio = 2.0 ** (float(rng.choice([0, 0, 3, 5, 7, 12, 12, -5, -12])) / 12)
        src = int(ln * ratio)
        a = min(int(rng.choice(voiced)), max(0, n - src))
        seg = x[:, a:a + src].astype(np.float64)
        if seg.shape[1] < 64:
            continue
        fr = Fraction(1 / ratio).limit_denominator(24)
        seg = signal.resample_poly(seg, fr.numerator, fr.denominator, axis=-1)[:, :ln]
        ln = seg.shape[1]
        g = np.ones(ln)
        fi, fo = min(ln // 4, int(rng.uniform(0.002, 0.01) * RATE)), min(ln // 2, int(rng.uniform(0.01, 0.05) * RATE))
        g[:fi] = np.linspace(0, 1, fi)
        g[ln - fo:] = np.linspace(1, 0, fo)
        slices.append(seg * g)
    if not slices:
        return x
    per_bar = max(1, int(round(4 * beat * RATE / step)))
    pattern = [int(rng.integers(len(slices))) if rng.random() < rng.uniform(0.35, 0.8) else -1
               for _ in range(per_bar * int(rng.choice([1, 2])))]
    out = np.zeros((2, n))
    for i, pos in enumerate(range(int(rng.integers(0, step)), n, step)):
        j = pattern[i % len(pattern)]
        if j < 0:
            continue
        seg = slices[j]
        if rng.random() < 0.1:  # a stutter: the slice's start twice in the slot
            half = seg[:, :max(1, step // 2)]
            seg = np.concatenate([half, half], axis=1)
        b = min(n, pos + seg.shape[1])
        out[:, pos:b] += seg[:, :b - pos]
    r = np.sqrt(np.mean(out ** 2))
    if r < 1e-6:
        return x
    return (out / r * np.sqrt(np.mean(x.astype(np.float64) ** 2))).astype(x.dtype)


HORN = re.compile(r"sax|trumpet|trombone|horn|brass|flute|clarinet|reed|oboe|bassoon|tuba|cornet|flugel|pipe", re.I)
BRASS = re.compile(r"trumpet|trombone|brass|cornet|flugel|horn", re.I)


def is_horn(c: Clip) -> bool:
    return bool(HORN.search(" ".join(map(str, c.tags)) + " " + c.artifact))


def is_speech(c: Clip) -> bool:
    """Read speech (LibriTTS-R, tagged "speech") or a VocalSet spoken excerpt: words, not a sung line."""
    return any(str(t) == "speech" or str(t).endswith("/spoken") for t in c.tags)


def harmon_mute(x: np.ndarray, rng) -> np.ndarray:
    """A harmon-muted horn (v10): the body thinned, a strong nasal peak at 1.2-2.4 kHz, the top rolled off, as
    Miles Davis' muted trumpet sounds; the same RMS."""
    sos = np.stack([signal.butter(2, rng.uniform(350, 700), "hp", fs=RATE, output="sos")[0],
                    _peaking(rng.uniform(1200, 2400), rng.uniform(9, 16), rng.uniform(1.5, 3.5)),
                    signal.butter(2, rng.uniform(4500, 8000), "lp", fs=RATE, output="sos")[0]])
    y = signal.sosfilt(sos, x.astype(np.float64), axis=-1)
    return (y / (np.sqrt(np.mean(y ** 2)) + 1e-12) * np.sqrt(np.mean(x.astype(np.float64) ** 2))).astype(x.dtype)


def edm_vocal(x: np.ndarray, rng, bpm: float | None = None) -> np.ndarray:
    """A vocal line processed as EDM and future bass produce them (v10), 1-3 of: pitched by speed (-12..+12
    semitones, the formants moving with it), driven or bit-crushed, squashed in three bands (OTT-style), pumped
    with the beat, filtered (a sweep or a telephone band). Same length and RMS."""
    n = x.shape[-1]
    y = x.astype(np.float64)
    beat = 60.0 / (bpm or float(rng.uniform(120, 160)))
    t = np.arange(n) / RATE
    done = []
    for name in rng.permutation(["pitch", "drive", "ott", "pump", "filter"]):
        if len(done) >= 3 or (done and rng.random() < 0.45):
            break
        if name == "pitch":
            semis = float(rng.choice([-12, -7, -5, -3, 3, 5, 7, 12]))
            fr = Fraction(1 / 2.0 ** (semis / 12)).limit_denominator(24)
            z = signal.resample_poly(y, fr.numerator, fr.denominator, axis=-1)
            y = np.pad(z, ((0, 0), (0, max(0, n - z.shape[1]))))[:, :n]
        elif name == "drive":
            peak = np.max(np.abs(y)) + 1e-9
            if rng.random() < 0.6:
                y = np.tanh(rng.uniform(3, 15) * y / peak) * peak
            else:
                bits = rng.uniform(4, 8)
                y = np.round(y / peak * 2 ** bits) / 2 ** bits * peak
        elif name == "ott":
            lo = signal.sosfiltfilt(signal.butter(2, 250, "lp", fs=RATE, output="sos"), y, axis=-1)
            hi = signal.sosfiltfilt(signal.butter(2, 3000, "hp", fs=RATE, output="sos"), y, axis=-1)
            bands = [lo, y - lo - hi, hi]
            out = np.zeros_like(y)
            for b, gain in zip(bands, (rng.uniform(0.5, 1.0), 1.0, rng.uniform(1.0, 2.5))):
                env = np.sqrt(np.maximum(ndimage.uniform_filter1d(np.mean(b ** 2, axis=0), int(0.01 * RATE)), 0.0)) + 1e-6
                target = np.percentile(env, 80)
                out += b * gain * np.clip((target / env) ** rng.uniform(0.4, 0.8), 0.1, 8.0)
            y = out
        elif name == "pump":
            ph = (t % beat) / beat
            g = 1 - rng.uniform(0.5, 0.95) * np.clip(1 - ph / rng.uniform(0.3, 0.7), 0, 1) ** 2
            y = y * g
        else:
            if rng.random() < 0.5:  # a telephone / radio band
                sos = signal.butter(2, [rng.uniform(300, 600), rng.uniform(2500, 4500)], "bp", fs=RATE, output="sos")
                y = signal.sosfilt(sos, y, axis=-1)
            else:  # a slow band-pass sweep
                from synthsplit.procsynth import moving_filter
                cut = 400 * (6000 / 400) ** (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.05, 0.4) * t + rng.uniform(0, 6.3)))
                y = 0.3 * y + moving_filter(y, "bp", cut, rng.uniform(0.8, 2.5), 1, block=128)
        done.append(str(name))
    y = np.nan_to_num(y)
    r = np.sqrt(np.mean(y ** 2))
    if r < 1e-7:
        return x
    return (y / r * np.sqrt(np.mean(x.astype(np.float64) ** 2))).astype(x.dtype)


def master_gain(mix: np.ndarray, rng, target_db: float | None = None, ceiling_db: float = -0.3) -> np.ndarray:
    """A mastering chain's gain curve (n,), worked out on the mix: compressor, makeup gain
    up to `target_db` (RMS, dBFS), then a look-ahead limiter at `ceiling_db`.

    Applied to every stem alike, so the sum stays exactly the mix. As in a real master,
    the makeup gain drives the mix into the limiter, so a loud target comes out brick-walled
    and still under the ceiling. With no target there is no makeup gain."""
    level = np.max(np.abs(mix), axis=0)
    env = signal.lfilter([1 - math.exp(-1 / (0.01 * RATE))], [1, -math.exp(-1 / (0.01 * RATE))], level)
    thresh = _db(rng.uniform(-24, -10)) * (np.max(env) + 1e-9)
    ratio = rng.uniform(1.5, 4.0)
    over = np.maximum(env / thresh, 1.0)
    comp = over ** (1 / ratio - 1)
    rel = math.exp(-1 / (rng.uniform(0.05, 0.3) * RATE))
    comp = signal.lfilter([1 - rel], [1, -rel], comp, zi=[comp[0] * rel])[0]
    look = int(0.005 * RATE)
    ceiling = _db(ceiling_db)

    def limited(pre: np.ndarray) -> np.ndarray:
        # The gain each sample needs to stay under the ceiling, taken as a minimum over ±5 ms
        # (look-ahead and hold), then averaged over 5 ms. An average over at most the
        # minimum's own window never rises above any sample's need, so no sample exceeds
        # the ceiling, and the gain still moves smoothly.
        need = np.minimum(1.0, ceiling / (np.max(np.abs(mix * pre), axis=0) + 1e-12))
        held = ndimage.minimum_filter1d(need, size=2 * look + 1, mode="nearest")
        lim = ndimage.uniform_filter1d(held, size=look + 1, mode="nearest")
        return pre * np.minimum(lim, need)

    if target_db is None:
        return limited(comp).astype(np.float32)
    # The limiter takes some loudness back, so the makeup is raised until the target is met
    # (up to eight rounds; the loudest targets land up to a dB short, and a near-silent mix
    # never gets more than +30 dB).
    makeup = target_db - rms_db(mix * comp)
    for _ in range(8):
        g = limited(comp * _db(min(makeup, 30.0)))
        short = target_db - rms_db(mix * g)
        if short < 0.25 or makeup >= 30.0:
            break
        makeup += short
    return g.astype(np.float32)


@dataclass
class Example:
    stems: np.ndarray  # (5, 2, n) float32, in STEMS order
    mix: np.ndarray  # (2, n) float32, exactly stems.sum(0)
    info: dict


class Mixer:
    def __init__(self, library: Library, config: MixConfig | None = None, generators: bool = True):
        self.lib = library
        self.cfg = config or MixConfig()
        self.generators = generators
        self.pools: dict[str, list[Clip]] = {
            s: [c for c in library.catalog.select(stem=s, split=self.cfg.split) if c.seconds >= 1.0] for s in STEMS}
        # Cumulative draw weights: a source's weight times the clip's length (capped at a minute,
        # so one long file does not drown a thousand short ones).
        self.cum: dict[str, np.ndarray] = {}
        for s, pool in self.pools.items():
            w = np.array([self.cfg.source_weights.get(c.source, 1.0) * min(c.seconds, 60.0)
                          * (self.cfg.horn_weight if s == "other" and is_horn(c) else 1.0) for c in pool])
            self.cum[s] = np.cumsum(w) / w.sum() if len(w) and w.sum() > 0 else np.zeros(0)
        self.horns = [c for c in self.pools["other"] if is_horn(c)]
        self.songs = self._song_index() if self.cfg.real_song > 0 else []

    def _song_index(self) -> list[list[Clip]]:
        """ccMixter uploads with 3+ catalog parts of one song in 2+ lanes (v10): their parts start together."""
        by: dict[str, list[Clip]] = {}
        for s in STEMS:
            for c in self.lib.catalog.select(stem=s, split=self.cfg.split):
                if c.source in ("ccmixter-parts", "ccmixter-synth") and c.seconds >= 4.0:
                    m = re.match(r"[^/]+/(\d+)/", c.artifact)
                    if m:
                        by.setdefault(m.group(1), []).append(c)
        return [v for _, v in sorted(by.items()) if len(v) >= 3 and len({c.stem for c in v}) >= 2]

    def _real_song(self, rng) -> Example | None:
        """One ccMixter upload's own parts mixed in time at its producer's balance (nudged +-3 dB), each in its
        lane; half of those without vocals get a catalog vocal on top. None if no window has 2 lanes playing."""
        cfg = self.cfg
        n = int(cfg.seconds * RATE)
        parts = self.songs[int(rng.integers(len(self.songs)))]
        lens = sorted(c.seconds for c in parts)
        span = lens[-2]
        for _ in range(6):
            start = float(rng.uniform(0, max(0.0, span - cfg.seconds)))
            stems = np.zeros((len(STEMS), 2, n), dtype=np.float64)
            playing: set[str] = set()
            info: dict = {"clips": {}, "generated": False, "made": [], "real_song": parts[0].artifact.split("/")[1]}
            for c in parts:
                if c.seconds < start + 1.0:
                    continue
                x = self.lib.open(c, start, min(cfg.seconds, c.seconds - start))
                x = (np.repeat(x[:1], 2, 0) if x.shape[0] == 1 else x[:2]).astype(np.float64)[:, :n]
                if x.shape[1] < n:
                    x = np.pad(x, ((0, 0), (0, n - x.shape[1])))
                if rms_db(x) <= cfg.min_rms_db:
                    continue
                stems[STEMS.index(c.stem)] += x * _db(rng.uniform(-3, 3))
                playing.add(c.stem)
                info["clips"].setdefault(c.stem, []).append(c.artifact)
            if len(playing) >= 2:
                break
        else:
            return None
        if "vocals" not in playing and rng.random() < cfg.real_song_vocals:
            x = self._catalog_audio("vocals", rng, n, set(), info)
            if x is not None:
                stems[STEMS.index("vocals")] = self._colour(x, "vocals", rng, cfg.stem_gain_db["vocals"])
        return self._finish(stems, info, rng, cfg.master, cfg.loudness_db)

    def _pick(self, stem: str, rng, avoid: set[str]) -> Clip | None:
        pool, cum = self.pools[stem], self.cum[stem]
        if not len(pool):
            return None
        for _ in range(8):  # another song than the stems already in this example
            c = pool[min(int(np.searchsorted(cum, rng.random())), len(pool) - 1)]
            if f"{c.source}:{c.group}" not in avoid:
                return c
        return None

    def _clip_audio(self, clip: Clip, rng, n: int) -> np.ndarray | None:
        seconds = n / RATE
        for _ in range(8):
            start = rng.uniform(0, max(0.0, clip.seconds - seconds))
            x = self.lib.open(clip, start, min(seconds, clip.seconds))
            if rms_db(x) > self.cfg.min_rms_db:
                break
        else:
            return None
        x = to_stereo(x, rng)
        if x.shape[1] < n:  # a short clip lands somewhere inside the window
            pad = np.zeros((2, n), dtype=np.float32)
            at = int(rng.integers(0, n - x.shape[1] + 1))
            pad[:, at:at + x.shape[1]] = x
            x = pad
        return x[:, :n]

    def _generated(self, rng, n: int) -> tuple[dict[str, np.ndarray], dict]:
        from synthsplit import hardstyle, procsynth

        mu = hardstyle.music(rng, n / RATE + 0.5)
        bass = np.zeros((2, n))
        drums, kenv, drum_info = hardstyle.render_drums(rng, mu, n, bass_out=bass, kick_styles=self.cfg.kick_styles,
                                                        sampled_hats=self.cfg.sampled_hats)
        song = {"bpm": round(mu.bpm, 1), "key": f"{mu.root} {mu.scale_name}", **drum_info}
        if rng.random() < self.cfg.sub_bass:  # a steady sub line under (or between) the kicks
            sub, song["sub_bass"] = hardstyle.sub_bass(rng, mu, n, kenv)
            bass += sub
        parts = {"drums": drums, "bass": bass.astype(np.float32)}
        if rng.random() >= 0.1:  # a tenth of the songs have no synth at all
            synth, syn_info = procsynth.render_synths(rng, n / RATE, mu, kind_p=hardstyle.KIND_P,
                                                      count_p=self.cfg.song_synth_count_p)
            if rng.random() < 0.85:
                synth = hardstyle.sidechain(synth[:, :n], kenv, rng.uniform(0.3, 0.9))
            parts["synth"] = synth[:, :n]
            song["synths"] = syn_info.get("parts", [])
        return parts, song

    def _growl(self, rng, n: int) -> dict:
        """A drop (v9): a growl or wobble bass, ducked by the kick; half the time over made-up drums at its
        tempo (the kit's bass part is dropped: the growl's sub is the bass)."""
        from synthsplit import hardstyle, procsynth

        mu = procsynth.Music(rng, n / RATE + 0.5, bpm=float(rng.choice([rng.uniform(124, 130), rng.uniform(138, 152),
                                                                        rng.uniform(170, 176)], p=[0.35, 0.45, 0.2])))
        x, desc = procsynth.render_growl(rng, mu, n)
        out = {"synth": x[:, :n].astype(np.float64), "drums": None, "desc": desc}
        if rng.random() < 0.5:
            drums, kenv, _ = hardstyle.render_drums(rng, mu, n, bass_out=np.zeros((2, n)), kick_styles=True,
                                                    sampled_hats=self.cfg.sampled_hats)
            out["drums"] = drums.astype(np.float64)
            if rng.random() < 0.8:
                out["synth"] = hardstyle.sidechain(out["synth"], kenv, rng.uniform(0.3, 0.9)).astype(np.float64)
        return out

    def example(self, rng: np.random.Generator) -> Example:
        """A made-up song with at least one stem playing (a silent one teaches nothing)."""
        for _ in range(20):
            ex = self._example(rng)
            if ex.info["present"]:
                return ex
        return ex

    def _example(self, rng: np.random.Generator) -> Example:
        if self.songs and rng.random() < self.cfg.real_song:
            ex = self._real_song(rng)
            if ex is not None:
                return ex
        if self.generators and rng.random() < self.cfg.generated_song:
            return self._song(rng)
        cfg = self.cfg
        n = int(cfg.seconds * RATE)
        stems = np.zeros((len(STEMS), 2, n), dtype=np.float64)
        info: dict = {"clips": {}, "generated": False, "made": []}
        used: set[str] = set()
        vocal = None  # v12: the vocal line as drawn, before its colour, for a lead to play its melody
        growl = self._growl(rng, n) if self.generators and rng.random() < cfg.gen_growl else None
        if growl is not None:
            info["growl"] = growl["desc"]
        for i, stem in enumerate(STEMS):
            if growl is not None and stem in ("synth", "bass", "drums"):
                if stem == "synth":
                    if rms_db(growl["synth"]) <= cfg.min_rms_db:  # a silent drop: an ordinary example after all
                        growl = None
                        info.pop("growl")
                    else:
                        stems[i] = self._colour(growl["synth"], stem, rng, cfg.song_gain_db[stem], catalog=False)
                        info["made"].append(stem)
                        continue
                if stem == "bass":
                    continue  # the growl's sub is the bass
                if stem == "drums" and growl["drums"] is not None:
                    stems[i] = self._colour(growl["drums"], stem, rng, cfg.song_gain_db[stem], catalog=False)
                    info["made"].append(stem)
                    continue
            if stem == "other" and self.horns and np.any(stems[STEMS.index("vocals")]) \
                    and rng.random() < cfg.horn_with_vocals:  # v10: a horn line answering the vocal
                c = self.horns[int(rng.integers(len(self.horns)))]
                x = self._clip_audio(c, rng, n)
                if x is not None:
                    if BRASS.search(" ".join(map(str, c.tags)) + " " + c.artifact) and rng.random() < cfg.horn_mute:
                        x = harmon_mute(x, rng)
                    info["clips"].setdefault(stem, []).append(c.artifact)
                    info["horn"] = True
                    stems[i] = self._colour(x, stem, rng, cfg.stem_gain_db[stem])
                    continue
            # Never on read speech: melody.sung_notes takes about one LibriTTS-R window in six for a line
            # (train/STEMS.md, "v12"). Tested after the draw, so every other example draws as it did.
            if stem == "synth" and vocal is not None and self.generators and rng.random() < cfg.vocal_lead \
                    and not info.get("speech"):
                x = self._vocal_lead(vocal, rng, n, info)
                if x is not None:  # else the line sings no clear melody: an ordinary synth draw
                    stems[i] = self._colour(x, stem, rng, cfg.stem_gain_db[stem])
                    info["made"].append(stem)
                    continue
            if rng.random() < cfg.absent[stem]:
                continue
            layers = []
            contrast = stem == "synth" and info.get("edm_vocal") and rng.random() < cfg.edm_contrast
            if stem == "synth" and self.generators and (contrast or rng.random() < cfg.gen_synth):
                from synthsplit import procsynth  # a generated part at its own tempo, as catalog stems are

                if contrast:  # v10: a voice-like formant lead beside the processed vocal
                    kp = tuple(1.0 if k == "formant" else 0.0 for k in procsynth.KINDS)
                    layers.append(procsynth.render_synths(rng, n / RATE, kind_p=kp, count_p=(1.0, 0.0, 0.0))[0]
                                  .astype(np.float64))
                    info["contrast"] = True
                else:
                    layers.append(procsynth.render_synths(rng, n / RATE)[0].astype(np.float64))
                info["made"].append(stem)
            for _ in range(0 if layers else (2 if rng.random() < cfg.layered[stem] else 1)):
                x = self._catalog_audio(stem, rng, n, used, info)
                if x is not None:
                    layers.append(x * _db(rng.uniform(-6, 0)))
            if layers:
                if stem == "vocals" and cfg.vocal_lead > 0:
                    vocal = layers[0]
                stems[i] = self._colour(np.sum(layers, axis=0), stem, rng, cfg.stem_gain_db[stem])
        return self._finish(stems, info, rng, cfg.master, cfg.loudness_db)

    LEAD_KINDS = ("lead", "supersaw", "anthem", "screech", "formant", "stab")
    LEAD_P = (0.3, 0.2, 0.15, 0.1, 0.15, 0.1)

    def _vocal_lead(self, vocal: np.ndarray, rng, n: int, info: dict) -> np.ndarray | None:
        """v12: a generated lead on the vocal's own melody (ownstems/melody.py), as hardstyle leads play the
        vocal's hook: doubling the line in its own time, or (vocal_lead_answer) answering each phrase in the gap
        after it. A random patch of a lead kind, the notes moved by octaves to its register, the whole line a
        few ms early or late as a lead on the grid is against a singer; a second lead on the same notes a quarter
        of the time, as leads are layered. None when the line sings no clear melody."""
        from synthsplit import procsynth

        sung = melody.sung_notes(vocal)
        if not sung:
            return None
        answer = rng.random() < self.cfg.vocal_lead_answer
        if answer:
            sung = melody.answer_notes(sung, n / RATE, rng)
            if len(sung) < 2:
                return None
        lag = float(rng.uniform(-0.02, 0.02))
        notes = [procsynth.Note(max(0.0, s.start + lag), s.dur if s.legato else s.dur * float(rng.uniform(0.85, 1.0)),
                                s.midi, float(rng.uniform(0.75, 1.0)), s.legato) for s in sung]
        mu = procsynth.Music(rng, n / RATE + 0.5)  # its tempo only sets the delay and gate times
        kinds = [str(rng.choice(self.LEAD_KINDS, p=self.LEAD_P))]
        if rng.random() < 0.25:
            kinds.append(str(rng.choice(self.LEAD_KINDS, p=self.LEAD_P)))
        out = np.zeros((2, n))
        for k, kind in enumerate(kinds):
            x, _ = procsynth.render_part(rng, mu, kind, n, notes=notes)
            out += x[:, :n] * (1.0 if k == 0 else _db(rng.uniform(-6, 0)))
        if rms_db(out) <= self.cfg.min_rms_db:
            return None
        info["vocal_lead"] = f"{'answer' if answer else 'double'} {'+'.join(kinds)}"
        return out

    def _song(self, rng: np.random.Generator) -> Example:
        """A made-up hardstyle song: its drums, bass and synth all from one generated song."""
        cfg = self.cfg
        n = int(cfg.seconds * RATE)
        stems = np.zeros((len(STEMS), 2, n), dtype=np.float64)
        parts, song = self._generated(rng, n)
        info: dict = {"clips": {}, "generated": True, "made": [], "song": song}
        used: set[str] = set()
        for i, stem in enumerate(STEMS):
            if stem in ("drums", "bass", "synth"):
                x = parts.get(stem)
                # No reverse bass in this song, a breakdown, a synth resting: then the stem is
                # simply absent. A catalog stand-in would be another song in another tempo.
                if x is None or rms_db(x) <= cfg.min_rms_db:
                    continue
                info["made"].append(stem)
                stems[i] = self._colour(x, stem, rng, cfg.song_gain_db[stem], catalog=False)
            elif rng.random() < cfg.song_catalog.get(stem, 0.0):
                x = self._catalog_audio(stem, rng, n, used, info, bpm=song.get("bpm"))
                if x is not None:
                    stems[i] = self._colour(x, stem, rng, cfg.song_gain_db[stem])
        return self._finish(stems, info, rng, 1.0, cfg.song_loudness_db)

    def _catalog_audio(self, stem: str, rng, n: int, used: set[str], info: dict,
                       bpm: float | None = None) -> np.ndarray | None:
        clip = self._pick(stem, rng, used)
        if clip is None:
            return None
        x = self._clip_audio(clip, rng, n)
        if x is None:
            return None
        if stem == "vocals" and rng.random() < self.cfg.vocal_chops:  # v8: chops are vocals too
            x = vocal_chops(x, rng, bpm)
            info["chops"] = True
        if stem == "vocals" and rng.random() < self.cfg.edm_vocals:  # v10: so are EDM-processed lines
            x = edm_vocal(x, rng, bpm)
            info["edm_vocal"] = True
        if stem == "other" and rng.random() < self.cfg.horn_mute \
                and BRASS.search(" ".join(map(str, clip.tags)) + " " + clip.artifact):
            x = harmon_mute(x, rng)
        if stem == "vocals" and is_speech(clip):  # no lead on its "melody" (v12, Mixer._example)
            info["speech"] = True
        used.add(f"{clip.source}:{clip.group}")
        info["clips"].setdefault(stem, []).append(f"{clip.artifact}{'#' + clip.member if clip.member else ''}")
        return x

    def _colour(self, x: np.ndarray, stem: str, rng, gain_db: tuple[float, float],
                catalog: bool = True) -> np.ndarray:
        """The stem's own processing, then its level: `gain_db` against -20 LUFS.

        A generated stem (catalog=False) already varies its own sound, reverb and brightness
        (EQ would thin a kick), so it only gets a room now and then (v6), the diffuser, the random
        top end and the polarity."""
        cfg = self.cfg
        if catalog:
            x = random_eq(x, rng)
            if rng.random() < cfg.bright.get(stem, 0.0):
                x = brighten(x, rng)
            if stem == "vocals":
                if rng.random() < cfg.dry_vocals:  # dry and centred: the lead as a mixer often leaves it
                    x = np.repeat(x.mean(0, keepdims=True), 2, axis=0)
                else:
                    x = vocal_chain(x, rng)
            elif rng.random() < cfg.stem_reverb.get(stem, 0.0):
                x = _reverb(x, rng, send_hp=rng.uniform(150, 600) if rng.random() < 0.5 else 0.0)
        elif rng.random() < cfg.song_reverb.get(stem, 0.0):  # a room on a generated synth or kit as well
            x = _reverb(x, rng, send_hp=rng.uniform(200, 800) if stem == "drums" else 0.0)
        if rng.random() < cfg.diffuse.get(stem, 0.0):
            x = diffuse(x, diffuser_irs(rng), rng.uniform(120, 400))
        if rng.random() < cfg.stem_band_limit.get(stem, 0.0):
            x = signal.sosfilt(lowpass_sos(rng, rng.uniform(*cfg.band_limit_hz)), x, axis=-1)
        if rng.random() < 0.5:
            x = -x
        loud = lufs(x)
        if loud <= -150:
            return np.zeros_like(x)
        return x * _db(-20 - loud + rng.uniform(*gain_db))

    def _finish(self, stems: np.ndarray, info: dict, rng, master: float,
                loudness_db: tuple[float, float]) -> Example:
        d, b = STEMS.index("drums"), STEMS.index("bass")
        if self.cfg.sub_to_bass_hz > 0 and np.any(stems[d]):  # a drum's sub is the bass lane's, from the hit
            sub = drum_sub(stems[d], self.cfg.sub_to_bass_hz)
            stems[d] -= sub
            stems[b] += sub
        cfg = self.cfg
        if info.get("growl") and np.any(stems[STEMS.index("synth")]):  # v9: a growl's sub is the bass lane's
            s_i = STEMS.index("synth")
            low, rest = split_low(stems[s_i], cfg.growl_split_hz)
            stems[s_i] = rest
            stems[b] += low
        if rng.random() < cfg.mix_diffuse and np.any(stems):  # one widener on the whole mix: every stem alike
            irs, hz = diffuser_irs(rng), rng.uniform(120, 400)
            stems = np.stack([diffuse(s, irs, hz) if np.any(s) else s for s in stems])
        if rng.random() < cfg.mix_width and np.any(stems):  # the whole mix to a random width
            mix = stems.sum(axis=0)
            want = rng.uniform(*cfg.mix_width_db)
            gain = float(np.clip(want - side_db(mix), *cfg.mix_width_gain_db))
            stems = scale_side(stems, _db(gain), rng.uniform(120, 300))
            info["width_gain_db"] = round(gain, 1)
        if rng.random() < self.cfg.band_limit:  # one filter on every stem, so they still sum to the mix
            stems = signal.sosfilt(lowpass_sos(rng, rng.uniform(*self.cfg.band_limit_hz)), stems, axis=-1)
        mix = stems.sum(axis=0)
        r = rms_db(mix)
        if r > -150:
            target = rng.uniform(*loudness_db)
            if rng.random() < master:
                stems *= master_gain(mix, rng, target_db=target)[None, None, :]
            else:  # unmastered: plain gain, stopping short of clipping
                g = _db(target - r)
                peak = float(np.max(np.abs(mix))) * g
                if peak > 0.99:
                    g *= 0.99 / peak
                stems *= g
        stems = stems.astype(np.float32)
        info["present"] = [s for i, s in enumerate(STEMS) if np.any(stems[i])]
        return Example(stems=stems, mix=stems.sum(axis=0, dtype=np.float32), info=info)
