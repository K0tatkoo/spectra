# Tempo: the reference version and its measurements

`tempo.py` is Spectra's tempo tracker in numpy: the reference the iPhone engine
(`ios/SpectraCore/Sources/SpectraCore/dsp/Tempo*.swift`) is ported from and
tested against (`fixtures.py` writes `Tests/SpectraCoreTests/Fixtures/tempo.*`).
Android and Windows will port the Swift. It is signal maths only: no trained
model, nothing to license.

## What it does

1. **Onsets**: a 46 ms Hann STFT every 10 ms, log-spaced bands (6 per octave,
   30 Hz–16 kHz), log-compressed, and each band's rise over the previous frame
   (SuperFlux max filter), summed into four groups: kick/bass, low mids,
   high mids, hats. Plus the frame's level, for the steady-beat gate.
2. **Periodicity**: each group's onset curve over the newest 8 s, high-passed
   (0.5 s), Hann-windowed, autocorrelated and normalised; the four averaged.
3. **Tempo**: every tempo on a 0.2 % log grid from 40 to 250 BPM is scored by the
   autocorrelation at 1–6 beats plus half a beat (a pulse train: dotted and
   triplet periods lack the half beat).
4. **The count**: half and double time score alike, so which to show is a
   convention. Spectra uses the DJ one (drum & bass 174, dubstep 140, hip-hop
   90): a preference for 76–178 BPM, falling off outside. The other count is
   offered beside it.

Live mode recomputes every 0.5 s, averages the tempograms with a 4 s time
constant and gives a small bonus to the tempo already on screen, so the count
doesn't flip. A beat clock re-aligns to the onsets every 0.1 s for the flash.
File mode reads the whole song: its tempo, a tempo curve (a Viterbi path
through the per-second tempograms, so it follows real tempo changes) and every
beat (Ellis' dynamic programming beat tracker).

"No steady beat" when the confidence (the tempogram's peak over its median) is
under 0.03, or the onsets are too few for the sound (a held chord).

## Measured (2026-12-08)

Test sets, for measuring only (never trained on, never shipped, not in git):
GiantSteps Tempo (664 two-minute EDM previews, Schreiber & Müller's corrected
labels), GTZAN (999 thirty-second clips, 10 genres, Marchand's labels) and
Ballroom (698 dance excerpts). Accuracy 1 = within 4 % of the label;
accuracy 2 = also at ½, 2, ⅓ or 3 times it.

| file mode | acc 1 | acc 2 | librosa 0.11 acc 1 / 2 |
|---|---|---|---|
| GiantSteps | 87.3 | 95.2 | |
| GTZAN | 71.9 | 92.4 | 65.8 / 84.0 |
| Ballroom | 74.6 | 95.1 | 55.2 / 76.8 |

Accuracy 1 on GTZAN and Ballroom is mostly convention: their labels count pop
and rock at half the DJ tempo, and quickstep and jive at double. Live mode after
20 s: GTZAN 70.3 / 92.8, Ballroom 71.1 / 93.4; the shown tempo changes about 0.6
times a minute. Precision: median error 0.03 % (0.04 BPM at 128) against the
original GiantSteps labels, live and file alike, so one decimal is real.
Beats (F-measure, 70 ms): file mode GTZAN 78.9, Ballroom 81.9; live 66–70.
Confidence ≥ 0.08 is right (acc 2) ~95 % of the time; under 0.03 under half.
Speech, noise, held chords and silence read "no steady beat".

## Running it

    uv venv --python /usr/bin/python3 ~/datasets/tempo/.venv
    VIRTUAL_ENV=~/datasets/tempo/.venv uv pip install numpy scipy soundfile librosa
    ~/datasets/tempo/.venv/bin/python tools/tempo/evaluate.py --genres [--librosa]
    ~/datasets/tempo/.venv/bin/python tools/tempo/live_eval.py giantsteps,gtzan,ballroom
    ~/datasets/tempo/.venv/bin/python tools/tempo/beat_eval.py file
    ~/datasets/tempo/.venv/bin/python tools/tempo/fixtures.py

The data folder (`TEMPO_DATA`, default `~/datasets/tempo`): `giantsteps/audio`
(the JKU mirror, md5-checked against the dataset repo), `gtzan/genres`
(Hugging Face marsyas/gtzan), `ballroom/audio` + `ballroom/labels` (mtg.upf.edu
data1/data2), and the label repositories in `labels/` (GiantSteps,
TempoBeatDownbeat/gtzan_tempo_beat, CPJKU/BallroomAnnotations).
