"""v12's leads on the vocal's melody (ownstems/melody.py, procsynth.render_part's notes), on made-up sung lines."""

import numpy as np
import pytest
import soundfile as sf

from ownstems import STEMS, melody
from ownstems.audio import Library
from ownstems.ledger import Catalog, Clip, Ledger
from ownstems.mixer import MixConfig, Mixer
from synthsplit import procsynth

R = 44100
LINE = [(60, .4, 0), (62, .3, 0), (64, .5, .3), (67, .6, 0), (65, .25, 0), (64, .35, .5), (72, .4, 0), (71, .4, .2),
        (55, .5, 0), (57, .5, .4)]  # (MIDI, seconds, gap after)


def sing(line, tune=0.3, vibrato=0.3, noise=0.02, seed=0):
    """A voice-like line: 14 harmonics, 5.5 Hz vibrato, sung `tune` semitones sharp, over a little noise."""
    rng = np.random.default_rng(seed)
    out = []
    for midi, dur, gap in line:
        t = np.arange(int(dur * R)) / R
        f = 440 * 2 ** ((midi + tune - 69 + vibrato * np.sin(2 * np.pi * 5.5 * t)) / 12)
        ph = 2 * np.pi * np.cumsum(f) / R
        x = sum(np.sin(k * ph) / k ** 1.2 for k in range(1, 15))
        out += [x * np.minimum(1, np.minimum(t / 0.03, (dur - t) / 0.05)), np.zeros(int(gap * R))]
    x = np.concatenate(out)
    return x + noise * rng.standard_normal(len(x))


def test_a_sung_line_comes_back_as_its_notes():
    notes = melody.sung_notes(np.stack([sing(LINE)] * 2))
    assert [n.midi for n in notes] == [m for m, _, _ in LINE]
    starts = np.cumsum([0] + [d + g for _, d, g in LINE[:-1]])
    assert all(abs(n.start - s) < 0.04 for n, s in zip(notes, starts))
    assert [n.legato for n in notes] == [False, True, True, False, True, True, False, True, False, True]


def test_low_voices_and_flat_singers_too():
    line = [(45, .5, .1), (47, .5, .1), (48, .5, .1), (50, .6, .2)]
    assert [n.midi for n in melody.sung_notes(sing(line, tune=-0.4))] == [45, 47, 48, 50]


def test_no_melody_no_notes():
    rng = np.random.default_rng(1)
    assert melody.sung_notes(rng.standard_normal(4 * R) * 0.1) == []
    assert melody.sung_notes(np.zeros(4 * R)) == []
    assert melody.sung_notes(sing(LINE[:2])) == []  # two notes are not a line to play along with


def test_answers_fit_the_gaps():
    rng = np.random.default_rng(2)
    notes = melody.sung_notes(sing(LINE))
    seconds = len(sing(LINE)) / R
    answers = melody.answer_notes(notes, seconds, rng)
    assert answers
    sung = [(n.start, n.start + n.dur) for n in notes]
    for a in answers:
        assert a.midi in {n.midi for n in notes}
        assert a.start + a.dur <= seconds
        assert not any(a.start < e - 1e-6 and s < a.start + a.dur - 1e-6 for s, e in sung)  # never over the voice


def test_a_lead_plays_the_line_in_its_register():
    line = sing(LINE)
    sung = melody.sung_notes(line)
    notes = [procsynth.Note(s.start, s.dur, s.midi, 0.9, s.legato) for s in sung]
    moved = procsynth.to_register(notes, 84)
    assert {n.midi - m.midi for n, m in zip(moved, notes)} == {24}
    assert min(n.midi for n in procsynth.to_register(notes, 30)) >= procsynth.LOWEST + 5
    # Six random supersaw patches on the line. Pumped, band-passed or drowned in reverb, some are too smeared for
    # YIN to follow (they still play the notes); the dry ones must be heard on the line's own pitch classes.
    same = 0
    for seed in range(3, 9):
        rng = np.random.default_rng(seed)
        mu = procsynth.Music(rng, len(line) / R + 0.5)
        x, _ = procsynth.render_part(rng, mu, "supersaw", len(line), notes=notes)
        assert x.shape == (2, len(line)) and np.isfinite(x).all()
        same += {n.midi % 12 for n in melody.sung_notes(x)} == {n.midi % 12 for n in sung}
    assert same >= 3


def _one_vocal(root, tags) -> Library:
    """A catalog whose only clip is a vocal singing LINE clearly, tagged `tags`."""
    x = (sing(LINE) * 0.3).astype(np.float32)
    p = root / "sources" / "sung" / "line.wav"
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(p, x, R)
    led = Ledger(root)
    a = led.make(id="sung/line", path=p, source="sung", licence="CC0-1.0", licence_url="https://example.org/cc0",
                 credit="", origin="https://example.org")
    led.write_source("sung", [a])
    Catalog(root, led).write_source("sung", [Clip(artifact=a.id, stem="vocals", source="sung", split="train",
                                                  group="line", seconds=len(x) / R, rate=R, channels=1, tags=tags)])
    return Library(root)


@pytest.mark.parametrize("tags, leads", [
    (["singing"], True),
    (["spoken_word"], True),  # a ccMixter upload tagged spoken word: sung_notes judges its line
    (["speech", "train-clean-100"], False),  # LibriTTS-R
    (["path:data_by_singer/female1/excerpts/spoken"], False),  # VocalSet's spoken excerpts
])
def test_no_lead_on_read_speech(tmp_path, tags, leads):
    """sung_notes takes about one LibriTTS-R window in six for a line (train/STEMS.md, "v12"), so the mixer never
    offers it a speech clip: here the same clearly sung line gets a lead only when it is not tagged as speech."""
    cfg = MixConfig(seconds=6.0, vocal_lead=1.0, generated_song=0.0, real_song=0.0, gen_growl=0.0, gen_synth=0.0,
                    vocal_chops=0.0, edm_vocals=0.0, absent={s: 0.0 for s in STEMS})
    mixer = Mixer(_one_vocal(tmp_path, tags), cfg)
    rng = np.random.default_rng(4)
    got = [bool(mixer.example(rng).info.get("vocal_lead")) for _ in range(3)]
    assert all(got) if leads else not any(got)
