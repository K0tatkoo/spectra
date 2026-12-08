"""Surge XT parts (ownstems/surge_parts.py): the parts that need no plugin, on made-up patches and notes. Rendering
itself needs Surge XT and pedalboard on the Windows desktop (`python -m ownstems.surge_parts --bench`)."""

import json
import struct

import pytest

from ownstems import surge_parts as sp
from synthsplit.procsynth import Note

XML = ('<?xml version="1.0"?><patch revision="9"><meta name="T" category="Leads" comment="caf\xe9" author="x" />'
       '<parameters><a_drift type="2" value="0.300000" /><a_osc1_retrigger type="0" value="0" />'
       '<b_osc3_retrigger type="0" value="0" /><a_lfo0_trigmode type="0" value="0" />'
       '<a_lfo11_trigmode type="0" value="2" /><a_polymode type="0" value="0" /></parameters></patch>')
WAVETABLE = b"\x01\x02\x03\x04" * 5


def chunk(xml=XML, tail=WAVETABLE) -> bytes:
    body = xml.encode("latin-1")
    return b"sub3" + struct.pack("<I", len(body)) + struct.pack("<6I", len(tail), 0, 0, 0, 0, 0) + body + tail


def fxp(data: bytes) -> bytes:
    head = struct.pack(">4si4si4sii28si", b"CcnK", len(data) + 52, b"FPCh", 1, b"cjs3", 1, 1, b"T", len(data))
    assert len(head) == 60
    return head + data


def test_an_fxp_gives_back_its_patch_data(tmp_path):
    f = tmp_path / "T.fxp"
    f.write_bytes(fxp(chunk()) + b"trailing")
    assert sp.fxp_chunk(f) == chunk()
    f.write_bytes(b"RIFF" + bytes(80))
    with pytest.raises(ValueError):
        sp.fxp_chunk(f)


def test_repeatable_edits_keep_every_other_byte():
    c = chunk()
    edited = sp._with_xml(c, sp.repeatable(sp.patch_xml(c)))
    xml = sp.patch_xml(edited)
    assert 'a_drift type="2" value="0.000000"' in xml
    assert 'a_osc1_retrigger type="0" value="1"' in xml and 'b_osc3_retrigger type="0" value="1"' in xml
    assert 'a_lfo0_trigmode type="0" value="1"' in xml and 'a_lfo11_trigmode type="0" value="1"' in xml
    assert "caf\xe9" in xml  # a Latin-1 comment survives
    assert edited.endswith(WAVETABLE) and edited[8:32] == c[8:32]
    assert struct.unpack("<I", edited[4:8])[0] == len(xml.encode("latin-1"))


def test_vstpreset_holds_the_state_where_its_chunk_list_says():
    c = chunk()
    p = sp.vstpreset(c)
    assert p[:4] == b"VST3" and p[8:40] == sp._CLASS_ID
    at = struct.unpack("<q", p[40:48])[0]
    assert p[at:at + 4] == b"List" and struct.unpack("<i", p[at + 4:at + 8])[0] == 2
    entries = {p[at + 8 + 20 * i: at + 12 + 20 * i]: struct.unpack("<qq", p[at + 12 + 20 * i: at + 28 + 20 * i])
               for i in range(2)}
    off, size = entries[b"Comp"]
    assert p[off:off + size] == c
    assert entries[b"Cont"][1] == 0


def test_events_glide_on_legato_and_let_go_before_a_key_is_struck_again():
    notes = [Note(0.0, 0.35, 60, 0.8), Note(0.4, 0.3, 62, 1.0, legato=True), Note(0.6, 0.2, 60, 0.5),
             Note(0.9, 0.2, 140.4, 0.0), Note(9.0, 1.0, 64)]
    ev = sp._events(notes, 8.0)
    on = [(t, m[1], m[2]) for m, t in ev if m[0] == 0x90]
    off = {(m[1], round(t, 4)) for m, t in ev if m[0] == 0x80}
    assert [k for _, k, _ in on] == [60, 62, 60, 127]  # out of range clipped, past the end dropped
    assert on[0][2] == round(0.8 * 127) and on[3][2] == 1
    assert (60, 0.405) in off  # held past the legato note's start, so a mono patch glides
    assert (62, 0.7) in off
    assert [t for _, t in ev] == sorted(t for _, t in ev)
    # The second 60 starts at 0.6, after the first let go at 0.405: off, then on again.
    times60 = [(m[0], t) for m, t in ev if m[1] == 60]
    assert times60 == sorted(times60, key=lambda e: e[1])
    assert times60[1][0] == 0x80 and times60[2][0] == 0x90


def test_a_key_struck_again_while_held_is_released_just_before():
    ev = sp._events([Note(0.0, 1.0, 60), Note(0.5, 0.2, 60)], 8.0)
    assert [(m[0], round(t, 4)) for m, t in ev] == [(0x90, 0.0), (0x80, 0.4995), (0x90, 0.5), (0x80, 0.7)]


def test_overlap_counts_voices_but_not_a_gliding_line():
    assert sp._overlap([Note(0, 1, 60), Note(1, 1, 62)]) == 1
    assert sp._overlap([Note(0, 1, 60), Note(0, 1, 64), Note(0.5, 1, 67)]) == 3
    assert sp._overlap([Note(0, 0.6, 60), Note(0.5, 0.5, 62, legato=True)]) == 1
    assert sp._overlap([Note(0, 0.52, 60), Note(0.5, 0.5, 62)]) == 1  # a gate a little long
    assert sp._overlap([Note(0, 0.6, 60), Note(0.5, 0.5, 62)]) == 2


def test_the_patch_list_is_factory_patches_only():
    data = json.loads(sp.LIST.read_text(encoding="utf-8"))
    assert data["surge"] == sp.SURGE_VERSION
    assert data["patches"]
    for e in data["patches"]:
        folder = e["path"].split("/")[0]
        assert folder in sp.FOLDER_KIND and "3rdparty" not in e["path"]
        assert sp.FOLDER_KIND[folder] in e["kinds"] and set(e["kinds"]) <= set(sp.KINDS)
        assert not sp.IMITATES.search(e["name"])
    for kind in sp.KINDS:
        assert sum(kind in e["kinds"] for e in data["patches"]) >= 30
        assert sum(kind in e["kinds"] and e["snr_db"] >= sp.MIN_SNR for e in data["patches"]) >= 20
