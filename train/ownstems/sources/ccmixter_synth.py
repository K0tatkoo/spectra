"""ccMixter synth and synth-FX parts: real synths that producers put up for remixing (v7).

Every synth the model had learned from was made by a program (procsynth, Slakh's patches), while
"other" had real recordings with real rooms, and v6 sent the owner's anthem leads to "other"
(train/STEMS.md, "Where v6's synth goes"). These are real producers' synth parts, from their own
sessions, with their own effects.

Licence: per upload, as each upload's own `license_url` says; only CC BY (any version) and CC0 pass
(licences.normalize), re-checked here from the URL the fetch recorded. Fetched 2026-11-29 by
train/prepare/instruments: ccm_list.py listed every upload tagged `sample` plus a synth tag
(synthesizer, pad, lead, arp, fx, chiptune, trance, edm, electronic…) under CC BY and CC0 through the
query API (https://ccmixter.org/query-api, terms approved by the owner 2026-11-17), one request a
second; ccm_pick_synth.py dropped remixes, covers and non-commercial or AI-tagged uploads, and kept a
file only when its own label names a synth part or a synth FX; fetch_list.py downloaded each with its
upload page as Referer and checked it against the SHA-1 ccMixter publishes. Files:
sources/instruments-raw/ccmixter-synth/<family>/<upload>/<file>, recorded in
sources/instruments-raw/manifest.jsonl with source "ccmixter-synth".

Stem: "synth" for both families (synth, fx). Group = the uploader, split the way ccmixter.py splits
that uploader's a cappellas, so one musician stays on one side.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..audio import probe
from ..ledger import Artifact, Clip, Ledger, split_for, today
from ..licences import NEEDS_CREDIT, normalize

NAME = "ccmixter-synth"
TITLE = "ccMixter synth and synth-FX parts"
LICENCE = "per upload"
LICENCE_URL = "https://ccmixter.org/query-api"
CREDIT = ""
ORIGIN = "https://ccmixter.org/api/query"
RAW = "instruments-raw"
# Uploads whose own title or description says they are made from someone else's recording (none yet).
EXCLUDE: dict[int, str] = {}
# Files whose sound is not their label (v8, train/STEMS.md, "v8"): v6, which never trained on these, fed
# each part alone (tools/audit_parts.py, 3 x 8 s) put >= 8 % of it in drums, >= 30 % of its 6-16 kHz in
# drums, or >= 50 % of its 0.2-8 kHz in vocals. Drum loops and hat bleed labelled "synth" taught v7 that
# the owner's hats are synth. 27 of 279 parts, 88 min of 16.6 h, all on the training side. And parts with
# >= 40 % of their energy below G2 (98 Hz), measured on the file: bass lines, which the synth lane leaves
# to bass by its own definition (procsynth: nothing below G2), and v7's bass dipped twice as often as v6's.
EXCLUDE_FILES: dict[str, str] = {
    "12054/orang_redux_777_-_Breath_SFX_1_.mp3.mp3": "drums 10 %, drums 100 % of 6-16 kHz",
    "15025/bmccosar_-_The_Wind_of_Distant_Planets_(8_12_fx_gchords).mp3": "drums 36 % of 6-16 kHz",
    "15029/bmccosar_-_The_Wind_of_Distant_Planets_(12_12_fx_wind).mp3": "drums 51 % of 6-16 kHz",
    "31819/laerlooper_-_Here_s_the_Keys.mp3": "drums 20 %, drums 52 % of 6-16 kHz",
    "33798/Wired_Ant_-_Dark_night_advice_3.mp3": "vocals 82 % of 0.2-8 kHz",
    "35234/Coruscate_-_Clockwork_Occupy_Loops_3.mp3": "drums 34 %, drums 73 % of 6-16 kHz",
    "35234/Coruscate_-_Clockwork_Occupy_Loops_4.mp3": "drums 92 %, drums 94 % of 6-16 kHz",
    "38523/theod_-_History_is_repeating_itself_6.mp3": "drums 14 %",
    "40032/Wired_Ant_-_Please_don_t_leave_2.mp3": "vocals 81 % of 0.2-8 kHz",
    "40493/Kamihamiha_-_Kamihamiha_-_The_Game_Has_Changed_(Full_Stems)_2.mp3": "drums 13 %, drums 39 % of 6-16 kHz",
    "49422/stellarartwars_-_Love_Liberation_Front_(Stems)_4.mp3": "drums 78 % of 6-16 kHz",
    "50374/stellarartwars_-_Techno_Club_19_part_2_(stems)_4.mp3": "drums 72 % of 6-16 kHz",
    "50895/stellarartwars_-_Acid_5_Stems_-_The_Goose_Report.mp3": "drums 12 %, drums 33 % of 6-16 kHz",
    "51173/stellarartwars_-_Dave_17.mp3": "drums 29 %",
    "51450/stellarartwars_-_Chill_Out_15_pt2_6.mp3": "drums 78 %, drums 100 % of 6-16 kHz",
    "51650/stellarartwars_-_Barnstormer_2015_(Pukka_Mix_Stems)_4.mp3": "drums 31 %",
    "51856/stellarartwars_-_Adam_6.mp3": "vocals 59 % of 0.2-8 kHz",
    "52321/stellarartwars_-_Dave_30_(stems)_1.mp3": "drums 8 %",
    "52509/JohnFletcher_-_Cold_Fusion_13.mp3": "drums 96 % of 6-16 kHz",
    "52509/JohnFletcher_-_Cold_Fusion_14.mp3": "drums 94 % of 6-16 kHz",
    "54821/sidfaiwu_-_Meant_Wadi_4.flac": "drums 20 %, drums 30 % of 6-16 kHz",
    "55540/Zutsuri_-_Altar_3.flac": "vocals 99 % of 0.2-8 kHz",
    "55540/Zutsuri_-_Altar_6.flac": "vocals 64 % of 0.2-8 kHz",
    "57041/tonux_gix_-_AXt813_-_Synth_effects_(x128.39_BPM).flac": "drums 8 %",
    "58502/Apoxode_-_Hyptronica_1.flac": "drums 100 %, drums 100 % of 6-16 kHz",
    "58502/Apoxode_-_Hyptronica_3.flac": "drums 99 %, drums 100 % of 6-16 kHz",
    "58502/Apoxode_-_Hyptronica_4.flac": "drums 10 %, drums 48 % of 6-16 kHz",
    "21067/spinmeister_-_Intergalactic_Journey_8.mp3": "70 % of its energy below G2 (98 Hz): a bass line",
    "23259/teru_-_110_Downtempo_Electronic_1.mp3": "65 % of its energy below G2 (98 Hz): a bass line",
    "33078/jameswomack_-_Gracias_por_el_Paseo_4.mp3": "40 % of its energy below G2 (98 Hz): a bass line",
    "33357/Jasper_-_Wobbly_Bass13_5.mp3": "74 % of its energy below G2 (98 Hz): a bass line",
    "33357/Jasper_-_Wobbly_Bass13_6.mp3": "97 % of its energy below G2 (98 Hz): a bass line",
    "33357/Jasper_-_Wobbly_Bass13_8.mp3": "48 % of its energy below G2 (98 Hz): a bass line",
    "33745/Wired_Ant_-_Cool_therapist_3.mp3": "74 % of its energy below G2 (98 Hz): a bass line",
    "39945/Wired_Ant_-_Eternal_Loop_of_Glue_-_Instrumental_2.mp3": "49 % of its energy below G2 (98 Hz): a bass line",
    "39945/Wired_Ant_-_Eternal_Loop_of_Glue_-_Instrumental_3.mp3": "43 % of its energy below G2 (98 Hz): a bass line",
    "39945/Wired_Ant_-_Eternal_Loop_of_Glue_-_Instrumental_4.mp3": "43 % of its energy below G2 (98 Hz): a bass line",
    "41102/smilingcynic_-_beat_me_5.mp3": "60 % of its energy below G2 (98 Hz): a bass line",
    "41473/AnalogByNature_-_Analog_By_Nature_-_Are_You_Ready.mp3": "71 % of its energy below G2 (98 Hz): a bass line",
    "48939/sofamusik_-_synth_samples_1.mp3": "55 % of its energy below G2 (98 Hz): a bass line",
    "49615/stellarartwars_-_being_a_burke_(vangelis_jarre_hardcastle_ish_stems)_1.mp3": "51 % of its energy below G2 (98 Hz): a bass line",
    "54821/sidfaiwu_-_Meant_Wadi_3.flac": "69 % of its energy below G2 (98 Hz): a bass line",
    "56615/tobias_weber_-_The_Stabbed_Peach_(Instrumental)_8.flac": "50 % of its energy below G2 (98 Hz): a bass line",
}


def fetch(root: Path, args) -> None:
    print(f"{NAME}: fetched by train/prepare/instruments (ccm_list.py, ccm_pick_synth.py, fetch_list.py)")


# v9 (train/STEMS.md, "v9"): a part whose own label names only keys ("keyboards", "keys", "keyboards 2", "keys
# drive"...) and no synth word is out. ccm_pick_synth.py took them for v7 because their uploads are tagged
# synthesizer, but a "keyboards" part may be a piano, an electric piano or an organ: v7 and v8 learnt "keys
# are synth" and sent the owner's piano intros to synth (89 of 236 parts, 7.8 h of 14.5).
KEYS_ONLY = re.compile(r"\bkey", re.I)
SYNTH_WORD = re.compile(r"synth|lead|\bpads?\b|\barp|pluck|saw|moog|juno|analog|acid|303|stab|chip|8.?bit|square|wobble", re.I)


def keys_only(label: str) -> bool:
    return bool(KEYS_ONLY.search(label or "")) and not SYNTH_WORD.search(label or "")


def uploader(page: str) -> str:
    m = re.search(r"ccmixter\.org/files/([^/]+)/", page or "")
    return m.group(1) if m else "unknown"


def index(root: Path, ledger: Ledger, workers: int = 8):
    raw = Path(root) / "sources" / RAW
    manifest = raw / "manifest.jsonl"
    if not manifest.exists():
        raise SystemExit(f"{NAME}: not fetched")
    arts, clips, skipped = [], [], 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("source") != NAME:
            continue
        if int(r["upload_id"]) in EXCLUDE:
            skipped += 1
            continue
        m = re.search(r"\(upload licence (\S+)\)", r.get("licence_evidence", ""))
        lic_url = m.group(1) if m else ""
        lid, _ = normalize(lic_url) if lic_url else (None, "no licence URL recorded")
        p = raw / r["file"]
        if f"{r['upload_id']}/{p.name}" in EXCLUDE_FILES or keys_only(r.get("label", "")):
            skipped += 1
            continue
        if lid is None or not p.exists():
            skipped += 1
            continue
        try:
            seconds, rate, channels = probe(p)
        except RuntimeError:
            skipped += 1  # a file libsndfile can't read is not training data
            continue
        aid = f"{NAME}/{r['upload_id']}/{p.name}"
        arts.append(Artifact(id=aid, path=p.relative_to(Path(root)).as_posix(), source=NAME, licence=lid,
                             licence_url=lic_url, credit=r.get("credit", "") if lid in NEEDS_CREDIT else "",
                             origin=r.get("referer") or r["url"], bytes=p.stat().st_size, sha256=r["sha256"],
                             fetched=r.get("fetched", today())[:10],
                             published_checksum=f"sha1-base32:{r['sha1_b32']}" if r.get("sha1_b32") else ""))
        who = uploader(r.get("referer", ""))
        clips.append(Clip(artifact=aid, stem="synth", source=NAME, split=split_for("ccmixter", who), group=who,
                          seconds=round(seconds, 3), rate=rate, channels=channels,
                          tags=[r["family"], r.get("label", "")]))
    print(f"{NAME}: {len(clips)} clips, {skipped} skipped (excluded, licence or unreadable)")
    return arts, clips
