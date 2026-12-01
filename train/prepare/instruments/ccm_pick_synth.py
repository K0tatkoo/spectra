"""Picks isolated synth and synth-FX parts from ccMixter listings (ccm_list.py output) for the synth
lane, as ccm_pick.py picks instrument parts (it drops synths on purpose: they were "other"'s then).
Added for v7 of the stem model (train/STEMS.md, "v7"): every synth v6 learned was generated, and it
sent the owner's real, roomy anthem leads to "other".

Upload rules (as ccm_pick.py): CC BY or CC0 only, no non-commercial / AI / remix / cover uploads.
File rules: audio only; its own label (or, when the label is only a format, its file name) must
name a synth part (a synth, lead, pad, arp, pluck, saw stack, chip or analog patch; not "keyboards",
which v7 took from uploads tagged synthesizer and v9 dropped) or a synth FX (riser, sweep, downlifter, impact, zap); mixes, vocals, drums, bass, guitar, piano, organ, strings
and other instruments, previews and loop kits are dropped. Of one part in several formats the best
is kept (WAV/FLAC over OGG over MP3).

    python ccm_pick_synth.py <out-fetch.json> <listing.jsonl> [<listing.jsonl> ...]

Writes fetch_list.py's items: dest ccmixter-synth/<family>/<upload>/<file>, source "ccmixter-synth".
"""
import collections
import json
import re
import sys
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ownstems.licences import normalize  # noqa: E402

BAD_TAGS = {"non_commercial", "noncommercial", "ai_generated", "ai-generated", "ai", "remix", "cover", "covers"}
AUDIO = {".wav": 3, ".flac": 3, ".aif": 3, ".aiff": 3, ".ogg": 2, ".mp3": 1}
FORMAT_ONLY = re.compile(r"^(hq |lq )?(mp3|flac|wav|ogg|aiff?|zip|alt\w* file format|alternate.*|stems?|sample|samples|audio|"
                         r"file|version \d+|\d+)$")
REJECT = re.compile(r"\bmix|full|\bsong\b|master|instrumental|backing|karaoke|vocal|vox|acap|a cap|pella|voice|\bsing|choir|"
                    r"\brap\b|preview|demo|snippet|metronome|click|guide|\bref(erence)?\b|bounce|bpm only|loop ?kit|"
                    r"drum|kick|snare|\bhats?\b|hi-?hat|cymbal|perc|clap|\bbeat|break|808|\bbass|\bsub\b|"
                    r"guitar|\bgtr|piano|rhodes|wurli|organ|hammond|violin|viola|cello|\bstrings?\b|sax|trumpet|"
                    r"trombone|horn|brass|flute|clarinet|harp\b|mandolin|banjo|ukulele|accordion|harmonica|"
                    r"field rec|soundscape|ambien|atmos|drone|speech|spoken|narrat")
FAMILIES = [
    ("fx", r"\bs?fx\b|riser|uplifter|downlifter|sweep|whoosh|impact|\bzaps?\b|laser|swoosh|noise ?(rise|sweep)"),
    ("synth", r"synth|\blead\b|\bleads\b|\bpads?\b|\barp(s|eggio|eggiator)?\b|pluck|supersaw|\bsaws?\b|moog|juno|"
              r"\bsquare\b|chip ?tune|8.?bit|analog|\bacid\b|303|stab|\bwobble\b|\bkeys? ?synth"),
]
FAM = [(n, re.compile(r, re.I)) for n, r in FAMILIES]


def lic_ok(url):
    u = (url or "").lower()
    if any(x in u for x in ("-nc", "/nc", "-nd", "/nd", "-sa", "/sa", "sampling", "nc-")):
        return False
    return "/by/" in u or "zero" in u or "publicdomain" in u


def family(text):
    t = text.lower()
    if REJECT.search(t):
        return None
    for n, rx in FAM:
        if rx.search(t):
            return n
    return None


def main():
    out_path, listings = sys.argv[1], sys.argv[2:]
    recs, seen = [], set()
    for path in listings:
        for line in open(path):
            u = json.loads(line)
            if int(u["upload_id"]) not in seen:
                seen.add(int(u["upload_id"]))
                recs.append(u)
    up_drop = collections.Counter()
    picked, skipped = [], collections.Counter()
    for u in recs:
        tags = {t.strip().lower() for t in (u.get("upload_tags") or "").split(",") if t.strip()}
        if not lic_ok(u.get("license_url")):
            up_drop["licence"] += 1
            continue
        if tags & BAD_TAGS:
            up_drop["tag " + sorted(tags & BAD_TAGS)[0]] += 1
            continue
        if re.search(r"\bcover\b", str(u.get("upload_name") or ""), re.I):
            up_drop["cover in title"] += 1
            continue
        lid, why = normalize(u.get("license_url"))
        if lid is None:
            up_drop["licence: " + str(why)] += 1
            continue
        best = {}
        for f in u.get("files") or []:
            name = f.get("file_name") or ""
            ext = PurePosixPath(name).suffix.lower()
            if (f.get("file_format_info") or {}).get("media-type") != "audio" or ext not in AUDIO:
                continue
            label = str(f.get("file_nicname") or "").strip().lower()
            text = label
            if FORMAT_ONLY.match(label):  # a bare "mp3" may be the whole song: the file name must name a part
                stem = re.sub(r"[_\-.]+", " ", PurePosixPath(name).stem.lower())
                title = re.sub(r"[_\-.]+", " ", str(u.get("upload_name") or "").lower())
                text = stem.replace(title, " ") if title else stem
            fam = family(text)
            # (v7 also took "keyboards" from uploads tagged synthesizer; v9 dropped that: a "keyboards" part is
            # as often a piano or an organ, and v7 and v8 sent the owner's piano to synth. train/STEMS.md, "v9".)
            if not fam:
                skipped[label] += 1
                continue
            key = re.sub(r"\b(mp3|flac|wav|ogg|aiff?|hq|lq|version|format|alt\w*)\b", "", text).strip()
            cand = {"upload_id": int(u["upload_id"]), "family": fam, "label": label, "file": name,
                    "url": f.get("download_url"), "bytes": f.get("file_rawsize") or 0, "rank": AUDIO[ext],
                    "licence": lid, "licence_url": u.get("license_url"), "page": u.get("file_page_url"),
                    "credit": f"\"{str(u.get('upload_name') or '').strip()}\" by {str(u.get('user_name') or '').strip()} "
                              f"(ccMixter, {u.get('file_page_url')})",
                    "sha1": f.get("file_extra", {}).get("sha1") if isinstance(f.get("file_extra"), dict) else None}
            if key not in best or cand["rank"] > best[key]["rank"]:
                best[key] = cand
        picked += best.values()
    print(f"{len(recs)} uploads listed; dropped: " + ", ".join(f"{k} {v}" for k, v in up_drop.most_common()))
    by = collections.defaultdict(lambda: [0, 0, set()])
    for p in picked:
        b = by[p["family"]]
        b[0] += 1
        b[1] += p["bytes"]
        b[2].add(p["upload_id"])
    for fam, (n, size, ups) in sorted(by.items(), key=lambda x: -x[1][1]):
        print(f"  {fam:6} {n:5} files from {len(ups):4} uploads, {size / 1e9:6.2f} GB")
    print(f"  total  {len(picked):5} files, {sum(p['bytes'] for p in picked) / 1e9:.2f} GB")
    print("labels picked:", collections.Counter(p["label"] for p in picked).most_common(40))
    print("most common labels skipped:", skipped.most_common(30))
    items = [{"dest": f"ccmixter-synth/{p['family']}/{p['upload_id']}/{p['file']}", "url": p["url"], "referer": p["page"],
              "sha1_b32": p["sha1"], "licence": p["licence"],
              "licence_evidence": f"{p['page']} (upload licence {p['licence_url']})", "credit": p["credit"],
              "source": "ccmixter-synth", "family": p["family"], "label": p["label"], "upload_id": p["upload_id"],
              "bytes": p["bytes"]} for p in picked]
    json.dump(items, open(out_path, "w"), indent=0)


if __name__ == "__main__":
    main()
