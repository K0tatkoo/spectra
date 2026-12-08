"""Synth parts from a real synth: Surge XT's factory patches played from Python (a prototype, train/STEMS.md,
"Surge XT parts (prototype)"). Not used by the mixer: wiring it in is a later decision.

synthsplit/procsynth.py makes its patches up from oscillators, filters and effects written here; the synths in
real songs are voiced by sound designers. This plays the same note lists (procsynth's `*_notes`, or a vocal's
melody from melody.sung_notes) through Surge XT, an open-source synth, hosted by Spotify's pedalboard as a VST3,
on a random factory patch of the kind asked for, then a random pedalboard effects chain, and returns what
procsynth.render_part returns: stereo (2, total) at 44.1 kHz, RMS 1 where it plays, and what was played.

- Licences (checked 2026-12-08): Surge XT is GPL-3.0, and its FAQ says sounds made with it, from factory
  presets too, are the maker's to sell; GPL-3.0 §2 covers a program's output only when the output itself
  contains the program. Only `patches_factory` is used. The 37 third-party banks (`patches_3rdparty`) carry
  no licence of their own and the FAQ names factory presets only, so they are left out. No factory patch
  uses the convolution reverb, so no third-party impulse responses are involved. pedalboard is GPL-3.0 too:
  a training tool here, never shipped in the app.
- Same seed, same part: everything chosen here (patch, notes, register, velocities, effects) comes from the
  seed. Surge itself draws oscillator start phases, drift and the phase of free-running and random-start
  LFOs from its own random generator, seeded anew in every process, so by default (the patches as their
  designers made them) the same seed gives the same part with other start phases: the same sound, not the
  same samples. `exact=True` edits each patch as it is loaded (oscillators restart on every note, drift 0,
  LFOs restart with the note) and uses only the patches whose renders then come out the same whatever
  played before (`snr_db` >= MIN_SNR in surge_patches.json, built by `--check`). That costs sound: restarted
  unison voices start each note in phase, a click and a sweep, and some wide patches go mono, so it is for
  tests, not training. Either way a silent patch first plays the part's first note, as Surge keeps the
  last note's pitch for a glide across patch loads.
- One Surge per process, loaded on first use: ~7 s to load the plugin and ~7 s more for the first patch.
  After that an 8 s part costs 0.18 s on average, 0.4 s at p95 (`--bench`).
- Surge hears no host tempo from pedalboard, so a patch's own tempo-synced delays and LFOs run at 120 BPM.
  The effects added here follow the song's tempo.
- Windows only, as installed on the desktop (`SURGE_XT_VST3`, default the portable install in C:\\surge-xt).

    python -m ownstems.surge_parts --check            # (re)build surge_patches.json, ~80 s
    python -m ownstems.surge_parts --bench 60         # seconds and memory per 8 s part
    python -m ownstems.surge_parts --demo OUT [--root D:\\stems-clean]   # example parts as WAV
"""

from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from synthsplit import procsynth
from synthsplit.procsynth import Music, Note

SR = 44100
VST3 = os.environ.get("SURGE_XT_VST3",
                      r"C:\surge-xt\Surge Synth Team\Surge XT.vst3\Contents\x86_64-win\Surge XT.vst3")
LIST = Path(__file__).with_name("surge_patches.json")
SURGE_VERSION = "1.3.4"
KINDS = ("lead", "pluck", "pad", "supersaw", "poly")
FOLDER_KIND = {"Leads": "lead", "Plucks": "pluck", "Pads": "pad", "Polysynths": "poly"}
# Patches named for what the synth lane leaves to other lanes: keys, guitars, strings, reeds and voices ("keys are
# synth" and "vowels are synth" were v8's mistakes, train/STEMS.md), and a bass. Keys/ and Chords/ (one key, a whole
# chord) are not read at all.
IMITATES = re.compile(r"piano|organ|guitar|banjo|violin|harpsi|oboe|shanai|strings|choir|vocal|talky|formant|ooh|"
                      r"ahh|lala|music box|woody|bassline", re.IGNORECASE)
CENTRE = {"lead": (64, 82), "pluck": (60, 80), "pad": (55, 68), "supersaw": (60, 74), "poly": (60, 74)}
MIN_SNR = 40.0  # dB: two renders after different histories, this far apart or closer
_CLASS_ID = b"ABCDEF019182FAEB566D624153675854"  # Surge XT's VST3 processor class
_PARAM = re.compile(r'<(\w+) type="\d+" value="([^"]*)"')


# -- patches --------------------------------------------------------------------------------------------------------


def _data_dir() -> Path:
    return Path(VST3).parents[3] / "SurgeXTData"  # beside the bundle: <here>\Surge XT.vst3\Contents\x86_64-win\Surge XT.vst3


def fxp_chunk(path: Path) -> bytes:
    """A Surge .fxp's patch data: what the plugin saves and loads as its state."""
    b = Path(path).read_bytes()
    if b[:4] != b"CcnK" or b[8:12] != b"FPCh" or b[16:20] != b"cjs3":
        raise ValueError(f"not a Surge patch: {path}")
    size = struct.unpack(">i", b[56:60])[0]
    return b[60:60 + size]


def patch_xml(chunk: bytes) -> str:
    n = struct.unpack("<I", chunk[4:8])[0]
    return chunk[32:32 + n].decode("latin-1")  # some comments are Latin-1; this keeps every byte


def _with_xml(chunk: bytes, xml: str) -> bytes:
    b = xml.encode("latin-1")
    n = struct.unpack("<I", chunk[4:8])[0]
    return chunk[:4] + struct.pack("<I", len(b)) + chunk[8:32] + b + chunk[32 + n:]


def _set(xml: str, name: str, value: str) -> str:
    return re.sub(r'(<(?:%s) type="\d+" value=")[^"]*' % name, lambda m: m.group(1) + value, xml)


def repeatable(xml: str) -> str:
    """The edits that make a patch play the same every time (see the module docstring)."""
    xml = _set(xml, r"[ab]_drift", "0.000000")
    xml = _set(xml, r"[ab]_osc\d_retrigger", "1")
    return _set(xml, r"[ab]_lfo\d+_trigmode", "1")  # 0 free-running, 2 random start -> 1 restart on the note


def vstpreset(chunk: bytes) -> bytes:
    """Surge's state as a .vstpreset, which pedalboard's `preset_data` loads."""
    head, end = 48, 48 + len(chunk)
    return (b"VST3" + struct.pack("<i", 1) + _CLASS_ID + struct.pack("<q", end) + chunk
            + b"List" + struct.pack("<i", 2) + b"Comp" + struct.pack("<qq", head, len(chunk))
            + b"Cont" + struct.pack("<qq", end, 0))


def describe_patch(path: Path) -> dict:
    """What `--check` needs to know about a factory patch: kinds, poly or mono, and whether it can be used."""
    xml = patch_xml(fxp_chunk(path))
    p = dict(_PARAM.findall(xml))
    folder = path.parent.name
    kinds = [FOLDER_KIND[folder]]
    oscs = [(p.get(f"a_osc{i}_type"), p.get(f"a_osc{i}_param6"), p.get(f"a_mute_o{i}")) for i in (1, 2, 3)]
    # Unison voices are param 6 of the classic, wavetable, window and modern oscillators.
    if any(t in ("0", "2", "7", "8") and m == "0" and float(u or 1) >= 5 for t, u, m in oscs):
        kinds.append("supersaw")
    fx = {v for k, v in p.items() if re.fullmatch(r"fx\d+_type", k)}
    skip = ""
    if any(t == "4" for t, _, m in oscs if m == "0") or "10" in fx:
        skip = "needs audio input"  # audio-input oscillator, vocoder
    elif "31" in fx:
        skip = "convolution reverb"  # its impulse response could be third-party; no factory patch has one
    elif p.get("scenemode") in ("1", "3"):
        skip = "key or channel split"
    elif IMITATES.search(path.stem):
        skip = "named for another lane's sound"
    return {"path": f"{folder}/{path.name}", "name": path.stem, "kinds": kinds,
            "poly": p.get("a_polymode") == "0",
            "skip": skip}


@dataclass
class Patch:
    path: str
    name: str
    kinds: list[str]
    poly: bool
    preset: bytes = b""


_LIB: dict[bool, dict[str, list[Patch]]] = {}


def library(exact: bool = False) -> dict[str, list[Patch]]:
    """kind -> the usable factory patches of that kind (surge_patches.json), each ready to load; with `exact`,
    the repeatable ones, edited to repeat."""
    if exact not in _LIB:
        data = json.loads(LIST.read_text(encoding="utf-8"))
        root = _data_dir() / "patches_factory"
        lib: dict[str, list[Patch]] = {k: [] for k in KINDS}
        for e in data["patches"]:
            if exact and e["snr_db"] < MIN_SNR:
                continue
            c = fxp_chunk(root / e["path"])
            pt = Patch(e["path"], e["name"], e["kinds"], e["poly"],
                       vstpreset(_with_xml(c, repeatable(patch_xml(c))) if exact else c))
            for k in pt.kinds:
                lib[k].append(pt)
        _LIB[exact] = lib
    return _LIB[exact]


# -- the synth ------------------------------------------------------------------------------------------------------


_SYNTH = None
_SILENT: bytes = b""


def synth():
    """This process's Surge XT, loaded on first use."""
    global _SYNTH, _SILENT
    if _SYNTH is None:
        from pedalboard import load_plugin

        _SYNTH = load_plugin(VST3)
        init = fxp_chunk(_data_dir() / "patches_factory" / "Templates" / "Init Saw.fxp")
        xml = _set(_set(repeatable(patch_xml(init)), r"fx\d+_type", "0"), "volume", "-48.000000")
        _SILENT = vstpreset(_with_xml(init, xml))
    return _SYNTH


def _events(notes: list[Note], seconds: float) -> list[tuple[bytes, float]]:
    """Note list -> MIDI for pedalboard. A legato note starts before the last one ends, so a mono patch glides;
    a key struck again lets go of its last note first."""
    notes = sorted((n for n in notes if n.start < seconds), key=lambda n: n.start)
    ev: list[tuple[float, int, int, int]] = []
    last_off: dict[int, int] = {}
    for i, n in enumerate(notes):
        key = int(np.clip(round(n.midi), 0, 127))
        vel = int(np.clip(round(n.vel * 127), 1, 127))
        end = n.start + max(n.dur, 0.01)
        if i + 1 < len(notes) and notes[i + 1].legato:
            end = max(end, notes[i + 1].start + 0.005)
        if key in last_off:
            j = last_off[key]
            t0, _, k0, _ = ev[j]
            if t0 > n.start:
                ev[j] = (max(n.start - 0.0005, 0.0), 0, k0, 0)
        ev.append((n.start, 1, key, vel))
        last_off[key] = len(ev)
        ev.append((end, 0, key, 0))
    ev.sort(key=lambda e: (e[0], e[1]))  # at the same time, note-offs first
    return [(bytes([0x90 if on else 0x80, key, vel]), float(t)) for t, on, key, vel in ev]


def play(patch: Patch, notes: list[Note], total: int) -> np.ndarray:
    """The notes on the patch, dry: (2, total) float32."""
    s = synth()
    first = int(np.clip(round(min(notes, key=lambda n: n.start).midi), 0, 127))
    s.preset_data = _SILENT  # a fixed history: glides start from the first note, voices are free
    s([(bytes([0xB0, 123, 0]), 0.0), (bytes([0x90, first, 64]), 0.01), (bytes([0x80, first, 0]), 0.03),
       (bytes([0xB0, 123, 0]), 0.05)], duration=0.1, sample_rate=SR, num_channels=2, reset=True)
    s.preset_data = patch.preset
    y = s(_events(notes, total / SR), duration=total / SR, sample_rate=SR, num_channels=2, reset=True)
    out = np.zeros((2, total), dtype=np.float32)
    out[:, :min(total, y.shape[1])] = y[:, :total]
    return out


# -- effects --------------------------------------------------------------------------------------------------------


def effects(rng, mu: Music, kind: str):
    """A random pedalboard chain after the patch's own effects, and what it holds. Hardstyle leads are often a
    supersaw drowned in a long hall (anthem) or driven hard and band-limited (raw); the rest is the usual."""
    import pedalboard as pb

    u = rng.uniform
    chain, names = [], []
    style = str(rng.choice(["plain", "anthem", "raw"], p=(0.5, 0.3, 0.2) if kind in ("lead", "supersaw") else (1.0, 0, 0)))
    if style == "raw" or rng.random() < 0.08:
        chain += [pb.HighpassFilter(u(120, 300)), pb.Distortion(drive_db=u(10, 30)),
                  pb.PeakFilter(u(1200, 3500), u(2, 8), u(0.7, 2.0)), pb.LowpassFilter(u(5000, 12000))]
        names.append("drive")
    elif rng.random() < 0.3:
        chain.append(pb.HighpassFilter(u(80, 350)))
        names.append("hp")
    if rng.random() < (0.35 if kind == "pad" else 0.15):
        chain.append(pb.Chorus(rate_hz=u(0.2, 1.5), depth=u(0.1, 0.4), centre_delay_ms=u(5, 12), mix=u(0.2, 0.5)))
        names.append("chorus")
    if rng.random() < (0.4 if kind in ("lead", "pluck") else 0.2):
        chain.append(pb.Delay(delay_seconds=mu.beat * float(rng.choice([0.75, 0.5, 0.375, 0.25])),
                              feedback=u(0.15, 0.45), mix=u(0.1, 0.3)))
        names.append("delay")
    if rng.random() < 0.35 or style != "plain":
        chain.append(pb.Compressor(threshold_db=u(-26, -12), ratio=u(2, 6), attack_ms=u(1, 20), release_ms=u(50, 250)))
        names.append("comp")
    if style == "anthem":
        chain.append(pb.Reverb(room_size=u(0.85, 0.97), damping=u(0.2, 0.5), wet_level=u(0.3, 0.55),
                               dry_level=u(0.5, 0.8), width=1.0))
        names.append("hall")
    elif rng.random() < (0.7 if kind in ("pad", "supersaw") else 0.5):
        chain.append(pb.Reverb(room_size=u(0.4, 0.9), damping=u(0.3, 0.7), wet_level=u(0.1, 0.4),
                               dry_level=u(0.7, 1.0), width=u(0.6, 1.0)))
        names.append("reverb")
    return pb.Pedalboard(chain), names


# -- parts ----------------------------------------------------------------------------------------------------------


def _overlap(notes: list[Note]) -> int:
    """Most notes sounding at once. A note hands over to a legato one where that starts, and a note running
    under 30 ms into the next is one line, not a chord (a glide's gate is up to 1.05 steps)."""
    notes = sorted(notes, key=lambda n: n.start)
    ends = [n.start + n.dur - 0.03 for n in notes]
    for i in range(len(notes) - 1):
        if notes[i + 1].legato:
            ends[i] = min(ends[i], notes[i + 1].start)
    ev = sorted([(n.start, 1) for n in notes] + [(e, -1) for e in ends])
    k = most = 0
    for _, d in ev:
        k += d
        most = max(most, k)
    return most


def make_notes(rng, mu: Music, kind: str, centre: int, active: np.ndarray | None = None) -> list[Note]:
    """procsynth's music for each kind, in the bars `active` says (by default on and off in sections)."""
    active = mu.sections(rng) if active is None else active
    if kind == "lead":
        return procsynth.lead_notes(rng, mu, active, centre)
    if kind == "pluck":
        f = procsynth.arp_notes if rng.random() < 0.6 else procsynth.lead_notes
    elif kind == "pad":
        f = procsynth.pad_notes
    elif kind == "supersaw":
        f = procsynth.supersaw_notes if rng.random() < 0.6 else procsynth.lead_notes
    else:
        f = [procsynth.stab_notes, procsynth.pad_notes, procsynth.arp_notes][int(rng.choice(3, p=(0.5, 0.25, 0.25)))]
    return f(rng, mu, active, centre)


def render_part(rng, mu: Music, kind: str, total: int, notes: list[Note] | None = None,
                exact: bool = False) -> tuple[np.ndarray, str]:
    """One synth part over the whole song on a random factory patch of `kind` (KINDS), as procsynth.render_part:
    stereo (2, total) float32, RMS 1 where it plays, and a description. `notes`: play these, moved to the kind's
    register (a vocal's melody, ownstems/melody.py), instead of making some up. `exact`: the same samples for the
    same seed, on edited patches (module docstring)."""
    lo, hi = CENTRE[kind]
    centre = int(rng.integers(lo, hi))
    if notes is None:
        notes = make_notes(rng, mu, kind, centre)
    elif notes:
        notes = procsynth.to_register(notes, centre)
    notes = [n for n in notes if n.start < total / SR]
    if not notes:
        return np.zeros((2, total), dtype=np.float32), f"surge {kind}: no notes"
    pool = library(exact)[kind]
    if _overlap(notes) > 1:
        pool = [p for p in pool if p.poly] or pool
    patch = pool[int(rng.integers(len(pool)))]
    board, names = effects(rng, mu, kind)
    x = play(patch, notes, total)
    if len(board):
        x = board(x, SR)
    x = np.nan_to_num(x.astype(np.float64))
    loud = np.sqrt(np.mean(np.square(x), axis=0))
    playing = loud > 1e-4 * (loud.max() + 1e-12)
    rms = float(np.sqrt(np.mean(np.square(x[:, playing])))) if playing.any() else 0.0
    x = (x / rms if rms > 0 else x).astype(np.float32)
    return x, f"surge {kind} '{patch.name}' ({patch.path.split('/')[0]}) fx={'+'.join(names) or 'none'}"


def render(seed: int, kind: str, seconds: float = 8.0, notes: list[Note] | None = None,
           bpm: float | None = None, exact: bool = False) -> tuple[np.ndarray, str]:
    """render_part from a seed alone: the same seed gives the same part."""
    rng = np.random.default_rng(seed)
    mu = Music(rng, seconds + 0.5, bpm=bpm)
    return render_part(rng, mu, kind, int(seconds * SR), notes, exact)


# -- tools ----------------------------------------------------------------------------------------------------------


def _test_notes() -> list[Note]:
    mel = [Note(0.1 + 0.2 * i, 0.18, 64 + [0, 3, 7, 10, 12, 10, 7, 3][i % 8], 0.8) for i in range(10)]
    return mel + [Note(2.2, 1.6, k, 0.8) for k in (60, 64, 67, 71)]


def _snr(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10(np.sum(a.astype(np.float64) ** 2) / max(np.sum((a.astype(np.float64) - b) ** 2), 1e-30)))


def _alike(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """How alike two renders sound, phases aside: correlation of their 10 ms loudness, and the mean distance of
    their spectra (dB, 1/3-octave-ish bands)."""
    def env(x):
        m = x.astype(np.float64).mean(0)
        return np.sqrt(np.mean(m[: len(m) // 441 * 441].reshape(-1, 441) ** 2, axis=1))

    def bands(x):
        f = np.abs(np.fft.rfft(x.astype(np.float64).mean(0))) ** 2
        edges = np.unique(np.geomspace(40, 16000, 25) * len(x[0]) / SR).astype(int)
        return 10 * np.log10(np.array([f[i:j].sum() for i, j in zip(edges[:-1], edges[1:])]) + 1e-12)

    return float(np.corrcoef(env(a), env(b))[0, 1]), float(np.mean(np.abs(bands(a) - bands(b))))


def check() -> None:
    """Build surge_patches.json: every usable factory patch of the KINDS' folders that makes sound, and how far
    apart two `exact` renders of it come out after different histories (an unedited patch drawing random numbers
    for a varying number of notes in between): `snr_db`, 200 for the same samples."""
    import time

    root = _data_dir() / "patches_factory"
    found = sorted(p for f in FOLDER_KIND for p in (root / f).glob("*.fxp"))
    info = [describe_patch(p) for p in found]
    usable = [i for i in info if not i["skip"]]
    s = synth()
    notes = _test_notes()
    total = 4 * SR

    def one(i):
        c = fxp_chunk(root / i["path"])
        return play(Patch(i["path"], i["name"], i["kinds"], i["poly"], vstpreset(_with_xml(c, repeatable(patch_xml(c))))),
                    notes, total)

    t0 = time.perf_counter()
    first = {i["path"]: one(i) for i in usable}
    noisy = vstpreset(fxp_chunk(root / "Leads" / "Bad Childhood.fxp"))  # unedited: random phases on every note
    order = [usable[j] for j in np.random.default_rng(0).permutation(len(usable))]
    kept = []
    for k, i in enumerate(order):
        s.preset_data = noisy
        s([(bytes([0x90, 60 + j, 100]), 0.05 * j) for j in range(1 + k % 13)], duration=1.0, sample_rate=SR,
          num_channels=2, reset=True)
        a, b = first[i["path"]], one(i)
        snr = _snr(a, b)
        rms = float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
        if rms > 1e-3 and np.isfinite(a).all():
            kept.append({**{k2: i[k2] for k2 in ("path", "name", "kinds", "poly")}, "snr_db": round(min(snr, 200.0), 1)})
    kept.sort(key=lambda e: e["path"])
    skipped = {}
    for i in info:
        if i["skip"]:
            skipped[i["skip"]] = skipped.get(i["skip"], 0) + 1
    rep = [e for e in kept if e["snr_db"] >= MIN_SNR]
    out = {"surge": SURGE_VERSION, "source": "patches_factory only (train/STEMS.md, 'Surge XT parts (prototype)')",
           "found": len(info), "skipped": skipped, "silent": len(usable) - len(kept), "repeatable": len(rep),
           "patches": kept}
    head = json.dumps({k: v for k, v in out.items() if k != "patches"}, indent=1)[:-2]
    rows = ",\n  ".join(json.dumps(e, ensure_ascii=True) for e in kept)
    LIST.write_text(f'{head},\n "patches": [\n  {rows}\n ]\n}}\n', encoding="utf-8")
    by = {k: sum(k in e["kinds"] for e in kept) for k in KINDS}
    by_rep = {k: sum(k in e["kinds"] for e in rep) for k in KINDS}
    print(f"{len(kept)} of {len(info)} patches usable (skipped {skipped}), per kind {by}; repeatable for exact: "
          f"{len(rep)}, per kind {by_rep}; {time.perf_counter() - t0:.0f} s")


def _memory() -> str:
    if os.name != "nt":
        return ""
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                           "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                           "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]

    k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    c = PMC()
    c.cb = ctypes.sizeof(c)
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    mb = 2 ** 20
    return (f"working set {c.WorkingSetSize / mb:.0f} MB (peak {c.PeakWorkingSetSize / mb:.0f}), "
            f"commit {c.PrivateUsage / mb:.0f} MB (peak {c.PeakPagefileUsage / mb:.0f})")


def bench(count: int) -> None:
    """Seconds per 8 s part over `count` parts of random kinds, a repeat check, and this process's memory."""
    import time

    print("before:", _memory())
    t = time.perf_counter()
    library()
    synth()
    render(0, "lead")
    print(f"start-up {time.perf_counter() - t:.1f} s;", _memory())
    rng = np.random.default_rng(1)
    times = []
    for k in range(count):
        kind = str(rng.choice(KINDS))
        t = time.perf_counter()
        render(1000 + k, kind)
        times.append(time.perf_counter() - t)
    times = np.array(times)
    print(f"{count} parts of 8 s: mean {times.mean():.3f} s, median {np.median(times):.3f}, p95 "
          f"{np.percentile(times, 95):.3f}, max {times.max():.3f}")
    print("after:", _memory())
    for exact in (False, True):
        jobs = list(enumerate(KINDS * 4))
        first = [render(2000 + k, kind, exact=exact)[0] for k, kind in jobs]
        second = [render(2000 + k, kind, exact=exact)[0] for k, kind in reversed(jobs)][::-1]  # other histories
        ab = list(zip(first, second))
        snr = np.array([_snr(a, b) for a, b in ab])
        alike = np.array([_alike(a, b) for a, b in ab])
        print(f"{'exact' if exact else 'natural'}: the same seed twice, {len(ab)} parts: samples {np.median(snr):.0f} dB "
              f"apart (median, min {snr.min():.0f}); loudness corr {alike[:, 0].mean():.3f}, spectra "
              f"{alike[:, 1].mean():.2f} dB apart (mean)")


def demo(out: Path, root: Path | None) -> None:
    """Example parts as WAV for listening: generated hardstyle-tempo leads, supersaws, a pluck and a pad, and with
    `root` (the catalog) leads doubling held-out vocals' melodies, the vocal mixed in."""
    from scipy.io import wavfile

    out.mkdir(parents=True, exist_ok=True)
    lines = []
    plan = [("lead", 11), ("lead", 12), ("supersaw", 13), ("supersaw", 14), ("pluck", 15), ("pad", 16)]
    for kind, seed in plan:
        rng = np.random.default_rng(seed)
        mu = Music(rng, 8.5, bpm=float(rng.uniform(148, 156)), scales=("minor", "harmonic_minor", "phrygian"))
        lo, hi = CENTRE[kind]  # every bar playing, for listening (training parts come and go in sections)
        notes = make_notes(rng, mu, kind, int(rng.integers(lo, hi)), active=np.ones(mu.bars, dtype=bool))
        x, desc = render_part(rng, mu, kind, 8 * SR, notes)
        name = f"{len(lines) + 1:02d}-{kind}.wav"
        wavfile.write(out / name, SR, (0.25 * x).T.astype(np.float32))
        lines.append(f"{name}\t{desc}\t{mu.bpm:.0f} BPM")
    if root is not None:
        from . import melody
        from .audio import Library
        from .mixer import MixConfig, Mixer, rms_db

        mixer = Mixer(Library(root), MixConfig(seconds=8.0, split="valid"), generators=False)
        rng = np.random.default_rng(7)
        got = 0
        for _ in range(200):
            if got >= 3:
                break
            clip = mixer._pick("vocals", rng, set())
            if clip is None:
                continue
            v = mixer._clip_audio(clip, rng, 8 * SR)
            if v is None:
                continue
            sung = melody.sung_notes(v)
            if not sung:
                continue
            notes = [Note(s.start, s.dur, s.midi, 0.9, s.legato) for s in sung]
            mu = Music(rng, 8.5, bpm=150.0)
            x, desc = render_part(rng, mu, "lead", 8 * SR, notes)
            v = v.astype(np.float64) * 10 ** ((-20 - rms_db(v)) / 20)
            mix = v + x * 10 ** (-23 / 20)
            name = f"{len(lines) + 1:02d}-vocal-lead.wav"
            wavfile.write(out / name, SR, (0.8 * mix / max(1.0, np.abs(mix).max())).T.astype(np.float32))
            lines.append(f"{name}\t{desc}\tvocal {clip.source}:{clip.group}, lead doubling its melody")
            got += 1
    (out / "index.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--check", action="store_true", help="rebuild surge_patches.json")
    ap.add_argument("--bench", type=int, default=0, help="time this many 8 s parts")
    ap.add_argument("--demo", type=Path, help="write example parts here")
    ap.add_argument("--root", type=Path, help="the catalog, for --demo's vocal leads")
    a = ap.parse_args()
    if a.check:
        check()
    if a.bench:
        bench(a.bench)
    if a.demo:
        demo(a.demo, a.root)
