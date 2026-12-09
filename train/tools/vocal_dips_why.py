"""Why our vocal lane dims on the owner's songs, measured before v13 (train/STEMS.md, "Before v13"). At the
frames where ours sits > 6 dB under the app's vocals (tools/lane_dips.py's definition, the same frames), two
readings are tested against the frames where it does not dip:

- a lead on the vocal's notes (v12's premise): the share of the app's synth lane on the harmonics of the
  vocal's pitch, against the same comb a semitone up and down (log2 ratio; 0 = no more than chance);
- a hard-tuned vocal: how little the app vocal's pitch moves (median cents per 10 ms over +-80 ms) and how
  close it sits to the song's semitone grid (median cents off it).

Besides: the vocal's level against the mix and against the app's synth, its pitch, its brightness (2-8 kHz
against 0.3-2 kHz), how pitched the app's vocal lane is at all (YIN's best dip, continuous), how noise-like
(spectral flatness) and whether it is a tail (its level against its own peak over the last 1.5 s). Each as its median in dips and elsewhere, the chance a dip frame reads higher than a frame
without a dip (AUC, per song then averaged; 0.5 = no link), and our dip rate per quarter of the feature.
The app's lanes are not the truth either: where the app files a synth under vocals, "steady pitch" and "dip"
would go together for that reason alone, so the longest dips are listed with their readings for the ear.

--calib takes a vocal-lead check set (training.vocallead_set, e.g. C:/stems-runs/v12/vlead.pt) whose stems are
known: natural sung vocals, generated leads on their notes. It shows what the two readings give for a voice, for
a synth, and for a lead on the vocal's notes against one from another example.

    python tools/vocal_dips_why.py --ours C:/stems-listen/listen-stems-v11f --app D:/synthsplit/hardstyle-renders
        --calib C:/stems-runs/v12/vlead.pt --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ownstems import RATE, STEMS  # noqa: E402
from ownstems import melody  # noqa: E402
from compare_listen import app_files, safe  # noqa: E402
from lane_dips import HOP, power, smooth_db  # noqa: E402

FR = HOP / RATE                      # 23 ms, lane_dips' frame
NFFT = 8192                          # 5.4 Hz bins for the harmonic comb
DF = RATE / NFFT
COMB_LO, COMB_HI, HARMONICS, TOL_CENTS = 250.0, 5000.0, 8, 40.0
SPAN = 8                             # +-80 ms of 10 ms pitch frames
YIN_CENTRE = melody.WIN / 2 + 40     # where a YIN frame's window sits, in 16 kHz samples past its start

FEATURES = {  # name: (what it is, the unit)
    "double": ("app synth on the vocal's harmonics vs a semitone off", "log2"),
    "glide": ("vocal pitch movement", "cents/10ms"),
    "grid": ("vocal pitch off the semitone grid", "cents"),
    "pitch": ("vocal pitch", "MIDI"),
    "voc_vs_mix": ("app vocals vs the mix, 0.3-4 kHz", "dB"),
    "syn_vs_voc": ("app synth vs app vocals, 0.3-4 kHz", "dB"),
    "bright": ("vocal 2-8 kHz vs 0.3-2 kHz", "dB"),
    "aperiodic": ("app vocal's best YIN dip (low = one pitch)", ""),
    "flat": ("app vocal flatness 0.3-4 kHz (high = noise)", "dB"),
    "tail": ("app vocal vs its peak in the last 1.5 s", "dB"),
}
TAIL_FRAMES = int(round(1.5 / FR))


def mono(path: Path) -> np.ndarray:
    return sf.read(path, dtype="float32", always_2d=True)[0].mean(1)


def pitch_tracks(x: np.ndarray) -> dict[str, np.ndarray]:
    """Per 10 ms pitch frame: MIDI, voiced, |movement| to the next frame (cents) and |cents off the grid|, NaN
    where unvoiced; the grid is the line's own tuning (circular mean of its offsets)."""
    midi, voiced = melody.track(x)
    move = np.full(len(midi), np.nan)
    both = voiced[:-1] & voiced[1:]
    move[:-1][both] = np.abs(np.diff(midi))[both] * 100
    off = np.full(len(midi), np.nan)
    if voiced.any():
        frac = midi[voiced] - np.round(midi[voiced])
        c0 = np.angle(np.mean(np.exp(2j * np.pi * frac))) / (2 * np.pi)
        off[voiced] = np.abs(((midi[voiced] - c0 + 0.5) % 1.0) - 0.5) * 100
    return {"midi": np.where(voiced, midi, np.nan), "voiced": voiced, "move": move, "off": off}


def periodicity(x: np.ndarray) -> np.ndarray:
    """Per 10 ms frame (melody.track's framing): YIN's lowest normalised difference over 70-1000 Hz; near 0 for
    one clear pitch, toward 1 for noise, chords or several voices."""
    M = melody
    y = signal.resample_poly(np.asarray(x, dtype=np.float64), M.PITCH_RATE, RATE)
    tau_max, tau_min = int(M.PITCH_RATE / M.FMIN), int(M.PITCH_RATE / M.FMAX)
    length = M.WIN + tau_max
    count = max((len(y) - length) // M.HOP + 1, 0)
    nfft = 1 << int(np.ceil(np.log2(length + M.WIN)))
    taus = np.arange(tau_max + 1)
    out = np.empty(count)
    for s in range(0, count, 4000):
        e = min(count, s + 4000)
        fr = y[np.arange(length)[None, :] + M.HOP * np.arange(s, e)[:, None]]
        r = np.fft.irfft(np.conj(np.fft.rfft(fr[:, :M.WIN], nfft)) * np.fft.rfft(fr, nfft), nfft)[:, :tau_max + 1]
        sq = np.concatenate([np.zeros((e - s, 1)), np.cumsum(fr ** 2, axis=1)], axis=1)
        d = np.maximum(sq[:, M.WIN:M.WIN + 1] + sq[:, taus + M.WIN] - sq[:, taus] - 2 * r, 0.0)
        c = d[:, 1:] * taus[1:] / np.maximum(np.cumsum(d[:, 1:], axis=1), 1e-12)
        out[s:e] = c[:, tau_min - 1:].min(1)
    return out


def flatness_db(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Spectral flatness (geometric over arithmetic mean of the power) in lo..hi per lane_dips frame, dB."""
    f, _, z = signal.stft(x, RATE, nperseg=4096, noverlap=4096 - HOP, boundary=None, padded=False)
    p = np.abs(z[(f >= lo) & (f < hi)]) ** 2 + 1e-14
    return 10 * np.log10(np.exp(np.log(p).mean(0)) / p.mean(0))


def window_median(v: np.ndarray, centres: np.ndarray, min_count: int = 6) -> np.ndarray:
    """nanmedian of v over +-SPAN around each centre index (NaN with fewer than min_count values)."""
    pad = np.concatenate([np.full(SPAN, np.nan), v, np.full(SPAN, np.nan)])
    win = sliding_window_view(pad, 2 * SPAN + 1)
    c = np.clip(centres, 0, len(v) - 1)
    w = win[c]
    ok = np.isfinite(w).sum(1) >= min_count
    out = np.full(len(c), np.nan)
    if ok.any():
        out[ok] = np.nanmedian(w[ok], axis=1)
    out[(centres < 0) | (centres >= len(v))] = np.nan
    return out


def comb_power(x: np.ndarray, n_frames: int) -> np.ndarray:
    """|STFT|^2 at NFFT, frames centred where lane_dips' are (i * HOP + 2048), bins up to COMB_HI: (F, T)."""
    xp = np.concatenate([np.zeros(2048, np.float32), x, np.zeros(NFFT, np.float32)])
    f, _, z = signal.stft(xp, RATE, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    keep = f < COMB_HI + 200
    return (np.abs(z[keep, :n_frames]) ** 2).astype(np.float64)


def comb_share(pw: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """Share of pw's COMB_LO..COMB_HI power within TOL_CENTS of f0's first HARMONICS harmonics, per frame (NaN
    where f0 is NaN). pw: (F, T), f0: (T,) Hz."""
    F, T = pw.shape
    cs = np.vstack([np.zeros((1, T)), np.cumsum(pw, 0)])
    cols = np.arange(T)
    lo_bin, hi_bin = int(round(COMB_LO / DF)), min(int(round(COMB_HI / DF)), F)
    band = cs[hi_bin, cols] - cs[lo_bin, cols]
    good = np.isfinite(f0)
    f0 = np.where(good, f0, 100.0)
    h = np.arange(1, HARMONICS + 1)[:, None] * f0[None, :]
    inside = (h >= COMB_LO) & (h < COMB_HI)
    half = np.maximum(h * (2 ** (TOL_CENTS / 1200) - 1), DF)
    a = np.clip(np.floor((h - half) / DF), 0, F - 1).astype(int)
    b = np.clip(np.ceil((h + half) / DF) + 1, 0, F).astype(int)
    e = ((cs[b, cols[None, :]] - cs[a, cols[None, :]]) * inside).sum(0)
    out = e / np.maximum(band, 1e-20)
    out[~good] = np.nan
    return out


def doubling(pw: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """log2 of the comb share at the vocal's pitch over the mean of the combs a semitone up and down."""
    on = comb_share(pw, f0)
    off = 0.5 * (comb_share(pw, f0 * 2 ** (1 / 12)) + comb_share(pw, f0 * 2 ** (-1 / 12)))
    return np.log2((on + 1e-6) / (off + 1e-6))


def frame_features(voc: np.ndarray, syn: np.ndarray, mix: np.ndarray | None, m: int) -> dict[str, np.ndarray]:
    """Every FEATURES reading per lane_dips frame (m of them), from the vocal, synth and mix signals."""
    tr = pitch_tracks(voc)
    centres_s = (np.arange(m) * HOP + 2048) / RATE
    j = np.round((centres_s * melody.PITCH_RATE - YIN_CENTRE) / melody.HOP).astype(int)
    voiced_share = window_median(tr["voiced"].astype(float), j, min_count=1)  # median of 0/1 = majority
    feats = {
        "aperiodic": window_median(periodicity(voc), j),
        "voiced": voiced_share >= 0.5,
        "glide": window_median(tr["move"], j),
        "grid": window_median(tr["off"], j),
        "pitch": window_median(tr["midi"], j),
    }
    f0 = np.where(feats["voiced"], 440.0 * 2 ** ((feats["pitch"] - 69) / 12), np.nan)
    pw = comb_power(syn, m)
    if pw.shape[1] < m:
        pw = np.pad(pw, ((0, 0), (0, m - pw.shape[1])))
    feats["double"] = doubling(pw, f0)
    sv = smooth_db(power(syn, 300, 4000))[:m]
    vv = smooth_db(power(voc, 300, 4000))[:m]
    feats["syn_vs_voc"] = np.pad(sv - vv, (0, m - len(sv)), constant_values=np.nan)
    peak = sliding_window_view(np.concatenate([np.full(TAIL_FRAMES - 1, -np.inf), vv]), TAIL_FRAMES).max(1)
    feats["tail"] = np.pad(vv - peak, (0, m - len(vv)), constant_values=np.nan)
    fl = flatness_db(voc, 300, 4000)[:m]
    feats["flat"] = np.pad(fl, (0, m - len(fl)), constant_values=np.nan)
    feats["synth_on"] = np.pad(sv > np.percentile(sv, 90) - 20, (0, m - len(sv)))
    hi = smooth_db(power(voc, 2000, 8000))[:m]
    lo = smooth_db(power(voc, 300, 2000))[:m]
    feats["bright"] = np.pad(hi - lo, (0, m - len(hi)), constant_values=np.nan)
    if mix is not None:
        mv = smooth_db(power(mix, 300, 4000))[:m]
        feats["voc_vs_mix"] = np.pad(vv - mv, (0, m - len(mv)), constant_values=np.nan)
    return feats


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(a dip frame's value > a non-dip frame's), ties half (Mann-Whitney)."""
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 30 or len(neg) < 30:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def calibrate(path: Path) -> dict:
    import torch

    data = torch.load(path, map_location="cpu", weights_only=False)
    stems = data["stems"].numpy()  # (N, S, C, n)
    v_i, s_i = STEMS.index("vocals"), STEMS.index("synth")
    rows = {"voice": {"glide": [], "grid": []}, "lead": {"glide": [], "grid": []},
            "double_same": [], "double_other": []}
    n = len(stems)
    for k in range(n):
        voc, syn = stems[k, v_i].mean(0), stems[k, s_i].mean(0)
        other = stems[(k + 1) % n, s_i].mean(0)
        m = (len(voc) - 4096) // HOP + 1
        for who, x in (("voice", voc), ("lead", syn)):
            tr = pitch_tracks(x)
            if tr["voiced"].sum() > 50:
                rows[who]["glide"].append(float(np.nanmedian(tr["move"])))
                rows[who]["grid"].append(float(np.nanmedian(tr["off"])))
        f = frame_features(voc, syn, None, m)
        g = frame_features(voc, other, None, m)
        on = f["voiced"] & f["synth_on"]
        on_o = g["voiced"] & g["synth_on"]
        if on.sum() > 20:
            rows["double_same"].append(float(np.nanmedian(f["double"][on])))
        if on_o.sum() > 20:
            rows["double_other"].append(float(np.nanmedian(g["double"][on_o])))
    q = lambda v: [round(float(np.percentile(v, p)), 2) for p in (10, 50, 90)] if v else None  # noqa: E731
    out = {"examples": n,
           "voice_glide_p10_50_90": q(rows["voice"]["glide"]), "voice_grid_p10_50_90": q(rows["voice"]["grid"]),
           "lead_glide_p10_50_90": q(rows["lead"]["glide"]), "lead_grid_p10_50_90": q(rows["lead"]["grid"]),
           "double_lead_on_its_notes_p10_50_90": q(rows["double_same"]),
           "double_lead_from_another_example_p10_50_90": q(rows["double_other"])}
    print(f"calibration on {path} ({n} examples with known stems; per example medians, p10 / p50 / p90):")
    print(f"  sung vocal:   pitch movement {out['voice_glide_p10_50_90']} cents/10ms, off the grid {out['voice_grid_p10_50_90']} cents")
    print(f"  synth lead:   pitch movement {out['lead_glide_p10_50_90']} cents/10ms, off the grid {out['lead_grid_p10_50_90']} cents")
    print(f"  doubling reading, the lead on the vocal's notes: {out['double_lead_on_its_notes_p10_50_90']}; "
          f"a lead from another example: {out['double_lead_from_another_example_p10_50_90']}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", required=True, type=Path)
    ap.add_argument("--app", required=True, type=Path)
    ap.add_argument("--splitter", default="hs-last")
    ap.add_argument("--calib", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--voiced", type=float, default=melody.VOICED,
                    help="YIN's best dip under which a frame counts as pitched (melody.py's 0.25 is for clean catalog "
                         "vocals; produced, layered vocals sit higher)")
    args = ap.parse_args()
    melody.VOICED = args.voiced
    melody.THRESHOLD = max(melody.THRESHOLD, 0.6 * args.voiced)
    out: dict = {}
    if args.calib:
        out["calibration"] = calibrate(args.calib)
        print()
    songs = sorted(d for d in args.ours.iterdir() if (d / "mix.wav").exists())
    pooled: dict[str, list] = {k: [] for k in [*FEATURES, "voiced", "synth_on", "dip"]}
    per_song = []
    long_dips = []
    for d in songs:
        app = app_files(args.app / safe(d.name), args.splitter)
        a_voc, a_syn = mono(app["vocals"]), mono(app["synth"])
        mix, ours = mono(d / "mix.wav"), mono(d / "vocals.wav")
        a = smooth_db(power(a_voc, 300, 4000))
        o = smooth_db(power(ours, 300, 4000))
        m = min(len(a), len(o))
        a, o = a[:m], o[:m]
        act = a > np.percentile(a, 90) - 15
        diff = o - a
        diff -= np.median(diff[act])
        dip = act & (diff < -6)
        f = frame_features(a_voc, a_syn, mix, m)
        row = {"song": d.name, "dip_pct": round(float(dip.sum() / act.sum() * 100), 1),
               "voiced_in_dips_pct": round(float(f["voiced"][dip].mean() * 100), 0),
               "voiced_elsewhere_pct": round(float(f["voiced"][act & ~dip].mean() * 100), 0)}
        for k in FEATURES:
            sel = f["voiced"] if k in ("double", "glide", "grid", "pitch") else np.ones(m, bool)
            if k == "double":
                sel = sel & f["synth_on"]
            row[k] = {"dips": float(np.nanmedian(f[k][dip & sel])) if (dip & sel).any() else None,
                      "elsewhere": float(np.nanmedian(f[k][act & ~dip & sel])) if (act & ~dip & sel).any() else None,
                      "auc": auc(f[k][dip & sel], f[k][act & ~dip & sel])}
        per_song.append(row)
        for k in pooled:
            pooled[k].append((f[k] if k != "dip" else dip)[act])
        i = 0
        while i < m:  # dips of 1 s or more, gaps of up to two frames inside one (as lane_dips)
            if dip[i]:
                j = i
                while j < m and dip[j:j + 3].any():
                    j += 1
                if (j - i) * FR >= 1.0:
                    s = slice(i, j)
                    vo = f["voiced"][s]
                    long_dips.append({
                        "song": d.name, "at": round(i * FR, 1), "s": round((j - i) * FR, 1),
                        "voiced_pct": round(float(vo.mean() * 100)),
                        "double": float(np.nanmedian(f["double"][s][vo & f["synth_on"][s]])) if (vo & f["synth_on"][s]).any() else None,
                        "glide": float(np.nanmedian(f["glide"][s][vo])) if vo.any() else None,
                        "grid": float(np.nanmedian(f["grid"][s][vo])) if vo.any() else None,
                        "syn_vs_voc": float(np.nanmedian(f["syn_vs_voc"][s])),
                        "aperiodic": float(np.nanmedian(f["aperiodic"][s])), "flat": float(np.nanmedian(f["flat"][s]))})
                i = j
            else:
                i += 1
        print(f"  {d.name[:44]:44} dips {row['dip_pct']:5.1f} %  voiced {row['voiced_in_dips_pct']:3.0f} / "
              f"{row['voiced_elsewhere_pct']:3.0f} %  " + "  ".join(
                  f"{k} {row[k]['auc']:.2f}" for k in ("double", "glide", "grid", "aperiodic", "flat", "tail", "voc_vs_mix")),
              flush=True)
    P = {k: np.concatenate(v) for k, v in pooled.items()}
    dip = P["dip"]
    print(f"\n{len(songs)} songs, {int(dip.sum())} dip frames of {len(dip)} where the app's vocals play "
          f"({dip.mean() * 100:.1f} %); voiced: {P['voiced'][dip].mean() * 100:.0f} % of dip frames, "
          f"{P['voiced'][~dip].mean() * 100:.0f} % elsewhere")
    print(f"{'reading':44} {'dips':>8} {'elsewhere':>10} {'AUC songs':>10} {'pooled':>7}   our dip rate by quarter (low -> high)")
    summary = {}
    for k, (what, unit) in FEATURES.items():
        sel = P["voiced"] if k in ("double", "glide", "grid", "pitch") else np.ones(len(dip), bool)
        if k == "double":
            sel = sel & P["synth_on"]
        v = P[k]
        ok = sel & np.isfinite(v)
        aucs = [r[k]["auc"] for r in per_song if np.isfinite(r[k]["auc"])]
        edges = np.percentile(v[ok], [25, 50, 75])
        qrate = [float(dip[ok & (np.digitize(v, edges) == q)].mean() * 100) for q in range(4)]
        summary[k] = {"what": what, "unit": unit, "dips": float(np.median(v[ok & dip])),
                      "elsewhere": float(np.median(v[ok & ~dip])), "auc_songs": float(np.mean(aucs)) if aucs else None,
                      "auc_songs_n": len(aucs), "auc_pooled": auc(v[ok & dip], v[ok & ~dip]),
                      "quartile_edges": [float(e) for e in edges], "dip_rate_by_quartile_pct": qrate,
                      "frames": int(ok.sum())}
        s = summary[k]
        print(f"{what + ' (' + unit + ')':44} {s['dips']:8.2f} {s['elsewhere']:10.2f} {s['auc_songs'] or float('nan'):10.2f} "
              f"{s['auc_pooled']:7.2f}   " + " / ".join(f"{r:4.1f}" for r in qrate)
              + f"   (edges {', '.join(f'{e:.1f}' for e in edges)})")
    both = P["voiced"] & P["synth_on"] & np.isfinite(P["double"])
    for thr in (1.0, 2.0):
        dd = both & (P["double"] > thr)
        print(f"frames with the app's synth on the vocal's notes (reading > {thr:g}): {dd[dip].mean() * 100:.0f} % of dip "
              f"frames, {dd[~dip].mean() * 100:.0f} % elsewhere; our dip rate there {dip[dd].mean() * 100:.0f} %, "
              f"where the synth plays but not on them {dip[both & ~dd].mean() * 100:.0f} %")
    tail = ~P["voiced"] & (P["tail"] < -10)
    rest = ~P["voiced"] & ~tail
    out["kinds"] = {}
    for name, sel in (("pitched", P["voiced"]), ("a tail, > 10 dB under its peak", tail), ("unpitched sound", rest)):
        out["kinds"][name] = {"of_dips_pct": float(sel[dip].mean() * 100), "elsewhere_pct": float(sel[~dip].mean() * 100),
                              "dip_rate_pct": float(dip[sel].mean() * 100) if sel.any() else None}
        k = out["kinds"][name]
        print(f"{name:34}: {k['of_dips_pct']:4.0f} % of dip frames, {k['elsewhere_pct']:4.0f} % elsewhere; our dip rate "
              f"there {k['dip_rate_pct'] or 0:4.0f} %")
    long_dips.sort(key=lambda r: -r["s"])
    print("\nlongest vocal dips (for the ear; readings as above, None where the vocal is unpitched):")
    for r in long_dips[:15]:
        fmt = lambda x: "  -  " if x is None or not np.isfinite(x) else f"{x:5.1f}"  # noqa: E731
        print(f"  {r['s']:4.1f} s at {int(r['at'] // 60)}:{r['at'] % 60:04.1f}  {r['song'][:44]:44} voiced {r['voiced_pct']:3d} %"
              f"  double {fmt(r['double'])}  glide {fmt(r['glide'])}  grid {fmt(r['grid'])}  synth-vocal {fmt(r['syn_vs_voc'])} dB"
              f"  yin {r['aperiodic']:.2f}  flat {r['flat']:.0f} dB")
    out.update({"summary": summary, "songs": per_song, "long_dips": long_dips[:40]})
    if args.json:
        args.json.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
