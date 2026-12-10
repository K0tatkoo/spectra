package com.n3d.spectra.dsp.tempo

import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max

/** Onset rows of a whole signal ([TempoOnsets.WIDTH] floats a frame, row-major) and their frame rate. */
class OnsetRows(val rows: FloatArray, val fps: Double)

/**
 * File mode: the whole song read ahead of the playhead — its tempo, the tempo
 * over time, and every beat. `song_tempo`, `tempo_curve`, `track_beats` and
 * `analyse_song` in tools/tempo/tempo.py.
 *
 * A two-minute song takes well under a second (onsets are most of it).
 */
class SongTempo(
    /** The whole song's tempo (DJ count) and the other count. */
    val tempo: TempoEstimate,
    /** The tempo over time: a value a second, at the window centres. */
    val curveSeconds: DoubleArray,
    val curveBpm: DoubleArray,
    val curveConfidence: DoubleArray,
    /** Every beat, in seconds from the start. */
    val beatSeconds: DoubleArray,
) {
    companion object {
        /** Onsets for a whole mono signal. */
        fun onsets(x: FloatArray, sampleRate: Int, length: Int = x.size): OnsetRows {
            val o = TempoOnsets(sampleRate)
            val rows = FloatArray((length / o.hop) * TempoOnsets.WIDTH)
            var n = 0
            o.push(x, 0, length) { row ->
                System.arraycopy(row, 0, rows, n, TempoOnsets.WIDTH)
                n += TempoOnsets.WIDTH
            }
            return OnsetRows(if (n == rows.size) rows else rows.copyOf(n), o.fps)
        }

        /** Reads a whole song (decoded mono samples). */
        fun analyse(x: FloatArray, sampleRate: Int, params: TempoParams = TempoParams()): SongTempo {
            val o = onsets(x, sampleRate)
            return analyse(o.rows, o.fps, params)
        }

        /** Reads a whole song from its onset rows. */
        fun analyse(env: FloatArray, fps: Double, p: TempoParams = TempoParams()): SongTempo {
            val width = TempoOnsets.WIDTH
            val n = env.size / width
            val math = TempoMath(p, fps)
            val win = pyRound(p.windowSeconds * fps)
            val hop = pyRound(fps)

            // the tempo: the autocorrelation averaged over a window every second
            // (the comb is linear, so this equals averaging the tempograms)
            val r: DoubleArray
            if (n <= win) {
                r = math.acf(env, 0, n)
            } else {
                r = DoubleArray(win)
                val a = DoubleArray(win)
                var count = 0
                var s = 0
                while (s <= n - win) {
                    math.acf(env, s, win, a)
                    for (i in 0 until win) r[i] += a[i]
                    count += 1
                    s += hop
                }
                for (i in 0 until win) r[i] /= count
            }
            val est = math.choose(math.combScores(r), tempoActivity(env, 0, n))

            // the tempo over time
            val curve = tempoCurve(env, n, fps, math, win, hop)
            val bpm = curve.bpm
            for (i in bpm.indices) {               // keep the curve at the song's count
                if (bpm[i] > est.bpm * 1.41) bpm[i] *= 0.5 else if (bpm[i] < est.bpm / 1.41) bpm[i] *= 2.0
            }

            // the beats, a local period at every frame
            val period = DoubleArray(n) { 60 * fps / est.bpm }
            if (curve.seconds.size > 1) {
                for (t in 0 until n) period[t] = 60 * fps / interp(t / fps, curve.seconds, bpm)
            }
            val o = tempoBeatCurve(env, 0, n, fps)
            val frames = trackBeats(o, period)
            return SongTempo(est, curve.seconds, bpm, curve.confidence, DoubleArray(frames.size) { frames[it] / fps })
        }

        internal class Curve(val seconds: DoubleArray, val bpm: DoubleArray, val confidence: DoubleArray)

        /**
         * A tempogram every second, then the path through them (Viterbi) that best
         * follows each window's peaks while paying [stepCost] per octave of drift
         * and [jumpCost] for a sudden change (a DJ transition, a new section).
         */
        internal fun tempoCurve(
            env: FloatArray, n: Int, fps: Double, math: TempoMath, win: Int, hop: Int,
            stepCost: Double = 30.0, jumpCost: Double = 4.0, band: Double = 0.05,
        ): Curve {
            val gridSize = Tempo.GRID.size
            val starts = ArrayList<Int>()
            var s0 = 0
            while (s0 < max(1, n - win + 1)) { starts.add(s0); s0 += hop }
            val pr = DoubleArray(gridSize) { ln(math.prior[it] + 1e-6) }
            val windows = starts.size
            val scores = ArrayList<DoubleArray>(windows)
            val conf = DoubleArray(windows)
            for ((w, s) in starts.withIndex()) {
                val rows = minOf(win, n - s)
                val sc = math.combScores(math.acf(env, s, rows))
                scores.add(sc)
                conf[w] = sc.max() - median(sc)
            }
            val e = Array(windows) { w ->
                val sc = scores[w]
                val m = max(1e-9, sc.max())
                DoubleArray(gridSize) { ln(max(sc[it] / m, 1e-3)) + pr[it] }
            }
            val b = pyRound(ln1p(band) / Tempo.GRID_STEP)
            val perStep = stepCost * Tempo.GRID_STEP / ln(2.0)
            val v = e[0].copyOf()
            val back = Array(windows) { IntArray(gridSize) }
            val best = DoubleArray(gridSize)
            val arg = IntArray(gridSize)
            for (w in 1 until max(1, windows)) {
                java.util.Arrays.fill(best, Double.NEGATIVE_INFINITY)
                java.util.Arrays.fill(arg, 0)
                for (d in -b..b) {                      // np.roll(V, d): src[i] = V[i - d]
                    val cost = perStep * abs(d)
                    for (i in 0 until gridSize) {
                        val j = i - d
                        if (j < 0 || j >= gridSize) continue
                        val src = v[j] - cost
                        if (src > best[i]) { best[i] = src; arg[i] = j }
                    }
                }
                var jmax = 0
                for (j in 1 until gridSize) if (v[j] > v[jmax]) jmax = j
                val jump = v[jmax] - jumpCost
                for (i in 0 until gridSize) if (jump > best[i]) { best[i] = jump; arg[i] = jmax }
                for (i in 0 until gridSize) v[i] = best[i] + e[w][i]
                System.arraycopy(arg, 0, back[w], 0, gridSize)
            }
            val path = IntArray(windows)
            var last = 0
            for (j in 1 until gridSize) if (v[j] > v[last]) last = j
            path[windows - 1] = last
            for (w in windows - 1 downTo 1) path[w - 1] = back[w][path[w]]
            val secs = DoubleArray(windows) { (starts[it].toDouble() + win.toDouble() / 2) / fps }
            val bpm = DoubleArray(windows) { math.refine(scores[it], path[it]) }
            return Curve(secs, bpm, conf)
        }

        /**
         * Beat frames by dynamic programming (Ellis 2007): each frame's best chain
         * of beats, where a beat's predecessor should sit one local period back.
         */
        internal fun trackBeats(o: DoubleArray, period: DoubleArray, tightness: Double = 100.0): IntArray {
            val n = o.size
            if (n == 0) return IntArray(0)
            val score = o.copyOf()
            val back = IntArray(n) { -1 }
            for (t in 0 until n) {
                val p = period[t]
                val lo = pyRound(t - 2 * p)
                val hi = pyRound(t - p / 2)
                if (hi <= 0) continue
                var bestV = Double.NEGATIVE_INFINITY
                var bestTau = -1
                for (tau in max(0, lo) until hi) {
                    val l = ln((t - tau) / p)
                    val v = score[tau] - tightness * l * l
                    if (v > bestV) { bestV = v; bestTau = tau }
                }
                score[t] = o[t] + bestV
                back[t] = bestTau
            }
            val p = period[n - 1]
            var t = max(0, n - pyRound(p))
            for (k in max(0, n - pyRound(p)) until n) if (score[k] > score[t]) t = k
            val beats = ArrayList<Int>()
            while (t >= 0) {
                beats.add(t)
                t = back[t]
            }
            beats.reverse()
            return beats.toIntArray()
        }
    }
}

/** np.interp: linear, held at the ends. */
internal fun interp(x: Double, xs: DoubleArray, ys: DoubleArray): Double {
    if (x <= xs[0]) return ys[0]
    if (x >= xs[xs.size - 1]) return ys[ys.size - 1]
    var lo = 0
    var hi = xs.size - 1
    while (hi - lo > 1) {
        val mid = (lo + hi) / 2
        if (xs[mid] <= x) lo = mid else hi = mid
    }
    val f = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + f * (ys[hi] - ys[lo])
}
