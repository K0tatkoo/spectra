package com.n3d.spectra.dsp.tempo

import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.log2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Steps 2–4 of the tempo tracker, shared by live mode ([TempoTracker]) and file
 * mode ([SongTempo]). A port of tools/tempo/tempo.py; its README has the
 * method and what it measured (GiantSteps 87 % right count / 95 % right up to
 * an octave, GTZAN 72 / 92, Ballroom 75 / 95).
 *
 * 2. Periodicity: each onset group over the newest 8 s is high-passed (0.5 s),
 *    Hann-windowed and autocorrelated; the four normalised autocorrelations
 *    are averaged, so a song whose pulse is all in the hats counts as much as
 *    one whose pulse is all in the kick.
 * 3. Tempo: every tempo on a 0.2 % log grid from 40 to 250 BPM is scored by the
 *    autocorrelation at 1–6 beats plus half a beat — a pulse train, which
 *    dotted and triplet periods fail at the half beat.
 * 4. The count: half and double time score alike, so which one to show is a
 *    convention. Spectra shows the DJ one (drum & bass 174, dubstep 140,
 *    hip-hop 90): a preference for 76–178 BPM, falling off outside. The other
 *    count is offered beside it.
 */
object Tempo {
    const val BPM_LO = 40.0
    const val BPM_HI = 250.0
    const val GRID_STEP = 0.002

    /** Below this confidence: "no steady beat" (right under half the time there). */
    const val NO_BEAT_CONFIDENCE = 0.03

    /** At or above: a confident reading (right ~95 % of the time). */
    const val GOOD_CONFIDENCE = 0.08

    /** Rises per unit of level below which there is nothing to beat (a held chord sits near 0.001). */
    const val MIN_ACTIVITY = 0.003

    /** The log grid of tempos, 917 of them. */
    @JvmField
    val GRID: DoubleArray = DoubleArray(floor(ln(BPM_HI / BPM_LO) / GRID_STEP).toInt() + 1) {
        BPM_LO * exp(GRID_STEP * it)
    }

    fun gridIndex(bpm: Double): Int = pyRound(ln(bpm / BPM_LO) / GRID_STEP)
}

/**
 * Tuning of the tempo tracker. Copy before changing if one instance is shared;
 * the arrays are shared by [copy] (a shallow copy), replace them rather than edit them.
 */
@Suppress("ArrayInDataClass")
data class TempoParams(
    var windowSeconds: Double = 8.0,
    var highpassSeconds: Double = 0.5,
    /** Weight of the autocorrelation at 1, 2, … beats. */
    var comb: DoubleArray = doubleArrayOf(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    var groupWeights: DoubleArray = doubleArrayOf(1.0, 1.0, 1.0, 1.0),
    /** The DJ count's preferred range, BPM. */
    var plateauLo: Double = 76.0,
    var plateauHi: Double = 178.0,
    /** Gaussian fall-off outside it, in octaves. */
    var falloffOctaves: Double = 0.18,
    /** Weight of the autocorrelation at half a beat. */
    var subBeat: Double = 1.0,
    // live mode
    var updateSeconds: Double = 0.5,
    var smoothSeconds: Double = 4.0,
    /** Bonus for staying near the tempo on screen, within [holdWidth] of it. */
    var hold: Double = 0.15,
    var holdWidth: Double = 0.03,
    var clockSeconds: Double = 0.1,
    var clockLookSeconds: Double = 6.0,
    var clockPull: Double = 0.5,
)

/** One reading: the tempo, the other count (half or double), and how sure. */
data class TempoEstimate(
    val bpm: Double,
    val other: Double,
    /** The tempogram's peak over its median. */
    val confidence: Double,
    /** Rises per unit of level over the window. */
    val activity: Double,
) {
    val steady: Boolean get() = confidence >= Tempo.NO_BEAT_CONFIDENCE && activity >= Tempo.MIN_ACTIVITY
    val confident: Boolean get() = steady && confidence >= Tempo.GOOD_CONFIDENCE
}

/**
 * The maths, on onset rows of [TempoOnsets.WIDTH] floats. Keeps its scratch
 * buffers between calls, so the live path allocates nothing once its windows
 * have reached full length. Not thread safe.
 */
internal class TempoMath(val p: TempoParams, val fps: Double) {
    val prior: DoubleArray

    private val ffts = HashMap<Int, DoubleFft>()
    private var re = DoubleArray(0)
    private var im = DoubleArray(0)
    private var e = DoubleArray(0)
    private var avg = DoubleArray(0)
    private var hann = DoubleArray(0)
    private var hannN = -1
    private val medianScratch = DoubleArray(Tempo.GRID.size)

    init {
        val lo = log2(p.plateauLo)
        val hi = log2(p.plateauHi)
        prior = DoubleArray(Tempo.GRID.size) { j ->
            val lg = log2(Tempo.GRID[j])
            val d = max(0.0, max(lo - lg, lg - hi))
            exp(-0.5 * (d / p.falloffOctaves) * (d / p.falloffOctaves))
        }
    }

    /**
     * The average normalised autocorrelation of the groups' onset curves, into
     * `out[0 until n]`. [env] is rows × width, row-major; uses [n] rows from [from].
     */
    fun acf(env: FloatArray, from: Int, n: Int, out: DoubleArray) {
        val nfft = ceilPow2(2.0 * n)
        val fft = ffts.getOrPut(nfft) { DoubleFft(nfft) }
        if (re.size != nfft) {
            re = DoubleArray(nfft)
            im = DoubleArray(nfft)
        }
        if (e.size < n) {
            e = DoubleArray(n)
            avg = DoubleArray(n)
        }
        if (hannN != n) {
            // np.hanning(n + 2)[1:-1]
            hann = DoubleArray(n) { t -> 0.5 - 0.5 * cos(2 * Math.PI * (t + 1) / (n + 1)) }
            hannN = n
        }
        java.util.Arrays.fill(out, 0, n, 0.0)
        var wsum = 0.0
        val hp = pyRound(p.highpassSeconds * fps)
        val width = TempoOnsets.WIDTH
        for (g in 0 until 4) {
            val gw = p.groupWeights[g]
            if (gw == 0.0) continue
            for (t in 0 until n) e[t] = env[(from + t) * width + g].toDouble()
            movingAverage(e, n, hp, avg)
            for (t in 0 until n) {
                re[t] = (e[t] - avg[t]) * hann[t]
                im[t] = 0.0
            }
            for (t in n until nfft) { re[t] = 0.0; im[t] = 0.0 }
            fft.transform(re, im)
            for (k in 0 until nfft) {
                re[k] = re[k] * re[k] + im[k] * im[k]
                im[k] = 0.0
            }
            fft.transform(re, im)       // the power spectrum is even, so forward = inverse × N
            val r0 = re[0]
            if (r0 <= 1e-12 * nfft) continue
            for (t in 0 until n) out[t] += gw * re[t] / r0
            wsum += gw
        }
        if (wsum > 0) for (t in 0 until n) out[t] /= wsum
    }

    /** [acf] into a new array of [n]. */
    fun acf(env: FloatArray, from: Int, n: Int): DoubleArray = DoubleArray(n).also { acf(env, from, n, it) }

    private fun at(r: DoubleArray, n: Int, lag: Double): Double {
        if (!(lag < (n - 1).toDouble())) return 0.0
        val i = floor(lag).toInt()
        val f = lag - i
        return r[i] * (1 - f) + r[i + 1] * f
    }

    /** The pulse-train score of every tempo on the grid, from `r[0 until n]`, into [out] (grid-sized). */
    fun combScores(r: DoubleArray, n: Int, out: DoubleArray) {
        val g = Tempo.GRID
        val comb = p.comb
        for (j in g.indices) {
            val beat = 60.0 * fps / g[j]
            var v = 0.0
            for (k in comb.indices) {
                val a = comb[k]
                if (a != 0.0) v += a * at(r, n, (k + 1) * beat)
            }
            if (p.subBeat != 0.0) v += p.subBeat * at(r, n, 0.5 * beat)
            out[j] = v
        }
        var norm = 0.0
        for (a in comb) norm += a
        norm += p.subBeat
        for (j in g.indices) out[j] /= norm
    }

    fun combScores(r: DoubleArray): DoubleArray = DoubleArray(Tempo.GRID.size).also { combScores(r, r.size, it) }

    /** The estimate at grid index [i] of [scores]: refined tempo, the other count, confidence. */
    fun estimate(scores: DoubleArray, i: Int, activity: Double): TempoEstimate {
        val g = Tempo.GRID
        val bpm = refine(scores, i)
        var haveBest = false
        var bestScore = 0.0
        var bestBpm = 0.0
        for (which in 0..1) {
            val t = bpm * (if (which == 0) 0.5 else 2.0)
            if (t >= Tempo.BPM_LO && t <= Tempo.BPM_HI) {
                val j = Tempo.gridIndex(t)
                val lo = max(0, j - 3)
                val hi = min(g.size, j + 4)
                var jj = lo
                for (k in lo until hi) if (scores[k] > scores[jj]) jj = k
                val cs = scores[jj]
                val cb = refine(scores, jj)
                if (!haveBest || cs > bestScore || (cs == bestScore && cb > bestBpm)) {
                    haveBest = true; bestScore = cs; bestBpm = cb
                }
            }
        }
        System.arraycopy(scores, 0, medianScratch, 0, g.size)
        return TempoEstimate(bpm, if (haveBest) bestBpm else bpm, scores[i] - medianInPlace(medianScratch, g.size), activity)
    }

    /** The best tempo with the DJ preference. */
    fun choose(scores: DoubleArray, activity: Double): TempoEstimate {
        var i = 0
        var best = Double.NEGATIVE_INFINITY
        for (j in scores.indices) {
            val v = max(scores[j], 0.0) * prior[j]
            if (v > best) { best = v; i = j }
        }
        return estimate(scores, i, activity)
    }

    fun refine(s: DoubleArray, i: Int): Double {
        val g = Tempo.GRID
        if (i > 0 && i < s.size - 1) {
            val a = s[i - 1]
            val b = s[i]
            val c = s[i + 1]
            val den = a - 2 * b + c
            if (den < 0) return g[i] * exp(Tempo.GRID_STEP * 0.5 * (a - c) / den)
        }
        return g[i]
    }
}

// shared helpers

/** The rises per unit of level over rows [[from], from + n): near zero for a held chord. */
internal fun tempoActivity(env: FloatArray, from: Int, n: Int): Double {
    var rise = 0.0
    var level = 0.0
    val w = TempoOnsets.WIDTH
    for (t in from until from + n) {
        var r = 0f
        for (g in 0 until 4) r += env[t * w + g]
        rise += r.toDouble()
        level += env[t * w + 4].toDouble()
    }
    return (rise / n) / max(1e-9, level / n)
}

/**
 * One onset curve for placing beats: the four groups, each scaled to unit
 * spread, summed, high-passed over half a second, rectified and scaled. Writes
 * `o[0 until n]`; [tmp] is scratch of at least [n].
 */
internal fun tempoBeatCurve(
    env: FloatArray, from: Int, n: Int, fps: Double, o: DoubleArray, tmp: DoubleArray,
    weights: DoubleArray = doubleArrayOf(1.0, 1.0, 1.0, 1.0),
) {
    val w = TempoOnsets.WIDTH
    java.util.Arrays.fill(o, 0, n, 0.0)
    for (g in 0 until 4) {
        var mean = 0.0
        for (t in 0 until n) mean += env[(from + t) * w + g].toDouble()
        mean /= n
        var v = 0.0
        for (t in 0 until n) {
            val d = env[(from + t) * w + g].toDouble() - mean
            v += d * d
        }
        val sd = max(1e-9, sqrt(v / n))
        for (t in 0 until n) o[t] += weights[g] * env[(from + t) * w + g].toDouble() / sd
    }
    movingAverage(o, n, pyRound(0.5 * fps), tmp)
    for (t in 0 until n) o[t] = max(0.0, o[t] - tmp[t])
    var mean = 0.0
    for (t in 0 until n) mean += o[t]
    mean /= n
    var v2 = 0.0
    for (t in 0 until n) v2 += (o[t] - mean) * (o[t] - mean)
    val sd = max(1e-9, sqrt(v2 / n))
    for (t in 0 until n) o[t] = o[t] / sd
}

/** [tempoBeatCurve] into a new array of [n]. */
internal fun tempoBeatCurve(env: FloatArray, from: Int, n: Int, fps: Double): DoubleArray {
    val o = DoubleArray(n)
    tempoBeatCurve(env, from, n, fps, o, DoubleArray(n))
    return o
}

/**
 * A centred moving average over [n] values with the ends held (the reference's
 * `_movavg`: np.pad(mode="edge") then a box filter): `x[0 until count]` into
 * `out[0 until count]`.
 */
internal fun movingAverage(x: DoubleArray, count: Int, n: Int, out: DoubleArray) {
    if (count == 0) return
    if (n <= 1) {
        System.arraycopy(x, 0, out, 0, count)
        return
    }
    val left = n / 2
    fun at(i: Int): Double = x[min(max(i, 0), count - 1)]
    var sum = 0.0
    for (j in 0 until n) sum += at(j - left)
    out[0] = sum / n
    for (i in 1 until count) {
        sum += at(i - left + n - 1) - at(i - left - 1)
        out[i] = sum / n
    }
}

/** The median of `x[0 until n]`, sorting it in place. */
internal fun medianInPlace(x: DoubleArray, n: Int): Double {
    if (n == 0) return 0.0
    java.util.Arrays.sort(x, 0, n)
    return if (n % 2 == 1) x[n / 2] else 0.5 * (x[n / 2 - 1] + x[n / 2])
}

internal fun median(x: DoubleArray): Double = medianInPlace(x.copyOf(), x.size)
