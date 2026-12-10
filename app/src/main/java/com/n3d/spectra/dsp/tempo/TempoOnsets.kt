package com.n3d.spectra.dsp.tempo

import com.n3d.spectra.dsp.Fft
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.pow
import kotlin.math.sqrt

/** Receives each completed onset frame: [TempoOnsets.WIDTH] floats, valid only during the call. */
fun interface OnsetSink {
    fun onFrame(row: FloatArray)
}

/**
 * Step 1 of the tempo tracker: onsets. A port of the Swift `TempoOnsets`, itself a
 * port of `Onsets` in tools/tempo/tempo.py, which is the reference for everything
 * in this package (tempo is the one part of the engine whose reference is not
 * Kotlin; TempoTest checks these classes against results the Python wrote).
 *
 * A 46 ms Hann STFT every 10 ms (100 frames a second at any sample rate),
 * log-spaced bands (6 per octave, 30 Hz to 16 kHz), log-compressed, and each
 * band's rise over the previous frame, where the previous frame is first
 * max-filtered across neighbouring bands (SuperFlux), so vibrato and glides
 * don't count as new notes. The rises are summed into four groups — kick/bass,
 * low mids, high mids (snare crack), hats — and a fifth value is the frame's
 * level, the sum of its log bands, which the steady-beat gate compares the
 * rises with.
 *
 * Not thread safe; the analysis thread owns it. Allocation-free once built.
 */
class TempoOnsets(val sampleRate: Int) {
    val hop: Int = pyRound(sampleRate / FPS_TARGET)
    val fftSize: Int = ceilPow2(WINDOW_SECONDS * sampleRate)

    /** Frames a second: sampleRate / hop (100.227 at 22.05 kHz). */
    val fps: Double = sampleRate.toDouble() / hop

    /** Each band's centre in Hz (for tests). */
    val bandCentres: DoubleArray

    private val fft = Fft(fftSize)
    private val window: FloatArray
    private val scale: Float

    /** Bands as sparse rows: the first bin and the weights from there. */
    private val bandStart: IntArray
    private val bandWeights: Array<FloatArray>
    private val groupOf: IntArray

    private val buf = FloatArray(fftSize)
    private var fill: Int
    private val re = FloatArray(fftSize)
    private val im = FloatArray(fftSize)
    private val mag: FloatArray
    private var logb: FloatArray
    private var prev: FloatArray
    private var hasPrev = false
    private val row = FloatArray(WIDTH)

    init {
        // np.hanning(N + 1)[:-1]: the periodic Hann window
        window = FloatArray(fftSize) { k -> (0.5 - 0.5 * cos(2 * Math.PI * k / fftSize)).toFloat() }
        var ws = 0f
        for (w in window) ws += w
        scale = 2f / ws

        val sr = sampleRate.toDouble()
        val hi = minOf(F_HI, sr / 2 * 0.95)
        val bpo = BANDS_PER_OCTAVE.toDouble()
        val n = floor(ln(hi / F_LO) / ln(2.0) * bpo).toInt()
        val edges = DoubleArray(n + 2) { F_LO * 2.0.pow(it / bpo) }
        val bins = fftSize / 2 + 1
        val starts = ArrayList<Int>()
        val rows = ArrayList<FloatArray>()
        val centres = ArrayList<Double>()
        var lastPeak = -1
        val w = DoubleArray(bins)
        for (b in 0 until n) {
            val lo = edges[b]
            val c = edges[b + 1]
            val up = edges[b + 2]
            w.fill(0.0)
            for (k in 0 until bins) {
                val f = k * sr / fftSize
                if (f >= lo && f <= c) w[k] = (f - lo) / (c - lo)
                else if (f > c && f <= up) w[k] = (up - f) / (up - c)
            }
            var sum = 0.0
            for (v in w) sum += v
            if (sum == 0.0) {                       // narrower than a bin: the nearest bin
                w[pyRound(c * fftSize / sr)] = 1.0
                sum = 1.0
            }
            for (k in 0 until bins) w[k] /= sum
            var peak = 0
            for (k in 1 until bins) if (w[k] > w[peak]) peak = k
            if (rows.isNotEmpty() && peak == lastPeak && w[peak] == 1.0) continue   // the same single bin as below
            var first = -1
            var last = -1
            for (k in 0 until bins) if (w[k] != 0.0) { if (first < 0) first = k; last = k }
            if (first < 0) continue
            starts.add(first)
            rows.add(FloatArray(last - first + 1) { w[first + it].toFloat() })
            centres.add(c)
            lastPeak = peak
        }
        bandStart = starts.toIntArray()
        bandWeights = rows.toTypedArray()
        bandCentres = centres.toDoubleArray()
        groupOf = IntArray(bandCentres.size) { i -> GROUP_EDGES.count { it < bandCentres[i] } }

        fill = fftSize - hop
        mag = FloatArray(bins)
        logb = FloatArray(rows.size)
        prev = FloatArray(rows.size)
    }

    /** Feeds [length] samples from [offset]; calls [frame] with each completed frame's five values. */
    fun push(x: FloatArray, offset: Int, length: Int, frame: OnsetSink) {
        var i = 0
        while (i < length) {
            val take = minOf(fftSize - fill, length - i)
            System.arraycopy(x, offset + i, buf, fill, take)
            fill += take
            i += take
            if (fill == fftSize) {
                analyse()
                frame.onFrame(row)
                // keep the newest fftSize - hop samples
                System.arraycopy(buf, hop, buf, 0, fftSize - hop)
                fill = fftSize - hop
            }
        }
    }

    fun push(x: FloatArray, frame: OnsetSink) = push(x, 0, x.size, frame)

    private fun analyse() {
        for (k in 0 until fftSize) {
            re[k] = buf[k] * window[k]
            im[k] = 0f
        }
        fft.transform(re, im)
        for (k in mag.indices) mag[k] = sqrt(re[k] * re[k] + im[k] * im[k]) * scale
        val bands = bandWeights.size
        for (b in 0 until bands) {
            val s = bandStart[b]
            var e = 0f
            val w = bandWeights[b]
            for (j in w.indices) e += mag[s + j] * w[j]
            logb[b] = ln1p(LOG_GAIN * e)
        }
        if (!hasPrev) {
            System.arraycopy(logb, 0, prev, 0, bands)
            hasPrev = true
        }
        for (g in 0 until WIDTH) row[g] = 0f
        var level = 0f
        for (b in 0 until bands) {
            var pm = prev[b]
            if (b > 0) pm = maxOf(pm, prev[b - 1])
            if (b + 1 < bands) pm = maxOf(pm, prev[b + 1])
            row[groupOf[b]] += maxOf(0f, logb[b] - pm)
            level += logb[b]
        }
        row[4] = level
        val t = prev; prev = logb; logb = t
    }

    companion object {
        const val FPS_TARGET = 100.0
        const val WINDOW_SECONDS = 0.046
        const val BANDS_PER_OCTAVE = 6
        const val F_LO = 30.0
        const val F_HI = 16000.0

        /** kick/bass | low mids | high mids | hats */
        val GROUP_EDGES = doubleArrayOf(150.0, 800.0, 4000.0)
        const val LOG_GAIN = 1000f

        /** Values per frame: the four groups' rises, then the level. */
        const val WIDTH = 5
    }
}

/**
 * Python's round(): halves go to the even neighbour. The reference uses it for
 * every seconds-to-frames conversion, so the ports must too.
 */
internal fun pyRound(x: Double): Int = Math.rint(x).toInt()

/** The smallest power of two at or above [x] (the reference's `1 << ceil(log2(x))`, without log2's rounding). */
internal fun ceilPow2(x: Double): Int {
    var p = 1
    while (p < x) p = p shl 1
    return p
}
