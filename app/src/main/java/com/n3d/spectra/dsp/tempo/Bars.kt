package com.n3d.spectra.dsp.tempo

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/** Kick and snare strength on a beat. */
data class OnsetStrength(val kick: Double, val snare: Double)

/**
 * Beats per bar and where beat 1 falls: a port of tools/tempo/bars.py, which
 * has the measurements (README there).
 *
 * Each beat gets a few numbers from the sound between it and the next beat:
 * how much the spectrum, the pitch content (chroma) and the bass note change
 * going into it — sections, chords and bass lines change at the start of a bar
 * — and how strong the kick is on it. Beats per bar: the beat-by-beat spectra
 * repeat every bar, so whether they look more alike 3 beats apart or 4 apart.
 * Beat 1: of the 3 or 4 places in the bar, the one where those numbers stand
 * out most.
 *
 * Measured on GTZAN and Ballroom with Spectra's own beats: 3 or 4 right 91 % /
 * 82 % of the time; beat 1 right about half the time where Spectra counts the
 * song as its labels do — signal maths can't do much better, so the listener
 * can set the 1 by hand ([LiveBars.setOne]).
 */
object Bars {
    const val SPEC_LO = 40.0
    const val SPEC_HI = 8000.0
    const val SPEC_PER_OCTAVE = 3
    const val CHROMA_LO = 55.0
    const val CHROMA_HI = 1760.0
    const val BASS_HI = 220.0
    val SPEC_BANDS: Int = floor(ln(SPEC_HI / SPEC_LO) / ln(2.0) * SPEC_PER_OCTAVE).toInt()

    /**
     * Kick and snare strength on a beat: the onset groups' peaks within 30 ms of
     * [frame]. [rows] holds [rowCount] onset rows ([TempoOnsets.WIDTH] floats
     * each), the first of them stream frame [start].
     */
    fun onsetAt(rows: FloatArray, rowCount: Int, frame: Int, start: Int = 0): OnsetStrength {
        val w = TempoOnsets.WIDTH
        val lo = max(0, frame - start - 3)
        val hi = min(rowCount, frame - start + 4)
        if (hi <= lo) return OnsetStrength(0.0, 0.0)
        var k = Float.NEGATIVE_INFINITY
        var s = Float.NEGATIVE_INFINITY
        for (r in lo until hi) {
            k = max(k, rows[r * w])
            s = max(s, rows[r * w + 2])
        }
        return OnsetStrength(k.toDouble(), s.toDouble())
    }

    fun onsetAt(rows: FloatArray, frame: Int, start: Int = 0): OnsetStrength =
        onsetAt(rows, rows.size / TempoOnsets.WIDTH, frame, start)
}

data class BarParams(
    /** Weights of the cues for beat 1. */
    var wSpec: Double = 0.5,
    var wChroma: Double = 0.5,
    var wBass: Double = 1.0,
    var wKick: Double = 0.5,
    /** Snares sit on 2 and 4 in pop, not in ballroom; measured best at 0. */
    var wSnare: Double = 0.0,
    /** How much more alike 3 beats apart than 4 apart before calling it 3. */
    var threeBias: Double = 0.15,
    // live
    var windowBeats: Int = 32,
    var minBeats: Int = 12,
    /** Beats a new answer must hold before it is shown. */
    var switchAfter: Int = 4,
)

/** One beat's sound: log band spectrum, chroma, and the bass's chroma. */
class BeatSpectrum(val spec: DoubleArray, val chroma: DoubleArray, val bass: DoubleArray) {
    companion object {
        fun zero() = BeatSpectrum(DoubleArray(Bars.SPEC_BANDS), DoubleArray(12), DoubleArray(12))
    }
}

data class BarReading(
    /** Beats per bar, 3 or 4. */
    val perBar: Int,
    /** Index (among the beats judged) of a beat that is beat 1. */
    val first: Int,
    val sim3: Double,
    val sim4: Double,
    /** How clearly beat 1 stood out. */
    val strength: Double,
)

/** Where a bar starts: beat k is a 1 when `k % perBar == phase`. */
data class BarPosition(val perBar: Int, val phase: Int)

/** The spectra of beat-long stretches of sound. Not thread safe. */
class BeatSpectra(val sampleRate: Int) {
    private val ffts = HashMap<Int, DoubleFft>()
    private var re = DoubleArray(0)
    private var im = DoubleArray(0)
    private val edges: DoubleArray

    init {
        val nb = Bars.SPEC_BANDS
        edges = DoubleArray(nb + 1) { Bars.SPEC_LO * 2.0.pow(it.toDouble() / Bars.SPEC_PER_OCTAVE) }
    }

    /** The spectra of [length] samples of [seg] from [offset], one beat of sound (`beat_spectra` for one interval). */
    fun analyse(seg: FloatArray, offset: Int = 0, length: Int = seg.size - offset): BeatSpectrum {
        val out = BeatSpectrum.zero()
        val len = length
        if (len < 64) return out
        val nfft = ceilPow2(len.toDouble())
        val fft = ffts.getOrPut(nfft) { DoubleFft(nfft) }
        if (re.size != nfft) {
            re = DoubleArray(nfft)
            im = DoubleArray(nfft)
        }
        for (k in 0 until len) {
            // np.hanning(L): the symmetric Hann window
            val w = if (len > 1) 0.5 - 0.5 * cos(2 * Math.PI * k / (len - 1)) else 1.0
            re[k] = seg[offset + k].toDouble() * w
            im[k] = 0.0
        }
        for (k in len until nfft) { re[k] = 0.0; im[k] = 0.0 }
        fft.transform(re, im)
        val nb = Bars.SPEC_BANDS
        val power = DoubleArray(nb)
        val count = IntArray(nb)
        val scale = 2.0 / len
        val sr = sampleRate.toDouble()
        for (k in 0..nfft / 2) {
            val m = sqrt(re[k] * re[k] + im[k] * im[k]) * scale
            val p = m * m
            val f = k * sr / nfft
            // the band whose lower edge is the last at or below f
            var lo = 0
            var hi = edges.size
            while (lo < hi) {
                val mid = (lo + hi) / 2
                if (edges[mid] <= f) lo = mid + 1 else hi = mid
            }
            val band = lo - 1
            if (band >= 0 && band < nb) {
                power[band] += p
                count[band] += 1
            }
            if (f >= Bars.CHROMA_LO && f <= Bars.CHROMA_HI) {
                val pc = ((Math.rint(12 * ln(f / 440) / ln(2.0)).toInt() + 9) % 12 + 12) % 12   // 0 = C
                out.chroma[pc] += p
                if (f <= Bars.BASS_HI) out.bass[pc] += p
            }
        }
        for (b in 0 until nb) out.spec[b] = ln1p(1e4 * power[b] / max(1, count[b]))
        var cs = 0.0
        for (v in out.chroma) cs += v
        if (cs > 0) for (i in 0 until 12) out.chroma[i] /= cs
        var bs = 0.0
        for (v in out.bass) bs += v
        if (bs > 0) for (i in 0 until 12) out.bass[i] /= bs
        return out
    }
}

/** The judgement over a run of consecutive beats. */
object BarFinder {
    fun find(
        beats: List<BeatSpectrum>, kick: DoubleArray, snare: DoubleArray,
        params: BarParams = BarParams(), perBar: Int? = null,
    ): BarReading {
        val p = params
        val n = kick.size
        val bands = Bars.SPEC_BANDS
        val dspec = DoubleArray(n)
        for (i in 1 until max(1, n)) {
            var s = 0.0
            for (b in 0 until bands) s += abs(beats[i].spec[b] - beats[i - 1].spec[b])
            dspec[i] = s / bands
        }
        if (n > 1) {
            var t = 0.0
            for (i in 1 until n) t += dspec[i]
            dspec[0] = t / (n - 1)
        }
        val dchroma = cosChange(beats.map { it.chroma })
        val dbass = cosChange(beats.map { it.bass })
        val zs = z(dspec)
        val zc = z(dchroma)
        val zb = z(dbass)
        val zk = z(kick)
        val zn = z(snare)
        val c = DoubleArray(n) { i ->
            p.wSpec * zs[i] + p.wChroma * zc[i] + p.wBass * zb[i] + p.wKick * zk[i] + p.wSnare * zn[i]
        }
        val spec = beats.map { it.spec }
        val s3 = similarity(spec, 3)
        val s4 = similarity(spec, 4)
        val m = perBar ?: (if (s3 > s4 + p.threeBias) 3 else 4)
        val means = DoubleArray(m)
        var best = -1e9
        var first = 0
        for (ph in 0 until m) {
            var sum = 0.0
            var cnt = 0
            var i = ph
            while (i < n) { sum += c[i]; cnt += 1; i += m }
            val v = if (cnt > 0) sum / cnt else 0.0
            means[ph] = v
            if (v > best) { best = v; first = ph }
        }
        var others = 0.0
        for (ph in 0 until m) if (ph != first) others += means[ph]
        val strength = best - (if (m == 1) 0.0 else others / (m - 1))
        return BarReading(m, first, s3, s4, strength)
    }

    /** How alike the beat spectra are [lag] beats apart (mean cosine, centred). */
    internal fun similarity(spec: List<DoubleArray>, lag: Int): Double {
        val n = spec.size
        if (n <= lag + 2) return 0.0
        val nb = spec[0].size
        val mean = DoubleArray(nb)
        for (row in spec) for (b in 0 until nb) mean[b] += row[b]
        for (b in 0 until nb) mean[b] /= n
        var sum = 0.0
        var cnt = 0
        for (i in lag until n) {
            var num = 0.0
            var na = 0.0
            var nbb = 0.0
            for (b in 0 until nb) {
                val a = spec[i][b] - mean[b]
                val c = spec[i - lag][b] - mean[b]
                num += a * c; na += a * a; nbb += c * c
            }
            val den = sqrt(na) * sqrt(nbb)
            if (den > 1e-12) { sum += num / den; cnt += 1 }
        }
        return if (cnt > 0) sum / cnt else 0.0
    }

    internal fun cosChange(m: List<DoubleArray>): DoubleArray {
        val n = m.size
        val d = DoubleArray(n)
        if (n < 2) return d
        for (i in 1 until n) {
            var dot = 0.0
            var na = 0.0
            var nb = 0.0
            for (k in m[i].indices) {
                dot += m[i][k] * m[i - 1][k]; na += m[i][k] * m[i][k]; nb += m[i - 1][k] * m[i - 1][k]
            }
            d[i] = if (na > 0 && nb > 0) 1 - dot / (sqrt(na) * sqrt(nb)) else 0.0
        }
        var t = 0.0
        for (i in 1 until n) t += d[i]
        d[0] = t / (n - 1)
        return d
    }

    internal fun z(v: DoubleArray): DoubleArray {
        val n = v.size.toDouble()
        if (v.isEmpty()) return v
        var sum = 0.0
        for (x in v) sum += x
        val mean = sum / n
        var s = 0.0
        for (x in v) s += (x - mean) * (x - mean)
        val sd = sqrt(s / n)
        return if (sd > 1e-12) DoubleArray(v.size) { (v[it] - mean) / sd } else DoubleArray(v.size)
    }
}

/**
 * Bars for live mode. Each time the beat clock ticks, the sound since the
 * previous beat is summed into that beat's spectra and the newest
 * `windowBeats` are judged. A new answer (3 or 4 a bar, or where 1 falls) is
 * shown only once it has held for `switchAfter` beats in a row, and never
 * once the listener has set the 1.
 *
 * The clock can skip a tick when the tempo shifts, or tick twice close
 * together, so beats are counted by time: a gap of three periods is three
 * beats (its sound split evenly), a tick under half a period after the last
 * is ignored. Not thread safe. Allocates a little per beat (a few arrays), not
 * per audio block.
 */
class LiveBars(sampleRate: Int, val params: BarParams = BarParams()) {
    private val spectra = BeatSpectra(sampleRate)
    private val beats = ArrayList<BeatSpectrum>()
    private val kick = ArrayList<Double>()
    private val snare = ArrayList<Double>()

    /** Beats judged so far; the newest beat (not judged yet: its sound isn't over) is number [count]. */
    var count = 0
        private set

    /** (beats per bar, phase): beat k is a 1 when k % perBar == phase. */
    var shown: BarPosition? = null
        private set
    private var pending: BarPosition? = null
    private var held = 0

    /** Frame of the newest beat. */
    var last: Double? = null
        private set
    var locked = false
        private set

    /**
     * The clock ticked on [frame] ([period] in frames). [audio] gives the sound
     * between two frames; [onsetAt] the kick and snare on one.
     */
    fun tick(frame: Double, period: Double, audio: (Double, Double) -> FloatArray, onsetAt: (Int) -> OnsetStrength) {
        val prev = last
        if (prev == null) { last = frame; return }
        val k = pyRound((frame - prev) / period)
        if (k < 1) return
        val step = (frame - prev) / k
        for (j in 0 until k) {
            val a = prev + j * step
            val seg = audio(a, a + step)
            beat(spectra.analyse(seg), onsetAt(pyRound(a)))
        }
        last = frame
    }

    private fun beat(bs: BeatSpectrum, ks: OnsetStrength) {
        val keep = params.windowBeats
        beats.add(bs); kick.add(ks.kick); snare.add(ks.snare)
        if (beats.size > keep) {
            val drop = beats.size - keep
            beats.subList(0, drop).clear()
            kick.subList(0, drop).clear()
            snare.subList(0, drop).clear()
        }
        count += 1
        val n = kick.size
        if (n < params.minBeats) return
        val r = BarFinder.find(beats, kick.toDoubleArray(), snare.toDoubleArray(), params)
        val firstAbs = count - n + r.first
        val guess = BarPosition(r.perBar, firstAbs % r.perBar)
        if (locked) return
        val s = shown
        if (s == null) { shown = guess; return }
        if (guess != s) {
            if (pending == guess) held += 1 else { pending = guess; held = 1 }
            if (held >= params.switchAfter) { shown = guess; pending = null; held = 0 }
        } else {
            pending = null; held = 0
        }
    }

    /** Where beat [k] falls in its bar, 0 = beat 1 (null before a judgement). */
    fun position(k: Int): Int? {
        val s = shown ?: return null
        return ((k - s.phase) % s.perBar + s.perBar) % s.perBar
    }

    /** The listener says beat [k] is a 1: shown from now on, until [reset]. */
    fun setOne(k: Int) {
        val s = shown ?: return
        shown = BarPosition(s.perBar, ((k % s.perBar) + s.perBar) % s.perBar)
        locked = true
    }

    fun reset() {
        beats.clear(); kick.clear(); snare.clear()
        count = 0; shown = null; pending = null; held = 0; last = null; locked = false
    }
}
