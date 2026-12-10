package com.n3d.spectra.dsp.tempo

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min

/** An estimate with its time in seconds of stream. */
data class TempoHistoryPoint(val seconds: Double, val estimate: TempoEstimate)

/** The next beat of the clock: stream [frame] and the beat [period], both in frames. */
data class NextBeat(val frame: Double, val period: Double)

/**
 * Live tempo, for the mic and other apps: `LiveTracker` and `BeatClock` in
 * tools/tempo/tempo.py.
 *
 * Every `updateSeconds` it scores the newest `windowSeconds` of onsets, averages
 * that with the earlier scores (time constant `smoothSeconds`), and gives a
 * small bonus to the tempo already on screen, so the count doesn't flip
 * between 87 and 174 from one update to the next. Measured on the test sets,
 * it is about as right after 20 s as file mode is over the whole song, and the
 * number on screen changes ~0.6 times a minute. A new song's tempo takes over
 * 5–8 s after it starts.
 *
 * The beat flash runs off [clock], which re-aligns to the onsets every
 * `clockSeconds`.
 *
 * Not thread safe; the analysis thread owns it, and readers on other threads
 * should be handed copies of [current] ([TempoEstimate] is immutable). [push]
 * allocates nothing per block; each half-second update allocates only the new
 * [TempoEstimate] and history point.
 */
class TempoTracker(sampleRate: Int, val params: TempoParams = TempoParams()) {
    val onsets = TempoOnsets(sampleRate)
    val fps: Double get() = onsets.fps

    /** The newest estimate (null until 4 s of sound). */
    var current: TempoEstimate? = null
        private set

    /** Frames seen so far (the stream clock the beats are in). */
    var framesSeen = 0
        private set

    private val historyList = ArrayList<TempoHistoryPoint>()

    /** Every estimate with its time in seconds of stream (bounded: the newest [historyLimit]). */
    val history: List<TempoHistoryPoint> get() = historyList

    /** An hour at one every 0.5 s. */
    var historyLimit = 7200

    private val beatList = ArrayList<Double>()

    /** Beat frames the clock ticked on are kept only when this is set (for tests); see [drainBeats]. */
    var recordBeats = false

    val clock: BeatClock

    private val math = TempoMath(params, onsets.fps)
    private val win = pyRound(params.windowSeconds * onsets.fps)
    private val step = pyRound(params.updateSeconds * onsets.fps)
    private val clockStep = pyRound(params.clockSeconds * onsets.fps)
    private val keep: Int

    /** The onset rows, newest last, [keep] of them at most (a ring, unrolled on read). */
    private val ring: FloatArray
    private var ringRows = 0
    private var ringHead = 0
    private val flat: FloatArray

    private val acfBuf = DoubleArray(win)
    private val scores = DoubleArray(Tempo.GRID.size)
    private val avg = DoubleArray(Tempo.GRID.size)
    private var hasAvg = false
    private var shown = 0.0
    private var hasShown = false
    private val curve: DoubleArray
    private val curveTmp: DoubleArray
    private val sink = OnsetSink { frame(it) }

    init {
        clock = BeatClock(onsets.fps, params.clockLookSeconds, params.clockPull)
        keep = max(win, clock.look)
        ring = FloatArray(keep * TempoOnsets.WIDTH)
        flat = FloatArray(keep * TempoOnsets.WIDTH)
        curve = DoubleArray(keep)
        curveTmp = DoubleArray(keep)
    }

    /** Feeds mono samples at the tracker's sample rate: [length] of [x] from [offset]. */
    fun push(x: FloatArray, offset: Int = 0, length: Int = x.size - offset) {
        onsets.push(x, offset, length, sink)
    }

    /** The beats ticked since the last call (stream frames); needs [recordBeats]. */
    fun drainBeats(): DoubleArray {
        val b = beatList.toDoubleArray()
        beatList.clear()
        return b
    }

    /** Kick and snare on stream frame [frame], from the onset rows still held (for [LiveBars]). */
    fun onsetAt(frame: Int): OnsetStrength {
        unroll()
        return Bars.onsetAt(flat, ringRows, frame, framesSeen - ringRows)
    }

    /** Forgets everything (a new source). */
    fun reset() {
        ringRows = 0; ringHead = 0; framesSeen = 0
        hasAvg = false; hasShown = false; current = null
        historyList.clear(); beatList.clear()
        clock.next = null; clock.period = null
    }

    /** The next beat after the current frame and the beat period, or null while there is no steady beat. */
    fun nextBeat(): NextBeat? {
        val c = current ?: return null
        if (!c.steady || clock.nextRaw.isNaN() || clock.periodRaw.isNaN()) return null
        return NextBeat(clock.nextRaw, clock.periodRaw)
    }

    private fun frame(row: FloatArray) {
        val w = TempoOnsets.WIDTH
        for (j in 0 until w) ring[ringHead * w + j] = row[j]
        ringHead = (ringHead + 1) % keep
        ringRows = min(ringRows + 1, keep)
        framesSeen += 1
        val now = framesSeen
        if (now % step == 0 && min(ringRows, win) >= win / 2) {      // 4 s before the first guess
            update()
        }
        val c = current
        if (now % clockStep == 0 && c != null && c.steady) {
            unroll()
            tempoBeatCurve(flat, 0, ringRows, fps, curve, curveTmp)
            clock.update(curve, ringRows, now, c.bpm)
        }
        val c2 = current
        if (c2 != null && c2.steady && !clock.nextRaw.isNaN() && !clock.periodRaw.isNaN()) {
            var next = clock.nextRaw
            val period = clock.periodRaw
            while (next < now.toDouble()) {
                if (recordBeats) beatList.add(next)
                next += period
            }
            clock.nextRaw = next
        }
    }

    /** Copies the ring into [flat], oldest first. */
    private fun unroll() {
        val w = TempoOnsets.WIDTH
        val start = (ringHead - ringRows + keep) % keep
        for (r in 0 until ringRows) {
            val src = ((start + r) % keep) * w
            for (j in 0 until w) flat[r * w + j] = ring[src + j]
        }
    }

    private fun update() {
        unroll()
        val n = min(ringRows, win)
        val from = ringRows - n
        math.acf(flat, from, n, acfBuf)
        math.combScores(acfBuf, n, scores)
        val act = tempoActivity(flat, from, n)
        val a = exp(-params.updateSeconds / params.smoothSeconds)
        if (hasAvg) {
            for (j in avg.indices) avg[j] = a * avg[j] + (1 - a) * scores[j]
        } else {
            System.arraycopy(scores, 0, avg, 0, avg.size)
            hasAvg = true
        }
        val g = Tempo.GRID
        var i = 0
        var best = Double.NEGATIVE_INFINITY
        val hw = ln1p(params.holdWidth)
        for (j in g.indices) {
            var v = max(avg[j], 0.0) * math.prior[j]
            if (hasShown) {
                val d = ln(g[j] / shown) / hw
                v *= 1 + params.hold * exp(-0.5 * d * d)
            }
            if (v > best) { best = v; i = j }
        }
        val e = math.estimate(avg, i, act)
        if (e.steady) { shown = e.bpm; hasShown = true } else hasShown = false
        if (!e.steady) clock.next = null
        current = e
        historyList.add(TempoHistoryPoint(framesSeen / fps, e))
        if (historyList.size > historyLimit) historyList.subList(0, historyList.size - historyLimit).clear()
    }
}

/**
 * The live beat flash: a clock that ticks once a beat, pulled into phase with
 * the music at every update. [update] finds where the beats of the newest
 * seconds fall (a comb over the onset curve, recent beats counting most); the
 * clock moves [pull] of the way there, so one smeared beat can't make it jump.
 * Measured: ~70 % of its ticks land within 70 ms of a hand-tapped beat (file
 * mode, which sees the whole song, ~80 %).
 */
class BeatClock(val fps: Double, lookSeconds: Double, val pull: Double) {
    val look: Int = pyRound(lookSeconds * fps)

    // NaN = none; raw fields so the per-frame path never boxes.
    internal var nextRaw = Double.NaN
    internal var periodRaw = Double.NaN
    private var score = DoubleArray(0)

    /** Stream frame of the next beat. */
    var next: Double?
        get() = if (nextRaw.isNaN()) null else nextRaw
        set(v) { nextRaw = v ?: Double.NaN }

    /** The beat period in frames. */
    var period: Double?
        get() = if (periodRaw.isNaN()) null else periodRaw
        set(v) { periodRaw = v ?: Double.NaN }

    /** [curve] is the beat curve of [count] values ending at frame [now] (exclusive). */
    fun update(curve: DoubleArray, count: Int, now: Int, bpm: Double) {
        val p = 60.0 * fps / bpm
        val base = if (count > look) count - look else 0
        val n = count - base
        if (n.toDouble() < 2 * p) return
        val cnt = ceil(p / 0.25).toInt()                 // np.arange(0, P, 0.25)
        if (score.size < cnt) score = DoubleArray(cnt)
        java.util.Arrays.fill(score, 0, cnt, 0.0)
        var k = 0
        while (true) {
            val lastPos = (n - 1).toDouble() - (cnt - 1) * 0.25 - k * p
            if (lastPos < 0) break
            val weight = exp(-k * p / (2.0 * fps))
            for (q in 0 until cnt) {
                val pos = (n - 1).toDouble() - q * 0.25 - k * p
                if (pos < 0) continue
                val i = floor(pos).toInt()
                val fr = pos - i
                val nx = min(i + 1, n - 1)
                score[q] += weight * (curve[base + i] * (1 - fr) + curve[base + nx] * fr)
            }
            k += 1
        }
        var best = 0
        for (q in 1 until cnt) if (score[q] > score[best]) best = q
        val last = now.toDouble() - 1 - best * 0.25
        val measuredNext = last + p * ceil((now - last) / p)
        var nx = nextRaw
        val per = periodRaw
        if (nx.isNaN() || per.isNaN() || abs(p / per - 1) > 0.04) {
            nextRaw = measuredNext
            periodRaw = p
            return
        }
        periodRaw = p
        while (nx < now.toDouble()) nx += p
        var err = (measuredNext - nx + p / 2) % p
        if (err < 0) err += p                          // Python's %: the result takes P's sign
        err -= p / 2
        nextRaw = nx + pull * err
    }

    /** [update] from the whole of [curve]. */
    fun update(curve: DoubleArray, now: Int, bpm: Double) = update(curve, curve.size, now, bpm)
}
