package com.n3d.spectra.audio

import android.content.Context
import android.net.Uri
import com.n3d.spectra.dsp.tempo.BarFinder
import com.n3d.spectra.dsp.tempo.Bars
import com.n3d.spectra.dsp.tempo.BeatSpectra
import com.n3d.spectra.dsp.tempo.BeatSpectrum
import com.n3d.spectra.dsp.tempo.LiveBars
import com.n3d.spectra.dsp.tempo.SongTempo
import com.n3d.spectra.dsp.tempo.TempoEstimate
import com.n3d.spectra.dsp.tempo.TempoOnsets
import com.n3d.spectra.dsp.tempo.TempoTracker
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * The tempo the header shows and the beat it flashes on, for whatever is heard (TempoHub.swift on the
 * iPhone): the live [TempoTracker] for the mic, device audio, and a file until it has been read; and for a
 * file [SongTempo], the whole song read ahead in the background — its tempo, its tempo over time, every beat
 * and the bars.
 *
 * The engine's thread feeds it; the UI reads [reading], a snapshot, from any thread. Live beat times are on
 * the [uptime] clock; a file's are its own seconds, so the flash can be placed at display time.
 */
object TempoHub {

    data class Point(val seconds: Double, val bpm: Double, val steady: Boolean)

    /** A file's bars: beats per bar, the index of a beat 1 among the song's beats, and the listener's shift. */
    data class SongBars(val perBar: Int, val first: Int, val shift: Int = 0) {
        /** Where beat [i] of the song falls in its bar, 0 = beat 1. */
        fun position(i: Int): Int = ((((i - first) % perBar + perBar) % perBar) + shift) % perBar
    }

    data class Reading(
        /** The newest estimate; null until there have been ~4 s of sound. */
        val estimate: TempoEstimate? = null,
        /** Live: an uptime a beat fell or will fall on, and the period, both seconds. */
        val beatAt: Double? = null,
        val period: Double? = null,
        /** Live: the estimates so far (stream seconds), for the tempo-over-time graph. */
        val history: List<Point> = emptyList(),
        /** A file, once read. */
        val song: SongTempo? = null,
        val listening: Boolean = false,
        /** Live bars: beats per bar, and a beat (its uptime) with its place in the bar, 0 = beat 1. */
        val barPerBar: Int? = null,
        val barRefUptime: Double? = null,
        val barRefPos: Int? = null,
        val songBars: SongBars? = null,
    )

    /** Live graph length, seconds. */
    const val HISTORY_SECONDS = 300.0
    private const val RING_SECONDS = 6

    fun uptime(): Double = System.nanoTime() / 1e9

    private class Live(val tracker: TempoTracker, val bars: LiveBars, val ring: AudioRing, val rate: Int, val latency: Double) {
        var samples = 0L
        var lockBpm: Double? = null
    }

    private val lock = Any()
    private var live: Live? = null
    @Volatile private var liveReading = Reading()

    @Volatile private var songUri: Uri? = null
    @Volatile private var song: SongTempo? = null
    @Volatile private var songBars: SongBars? = null
    private var songThread: Thread? = null

    // ---- the engine's thread --------------------------------------------------------------

    /** A new capture at [sampleRate], [latency] seconds behind the sound (negative: ahead of it, as a file is). */
    fun begin(sampleRate: Int, latency: Double) {
        val t = TempoTracker(sampleRate).apply { recordBeats = true }
        synchronized(lock) {
            live = Live(t, LiveBars(sampleRate), AudioRing(sampleRate * RING_SECONDS), sampleRate, latency)
            liveReading = Reading(listening = true)
        }
    }

    fun end() {
        synchronized(lock) {
            live = null
            liveReading = Reading()
        }
    }

    /** Feeds [count] mono samples that arrived just now. */
    fun feed(x: FloatArray, count: Int) {
        val now = uptime()
        synchronized(lock) {
            val s = live ?: return
            val t = s.tracker
            val before = t.history.size
            t.push(x, 0, count)
            s.ring.write(x, count)
            s.samples += count
            val hop = t.onsets.hop.toDouble()
            var barPerBar: Int? = null
            var barRefUptime: Double? = null
            var barRefPos: Int? = null
            val beats = t.drainBeats()
            for (b in beats) {
                val period = t.clock.period ?: continue
                s.bars.tick(b, period, { a, c -> s.ring.slice((a * hop).toLong(), (c * hop).toLong()) }, { t.onsetAt(it) })
            }
            val e = t.current
            val lb = s.lockBpm
            if (s.bars.locked && lb != null && e != null && abs(e.bpm / lb - 1) > 0.08) {
                s.bars.reset()
                s.lockBpm = null
            }
            val shown = s.bars.shown
            val last = s.bars.last
            val pos = s.bars.position(s.bars.count)
            if (shown != null && last != null && pos != null) {
                barPerBar = shown.perBar
                barRefUptime = now - (s.samples - last * hop) / s.rate - s.latency
                barRefPos = pos
            }
            var beatAt: Double? = null
            var period: Double? = null
            t.nextBeat()?.let { nb ->
                // frame × hop is the sample the beat falls on; it was heard (samples − it) / rate before this
                // block arrived, less the capture's own lag.
                beatAt = now - (s.samples - nb.frame * hop) / s.rate - s.latency
                period = nb.period / t.fps
            }
            val history = if (t.history.size != before || liveReading.history.isEmpty()) {
                val from = (t.history.lastOrNull()?.seconds ?: 0.0) - HISTORY_SECONDS
                t.history.filter { it.seconds >= from }.map { Point(it.seconds, it.estimate.bpm, it.estimate.steady) }
            } else {
                liveReading.history
            }
            liveReading = Reading(
                estimate = e, beatAt = beatAt, period = period, history = history, listening = true,
                barPerBar = barPerBar, barRefUptime = barRefUptime, barRefPos = barRefPos,
            )
        }
    }

    // ---- files ---------------------------------------------------------------------------

    /**
     * Reads the song at [uri] in the background (null: no file). The live tracker covers the first seconds
     * until it is done. A song read already is not read again.
     */
    fun attachFile(context: Context, uri: Uri?) {
        synchronized(this) {
            if (uri != null && uri == songUri && song != null) return
            songThread?.interrupt()
            songUri = uri
            song = null
            songBars = null
            if (uri == null) return
            val app = context.applicationContext
            songThread = Thread({ readSong(app, uri) }, "spectra-tempo-song").apply {
                priority = Thread.MIN_PRIORITY
                start()
            }
        }
    }

    private fun readSong(context: Context, uri: Uri) {
        val me = Thread.currentThread()
        val cancelled = { me.isInterrupted || songUri != uri }
        val mono = MonoDecoder.decode(context, uri, cancelled) ?: return
        if (cancelled()) return
        val rows = SongTempo.onsets(mono.samples, mono.sampleRate, mono.length)
        if (rows.rows.size < TempoOnsets.WIDTH * 400) return // under 4 s: live does better
        val reading = SongTempo.analyse(rows.rows, rows.fps)
        if (cancelled()) return
        song = reading
        // The bars: the sound of every beat, and the kick and snare on it.
        val beats = reading.beatSeconds
        if (!reading.tempo.steady || beats.size < 8) return
        val rate = mono.sampleRate
        val diffs = DoubleArray(beats.size - 1) { beats[it + 1] - beats[it] }.sorted()
        val period = if (diffs.size % 2 == 1) diffs[diffs.size / 2] else 0.5 * (diffs[diffs.size / 2 - 1] + diffs[diffs.size / 2])
        val spectra = BeatSpectra(rate)
        val out = ArrayList<BeatSpectrum>(beats.size)
        for (i in beats.indices) {
            if (cancelled()) return
            val a = beats[i]
            val b = if (i + 1 < beats.size) beats[i + 1] else a + period
            val i0 = (a * rate).toInt().coerceIn(0, mono.length)
            val i1 = (b * rate).toInt().coerceIn(i0, mono.length)
            out.add(spectra.analyse(mono.samples, i0, i1 - i0))
        }
        val kick = DoubleArray(beats.size)
        val snare = DoubleArray(beats.size)
        for (i in beats.indices) {
            val o = Bars.onsetAt(rows.rows, Math.rint(beats[i] * rows.fps).toInt())
            kick[i] = o.kick
            snare[i] = o.snare
        }
        val r = BarFinder.find(out, kick, snare)
        if (!cancelled()) songBars = SongBars(r.perBar, r.first)
    }

    // ---- the listener's 1 ------------------------------------------------------------------

    /** The listener says the beat heard at [at] (an [uptime]) is a 1. */
    fun setLiveOne(at: Double) {
        synchronized(lock) {
            val s = live ?: return
            val r = liveReading
            val ref = r.barRefUptime ?: return
            val p = r.period ?: return
            if (s.bars.shown == null || p <= 0) return
            val k = s.bars.count + Math.round((at - ref) / p).toInt()
            s.bars.setOne(k)
            s.lockBpm = s.tracker.current?.bpm
        }
    }

    /** The listener says the beat of the read song nearest [seconds] is a 1. */
    fun setSongOne(seconds: Double) {
        val bars = songBars ?: return
        val beats = song?.beatSeconds ?: return
        if (beats.isEmpty()) return
        var index = 0
        for (i in beats.indices) if (abs(beats[i] - seconds) < abs(beats[index] - seconds)) index = i
        val base = bars.copy(shift = 0)
        songBars = base.copy(shift = (base.perBar - base.position(index)) % base.perBar)
    }

    // ---- UI --------------------------------------------------------------------------------

    /** The current reading: a file read through adds the song's own; the rest is live. */
    fun reading(): Reading = liveReading.copy(song = song, songBars = songBars)
}

/** The tempo at [seconds] into the song: the song's own unless the curve says a section has moved away. */
fun SongTempo.bpmAt(seconds: Double): Double {
    if (curveSeconds.size <= 1) return tempo.bpm
    val local = interpolate(seconds, curveSeconds, curveBpm)
    return if (abs(local / tempo.bpm - 1) < 0.02) tempo.bpm else local
}

/** The index of the newest beat at or before [seconds], or null before the first. */
fun SongTempo.beatIndexAtOrBefore(seconds: Double): Int? {
    var lo = 0
    var hi = beatSeconds.size
    while (lo < hi) {
        val mid = (lo + hi) / 2
        if (beatSeconds[mid] <= seconds) lo = mid + 1 else hi = mid
    }
    return if (lo > 0) lo - 1 else null
}

private fun interpolate(x: Double, xs: DoubleArray, ys: DoubleArray): Double {
    if (x <= xs[0]) return ys[0]
    if (x >= xs[xs.size - 1]) return ys[ys.size - 1]
    var lo = 0
    var hi = xs.size - 1
    while (hi - lo > 1) {
        val mid = (lo + hi) / 2
        if (xs[mid] <= x) lo = mid else hi = mid
    }
    return ys[lo] + (x - xs[lo]) / (xs[hi] - xs[lo]) * (ys[hi] - ys[lo])
}

/** The newest samples, by their index in the stream. Used under TempoHub's lock. */
private class AudioRing(private val capacity: Int) {
    private val buf = FloatArray(capacity)
    private var head = 0
    /** Samples written so far. */
    var total = 0L
        private set

    fun write(x: FloatArray, n: Int) {
        for (i in 0 until n) {
            buf[head] = x[i]
            head = if (head + 1 == capacity) 0 else head + 1
        }
        total += n
    }

    /** Samples [s0, s1) of the stream, cut to what is still held. */
    fun slice(s0: Long, s1: Long): FloatArray {
        val lo = max(s0, max(0L, total - capacity))
        val hi = min(s1, total)
        if (hi <= lo) return FloatArray(0)
        return FloatArray((hi - lo).toInt()) { k ->
            val idx = lo + k
            buf[(((head - (total - idx)) % capacity + capacity) % capacity).toInt()]
        }
    }
}
