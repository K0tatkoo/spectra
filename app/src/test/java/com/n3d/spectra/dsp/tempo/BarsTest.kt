package com.n3d.spectra.dsp.tempo

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.min

/** Beats per bar and beat 1 (Bars.kt) against tools/tempo/bars.py, on the same fixture. */
class BarsTest {

    @Test
    fun `song bars match the reference`() {
        val f = TempoFixture.load()
        val x = f.f32("input")
        val sr = f.int("sampleRate")
        val beats = f.f64("songBeats")
        val env = f.f32("onsets")
        val spectra = BeatSpectra(sr)
        val diffs = DoubleArray(beats.size - 1) { beats[it + 1] - beats[it] }.sorted()
        val period = if (diffs.size % 2 == 1) diffs[diffs.size / 2] else 0.5 * (diffs[diffs.size / 2 - 1] + diffs[diffs.size / 2])
        val got = ArrayList<BeatSpectrum>()
        for (i in beats.indices) {
            val a = beats[i]
            val b = if (i + 1 < beats.size) beats[i + 1] else a + period
            val i0 = (a * sr).toInt()
            val i1 = min(x.size, (b * sr).toInt())
            got.add(spectra.analyse(x, i0, maxOf(i0, i1) - i0))
        }
        assertEquals(f.int("specBands"), Bars.SPEC_BANDS)
        // both in double precision, both through an FFT of the same size
        assertNull(mismatch(got.flatMap { it.spec.asList() }.toDoubleArray(), f.f64("beatSpec"), abs = 1e-9, rel = 1e-9))
        assertNull(mismatch(got.flatMap { it.chroma.asList() }.toDoubleArray(), f.f64("beatChroma"), abs = 1e-9, rel = 1e-9))
        assertNull(mismatch(got.flatMap { it.bass.asList() }.toDoubleArray(), f.f64("beatBass"), abs = 1e-9, rel = 1e-9))
        val frames = f.i32("songBeatFrames")
        val ks = frames.map { Bars.onsetAt(env, it) }
        assertArrayEquals(f.f64("beatKick"), ks.map { it.kick }.toDoubleArray(), 0.0)
        assertArrayEquals(f.f64("beatSnare"), ks.map { it.snare }.toDoubleArray(), 0.0)
        val r = BarFinder.find(got, ks.map { it.kick }.toDoubleArray(), ks.map { it.snare }.toDoubleArray())
        assertEquals(f.int("barsPerBar"), r.perBar)
        assertEquals(f.int("barsFirst"), r.first)
        assertEquals(f.double("barsSim3"), r.sim3, 1e-9)
        assertEquals(f.double("barsSim4"), r.sim4, 1e-9)
        assertEquals(f.double("barsStrength"), r.strength, 1e-9)
    }

    @Test
    fun `live bars match the reference`() {
        val f = TempoFixture.load()
        val x = f.f32("input")
        val sr = f.int("sampleRate")
        val block = f.int("block")
        val t = TempoTracker(sr)
        t.recordBeats = true
        val bars = LiveBars(sr)
        val hop = t.onsets.hop.toDouble()
        val counts = ArrayList<Int>()
        val perBar = ArrayList<Int>()
        val phase = ArrayList<Int>()
        var i = 0
        while (i < x.size) {
            val n = min(block, x.size - i)
            t.push(x, i, n)
            i += n
            for (b in t.drainBeats()) {
                bars.tick(b, t.clock.period!!, { a, c ->
                    val lo = min(x.size, (a * hop).toInt())
                    val hi = min(x.size, (c * hop).toInt())
                    x.copyOfRange(lo, maxOf(lo, hi))
                }, { t.onsetAt(it) })
                counts.add(bars.count)
                perBar.add(bars.shown?.perBar ?: 0)
                phase.add(bars.shown?.phase ?: -1)
            }
        }
        assertEquals(f.i32("liveBarCount").toList(), counts)
        assertEquals(f.i32("liveBarPerBar").toList(), perBar)
        assertEquals(f.i32("liveBarPhase").toList(), phase)
    }

    @Test
    fun `tapping beat one sets the phase and locks it`() {
        val f = TempoFixture.load()
        val x = f.f32("input")
        val sr = f.int("sampleRate")
        val t = TempoTracker(sr)
        t.recordBeats = true
        val bars = LiveBars(sr)
        assertNull(bars.position(0))
        bars.setOne(3)                      // nothing judged yet: a tap is ignored rather than guessed
        assertTrue(!bars.locked)
        val hop = t.onsets.hop.toDouble()
        var tapped = false
        var phaseAtTap = -1
        var perBarAtTap = -1
        var i = 0
        while (i < x.size) {
            val n = min(1000, x.size - i)
            t.push(x, i, n)
            i += n
            for (b in t.drainBeats()) {
                bars.tick(b, t.clock.period!!, { a, c ->
                    val lo = min(x.size, (a * hop).toInt())
                    x.copyOfRange(lo, maxOf(lo, min(x.size, (c * hop).toInt())))
                }, { t.onsetAt(it) })
                if (!tapped && bars.shown != null) {
                    bars.setOne(bars.count + 2)
                    tapped = true
                    phaseAtTap = bars.shown!!.phase
                    perBarAtTap = bars.shown!!.perBar
                    assertEquals(0, bars.position(bars.count + 2))
                    assertEquals(1, bars.position(bars.count + 3))
                }
            }
        }
        assertTrue(tapped && bars.locked)
        // later judgements do not move a 1 the listener set
        assertEquals(perBarAtTap, bars.shown!!.perBar)
        assertEquals(phaseAtTap, bars.shown!!.phase)
        bars.reset()
        assertNull(bars.shown)
        assertTrue(!bars.locked)
    }
}
