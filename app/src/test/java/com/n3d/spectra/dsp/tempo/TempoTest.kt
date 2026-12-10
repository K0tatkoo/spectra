package com.n3d.spectra.dsp.tempo

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.sin

/**
 * The tempo tracker against the reference it was ported from, tools/tempo/tempo.py
 * (`tools/tempo/fixtures.py` writes the fixture): a synthetic drum track, 12 s of
 * house at 128 BPM then 12 s of drum & bass at 174, at 22.05 kHz, pushed in
 * blocks of 1000 samples. Mirrors ios/SpectraCore/Tests/SpectraCoreTests/TempoTests.swift.
 */
class TempoTest {

    private fun assertNoMismatch(what: String, m: String?) = assertNull("$what: $m", m)

    private fun pushBlocks(t: TempoTracker, x: FloatArray, block: Int) {
        var i = 0
        while (i < x.size) {
            val n = min(block, x.size - i)
            t.push(x, i, n)
            i += n
        }
    }

    @Test
    fun `onsets match the reference`() {
        val f = TempoFixture.load()
        val x = f.f32("input")
        val o = TempoOnsets(f.int("sampleRate"))
        assertEquals(f.int("hop"), o.hop)
        assertEquals(f.int("fftSize"), o.fftSize)
        assertEquals(f.int("bandCount"), o.bandCentres.size)
        assertNoMismatch("band centres", mismatch(o.bandCentres, f.f64("bandCentres"), abs = 1e-9))
        val rows = ArrayList<Float>()
        val block = f.int("block")
        var i = 0
        while (i < x.size) {
            val n = min(block, x.size - i)
            o.push(x, i, n) { row -> for (v in row) rows.add(v) }
            i += n
        }
        val got = rows.toFloatArray()
        val want = f.f32("onsets")
        var maxDiff = 0.0
        if (got.size == want.size) for (k in got.indices) maxDiff = maxOf(maxDiff, abs((got[k] - want[k]).toDouble()))
        println("onsets: max |diff| to the reference = $maxDiff")
        // a float FFT and summation order against numpy's: the log-band rises agree to a few 1e-5 (3.8e-5 measured; the Swift test allows 2e-3 for vDSP)
        assertNoMismatch("onsets", mismatch(got, want, abs = 3e-4f, rel = 1e-3f))
    }

    @Test
    fun `live tracker matches the reference`() {
        val f = TempoFixture.load()
        val x = f.f32("input")
        val t = TempoTracker(f.int("sampleRate"))
        t.recordBeats = true
        pushBlocks(t, x, f.int("block"))
        val h = t.history
        assertNoMismatch("seconds", mismatch(DoubleArray(h.size) { h[it].seconds }, f.f64("liveSeconds"), abs = 1e-9))
        assertNoMismatch("bpm", mismatch(DoubleArray(h.size) { h[it].estimate.bpm }, f.f64("liveBpm"), abs = 0.01))
        assertNoMismatch("other", mismatch(DoubleArray(h.size) { h[it].estimate.other }, f.f64("liveOther"), abs = 0.01))
        assertNoMismatch("confidence", mismatch(DoubleArray(h.size) { h[it].estimate.confidence }, f.f64("liveConfidence"), abs = 1e-3))
        assertNoMismatch("activity", mismatch(DoubleArray(h.size) { h[it].estimate.activity }, f.f64("liveActivity"), abs = 0.0, rel = 1e-3))
        assertArrayEquals(f.i32("liveSteady"), IntArray(h.size) { if (h[it].estimate.steady) 1 else 0 })
        // the beat clock: the same ticks, to a few hundredths of a frame
        assertNoMismatch("beats", mismatch(t.drainBeats(), f.f64("liveBeats"), abs = 0.05))
        // and the music: 128 for the first half, 174 by the end
        assertTrue("bpm at 5 s ${h[10].estimate.bpm}", abs(h[10].estimate.bpm - 128) < 0.3)
        assertTrue("bpm at the end ${h.last().estimate.bpm}", abs(h.last().estimate.bpm - 174) < 0.5)
    }

    @Test
    fun `song matches the reference`() {
        val f = TempoFixture.load()
        val env = f.f32("onsets")           // the reference's own onsets, so this checks steps 2-4 alone
        val fps = f.int("sampleRate").toDouble() / f.int("hop")
        val s = SongTempo.analyse(env, fps)
        assertEquals(f.double("songBpm"), s.tempo.bpm, 1e-6)
        assertEquals(f.double("songOther"), s.tempo.other, 1e-6)
        assertEquals(f.double("songConfidence"), s.tempo.confidence, 1e-6)
        assertEquals(f.double("songActivity"), s.tempo.activity, 1e-5)
        assertNoMismatch("curve seconds", mismatch(s.curveSeconds, f.f64("curveSeconds"), abs = 1e-9))
        assertNoMismatch("curve bpm", mismatch(s.curveBpm, f.f64("curveBpm"), abs = 1e-6))
        assertNoMismatch("curve confidence", mismatch(s.curveConfidence, f.f64("curveConfidence"), abs = 1e-6))
        assertNoMismatch("beats", mismatch(s.beatSeconds, f.f64("songBeats"), abs = 1e-9))
    }

    @Test
    fun `a whole song from audio reads the same tempo`() {
        val f = TempoFixture.load()
        val s = SongTempo.analyse(f.f32("input"), f.int("sampleRate"))
        assertEquals(f.double("songBpm"), s.tempo.bpm, 0.05)
    }

    @Test
    fun `no beat in a held chord`() {
        val sr = 22050
        val x = FloatArray(sr * 12) { i ->
            val t = i.toDouble() / sr
            val chord = sin(2 * PI * 220 * t) + sin(2 * PI * 277.2 * t) + sin(2 * PI * 329.6 * t)
            (0.1 * chord * (0.6 + 0.4 * sin(2 * PI * 0.07 * t))).toFloat()
        }
        val s = SongTempo.analyse(x, sr)
        assertFalse(s.tempo.steady)
    }

    @Test
    fun `clicks are exact`() {
        val sr = 44100
        for (bpm in doubleArrayOf(90.0, 128.0, 174.0)) {
            val x = FloatArray(sr * 20)
            var t = 0.0
            while (t < 20) { x[(t * sr).toInt()] = 1f; t += 60 / bpm }
            val s = SongTempo.analyse(x, sr)
            assertTrue("clicks at $bpm read ${s.tempo.bpm}", abs(s.tempo.bpm - bpm) < 0.05)
            assertTrue("clicks at $bpm not confident", s.tempo.confident)
        }
    }

    /** Prints what live mode costs per pushed second of audio. */
    @Test
    fun `live cost`() {
        val f = TempoFixture.load()
        val x = f.f32("input")
        val sr = f.int("sampleRate")
        repeat(2) { pass ->     // the second pass is the warmed-up one
            val t = TempoTracker(sr)
            val start = System.nanoTime()
            var i = 0
            while (i < x.size) {
                val n = min(512, x.size - i)
                t.push(x, i, n)
                i += n
            }
            val ms = (System.nanoTime() - start) / 1e6
            println("tempo live (pass $pass): %.2f ms per second of audio".format(ms / (x.size.toDouble() / sr)))
        }
    }
}
