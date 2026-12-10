package com.n3d.spectra.settings

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Simple settings' choices (SettingsModeTests.swift): each sets the numbers it stands for and is found again
 * from them, the defaults read as the middle choice, and a number Simple doesn't offer reads as Custom (null).
 */
class SettingsModeTest {
    @Test fun defaultsAreTheNormalChoices() {
        val s = Settings()
        assertEquals(SettingsMode.ADVANCED, s.settingsMode)
        assertEquals(SimpleDetail.NORMAL, SimpleDetail.matching(s))
        assertEquals(SimpleMovement.NORMAL, SimpleMovement.matching(s))
        assertEquals(SimpleSmoothness.NORMAL, SimpleSmoothness.matching(s))
        assertEquals(LoudnessReference.STREAMING, LoudnessReference.matching(s))
        assertEquals(SpectrumPreset.STANDARD, SpectrumPreset.matching(s))
    }

    @Test fun everyChoiceIsFoundAgain() {
        for (c in SimpleDetail.entries) assertEquals(c, SimpleDetail.matching(c.apply(Settings())))
        for (c in SimpleMovement.entries) assertEquals(c, SimpleMovement.matching(c.apply(Settings())))
        for (c in SimpleSmoothness.entries) assertEquals(c, SimpleSmoothness.matching(Settings(uiFps = c.fps)))
        for (c in LoudnessReference.entries) {
            assertEquals(c, LoudnessReference.matching(Settings(loudnessTargetLufs = c.lufs)))
        }
        for (c in SpectrumPreset.entries) assertEquals(c, SpectrumPreset.matching(c.apply(Settings())))
    }

    @Test fun handTunedNumbersReadAsCustom() {
        val s = Settings(fftSize = 1024, releaseMs = 450f, uiFps = 45, loudnessTargetLufs = -9f)
        assertNull(SimpleDetail.matching(s))
        assertNull(SimpleMovement.matching(s))
        assertNull(SimpleSmoothness.matching(s))
        assertNull(LoudnessReference.matching(s))
        assertNull(SpectrumPreset.matching(s))
    }

    /** Movement sets the spectrum's and the band meters' speeds and nothing else, inside Advanced's ranges. */
    @Test fun movementStaysInAdvancedRanges() {
        for (c in SimpleMovement.entries) {
            val s = c.apply(Settings())
            assertTrue(s.attackMs in 0f..200f && s.releaseMs in 20f..2000f)
            assertTrue(s.bandAttackMs in 0f..100f && s.bandReleaseMs in 20f..1500f)
            assertEquals(
                Settings(attackMs = s.attackMs, releaseMs = s.releaseMs, bandAttackMs = s.bandAttackMs,
                    bandReleaseMs = s.bandReleaseMs),
                s,
            )
        }
    }

    @Test fun eachWaveformModeKeepsItsOwnHeight() {
        var s = Settings()
        assertEquals(0.5f, s.waveformModeHeight)
        s = s.withWaveformModeHeight(2f)
        s = s.copy(waveformMode = WaveformMode.HOLD)
        assertEquals(1f, s.waveformModeHeight)
        s = s.withWaveformModeHeight(0.75f).copy(waveformMode = WaveformMode.FREE)
        assertEquals(2f, s.waveformModeHeight)
        assertEquals(0.75f, s.holdHeight)
        assertEquals(1f, s.nesHeight)
    }

    @Test fun laneHeightsScale() {
        assertEquals(1f, LaneHeights.GENTLE.scale(0.0), 1e-6f)
        assertEquals(0.3162f, LaneHeights.GENTLE.scale(-20.0), 1e-4f)
        assertEquals(0.1f, LaneHeights.REAL.scale(-20.0), 1e-6f)
        assertEquals(1f, LaneHeights.FULL.scale(-60.0), 1e-6f)
        assertEquals(1f, LaneHeights.REAL.scale(6.0), 1e-6f)
    }
}
