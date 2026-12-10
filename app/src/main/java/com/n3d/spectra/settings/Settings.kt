package com.n3d.spectra.settings

import com.n3d.spectra.dsp.WindowFunction
import com.n3d.spectra.dsp.nes.Nes2A03

enum class SourceKind(val label: String) {
    MICROPHONE("Microphone"),
    DEVICE_AUDIO("Device audio"),
    /** An audio file played through Spectra: the clean digital signal, and what SpectraGate separates ahead. */
    FILE("Audio file"),
}

/** The model that separates a playing file on the Stems page. */
enum class StemEngine(val label: String) {
    /** Spectra's own model, trained on clean data; sees seconds on both sides, so files only. */
    GATE("SpectraGateV11"),
    /** The live model, as for the mic ([Settings.liveStemEngine]): following the sound as it plays. */
    LIVE("The live model"),
}

/**
 * The kind of music playing, for Spectra's own stem models (SpectraGate): the models do not know genres, so
 * this re-routes what they separated the way that kind of music usually is. The lanes still add up to the mix.
 */
enum class SongStyle(val label: String) {
    /** As the model separates it. */
    ANY("Any music"),
    /** Electronic music: what the model calls instruments is nearly always a synth, so most of it joins Synth. */
    ELECTRONIC("Electronic"),
    /** Bands and acoustic music: what the model calls synth is nearly always keys or guitars. */
    BAND("Band & acoustic"),
}

/** The model that separates the mic and device audio, live, on the Stems page. */
enum class LiveStemEngine(val label: String) {
    /** Spectra's own live model (live2a, trained on clean data): five stems, synth included, 46 ms behind. */
    GATE("SpectraGateLive2a"),
    /** StemgenRT: four stems (the synth splitter adds the fifth), 2.9 ms behind the sound. */
    STEMGEN("StemgenRT"),
}

/** How tall each Stems lane is drawn, against the loudest lane. */
enum class LaneHeights(val label: String, val simpleLabel: String) {
    /**
     * By the square root of its loudness: a lane 20 dB under the loudest is drawn a third as tall, leftovers
     * 40 dB under a tenth. The default: by its real loudness a guitar 20 dB under a loud 808 read as nothing.
     */
    GENTLE("Gentle", "Easier to see"),
    /** By its loudness: 20 dB under the loudest lane is a tenth as tall. */
    REAL("Real loudness", "True to life"),
    /** Every lane full height, scaled to its own peak: a faint leftover looks as big as the kick. */
    FULL("Full height", "All the same height");

    /** The share of its full height a lane is drawn at, [dbUnderTop] (≤ 0) under the loudest lane. */
    fun scale(dbUnderTop: Double): Float = when (this) {
        GENTLE -> Math.pow(10.0, minOf(dbUnderTop, 0.0) / 40).toFloat()
        REAL -> Math.pow(10.0, minOf(dbUnderTop, 0.0) / 20).toFloat()
        FULL -> 1f
    }
}

/** The Stems lanes' colours, one preset for all five lanes; every colour clears 4.5:1 on the page in both themes. */
enum class StemColors(val label: String) {
    SPECTRA("Spectra"), NEON("Neon"), STUDIO("Studio"), OCEAN("Ocean"), MONO("Mono"),
}

/**
 * How much Settings shows. Simple offers a few choices in everyday words, each of which sets the numbers
 * underneath it ([SimpleDetail], [SimpleMovement], [SimpleSmoothness], [LoudnessReference]). Advanced shows
 * every number. Both edit the same settings, so a number changed in Advanced reads "Custom" in Simple.
 */
enum class SettingsMode(val label: String) { SIMPLE("Simple"), ADVANCED("Advanced") }

/** Simple's "Detail": the transform size, in words. More detail tells close notes apart but reacts later. */
enum class SimpleDetail(val label: String, val fftSize: Int) {
    LOW("Low", 2048), NORMAL("Normal", 4096), HIGH("High", 8192), HIGHEST("Highest", 16384);

    fun apply(s: Settings): Settings = s.copy(fftSize = fftSize)

    companion object {
        /** The choice these settings are, or null (Custom) for a size Simple doesn't offer. */
        fun matching(s: Settings): SimpleDetail? = entries.firstOrNull { it.fftSize == s.fftSize }
    }
}

/** Simple's "Movement": how fast the spectrum and the band meters rise and fall, in words. */
enum class SimpleMovement(
    val label: String,
    val attackMs: Float,
    val releaseMs: Float,
    val bandAttackMs: Float,
    val bandReleaseMs: Float,
) {
    /** The Live view preset's spectrum. */
    FAST("Fast", 5f, 120f, 3f, 100f),
    /** The defaults. */
    NORMAL("Normal", 20f, 300f, 8f, 220f),
    SMOOTH("Smooth", 60f, 900f, 25f, 700f);

    fun apply(s: Settings): Settings =
        s.copy(attackMs = attackMs, releaseMs = releaseMs, bandAttackMs = bandAttackMs, bandReleaseMs = bandReleaseMs)

    companion object {
        fun matching(s: Settings): SimpleMovement? = entries.firstOrNull {
            it.attackMs == s.attackMs && it.releaseMs == s.releaseMs &&
                it.bandAttackMs == s.bandAttackMs && it.bandReleaseMs == s.bandReleaseMs
        }
    }
}

/** Simple's "Animation": the redraw cap, in words. The analysis runs at its own rate either way. */
enum class SimpleSmoothness(val label: String, val fps: Int) {
    BATTERY_SAVER("Battery saver", 30), NORMAL("Normal", 60), SMOOTHEST("Smoothest", 120);

    companion object {
        fun matching(s: Settings): SimpleSmoothness? = entries.firstOrNull { it.fps == s.uiFps }
    }
}

/**
 * Simple's "Compare with": the Loudness page's target, by where the sound will be played. Spotify, YouTube and
 * Tidal turn tracks to −14 LUFS; Apple Music (Sound Check) and Apple's podcast guidance use −16; European TV
 * and radio (EBU R 128) −23; US TV (ATSC A/85) −24.
 */
enum class LoudnessReference(val label: String, val lufs: Float) {
    STREAMING("Spotify, YouTube, Tidal", -14f),
    APPLE("Apple Music, podcasts", -16f),
    TV_EUROPE("TV and radio, Europe", -23f),
    TV_US("TV, United States", -24f);

    companion object {
        fun matching(s: Settings): LoudnessReference? = entries.firstOrNull { it.lufs == s.loudnessTargetLufs }
    }
}

/**
 * A professional starting point for the Spectrum page: transform size, range, slope, speed and style together,
 * the way an analyser plug-in's presets set them. Picking one sets those settings; changing any of them
 * afterwards makes it "Custom" ([matching] returns null).
 */
enum class SpectrumPreset(val label: String, val short: String, val blurb: String, private val v: Values) {
    STANDARD("Spectra default", "Default", "4096 points, full range, quick and smooth",
        Values(4096, 4, FreqScale.LOG, 20f, 20000f, -100f, 0f, 0f, Weighting.Z, SpectrumStyle.FILLED, 20f, 300f, true)),
    MIXING("Mixing · 4.5 dB/oct", "Mixing", "8192 points, tilted 4.5 dB/oct: a balanced mix reads about flat",
        Values(8192, 4, FreqScale.LOG, 20f, 20000f, -90f, 0f, 4.5f, Weighting.Z, SpectrumStyle.FILLED, 30f, 600f, true)),
    MASTERING("Mastering · slow average", "Mastering",
        "16384 points, a 1.5 s average, tilted: the whole track's tonal balance",
        Values(16384, 8, FreqScale.LOG, 20f, 20000f, -90f, 0f, 4.5f, Weighting.Z, SpectrumStyle.LINE, 300f, 1500f, true)),
    LOW_END("Low end · 20–500 Hz", "Low end", "16384 points over 20–500 Hz: kick, bass and 808 tuning",
        Values(16384, 8, FreqScale.LOG, 20f, 500f, -80f, 0f, 0f, Weighting.Z, SpectrumStyle.FILLED, 20f, 400f, true)),
    VOCALS("Vocals · 80 Hz–16 kHz", "Vocals", "80 Hz–16 kHz, tilted 3 dB/oct: sibilance and mud",
        Values(4096, 4, FreqScale.LOG, 80f, 16000f, -90f, 0f, 3f, Weighting.Z, SpectrumStyle.FILLED, 15f, 250f, true)),
    LIVE("Live · fast bars", "Live", "2048 points, bars, fast fall: a stage or a room as it happens",
        Values(2048, 4, FreqScale.LOG, 20f, 20000f, -90f, 0f, 0f, Weighting.Z, SpectrumStyle.BARS, 5f, 120f, true)),
    RTA("RTA · pink flat", "RTA", "Bars tilted 3 dB/oct, so pink noise reads flat: speakers and rooms",
        Values(8192, 4, FreqScale.LOG, 20f, 20000f, -80f, 0f, 3f, Weighting.Z, SpectrumStyle.BARS, 50f, 800f, false)),
    HI_RES("Hi-res · 16k line", "Hi-res", "16384 points, 87.5 % overlap, line to −120 dB: every partial",
        Values(16384, 8, FreqScale.LOG, 20f, 20000f, -120f, 0f, 0f, Weighting.Z, SpectrumStyle.LINE, 10f, 200f, true));

    data class Values(
        val fftSize: Int, val overlap: Int, val freqScale: FreqScale, val minHz: Float, val maxHz: Float,
        val floorDb: Float, val ceilingDb: Float, val tiltDbPerOct: Float, val weighting: Weighting,
        val spectrumStyle: SpectrumStyle, val attackMs: Float, val releaseMs: Float, val peakHold: Boolean,
    )

    fun apply(s: Settings): Settings = s.copy(
        fftSize = v.fftSize, overlap = v.overlap, freqScale = v.freqScale, minHz = v.minHz, maxHz = v.maxHz,
        floorDb = v.floorDb, ceilingDb = v.ceilingDb, tiltDbPerOct = v.tiltDbPerOct, weighting = v.weighting,
        spectrumStyle = v.spectrumStyle, attackMs = v.attackMs, releaseMs = v.releaseMs, peakHold = v.peakHold,
    )

    companion object {
        private fun values(s: Settings) = Values(
            s.fftSize, s.overlap, s.freqScale, s.minHz, s.maxHz, s.floorDb, s.ceilingDb, s.tiltDbPerOct,
            s.weighting, s.spectrumStyle, s.attackMs, s.releaseMs, s.peakHold,
        )

        /** The preset these settings are, or null when something was changed by hand. */
        fun matching(s: Settings): SpectrumPreset? = values(s).let { v -> entries.firstOrNull { it.v == v } }
    }
}

/**
 * Which [android.media.MediaRecorder.AudioSource] to open.
 *
 * UNPROCESSED is the only one specified to be free of AGC, noise suppression and
 * the mic-array beamformer, which is what makes it the only defensible choice
 * for measurement. It is optional on the platform, so the capture layer probes
 * for it and falls back to VOICE_RECOGNITION (no AGC by convention, though not
 * guaranteed) and only then to MIC.
 */
enum class MicPreset(val label: String, val blurb: String) {
    UNPROCESSED("Unprocessed", "Raw mic, no AGC/NS/beamforming. Correct for measurement."),
    VOICE_RECOGNITION("Voice recognition", "Usually unprocessed. Fallback when raw is unavailable."),
    MIC("Default mic", "Whatever the OS does for recording apps. Expect AGC."),
    CAMCORDER("Camcorder", "Tuned for video. Wider dynamic range, some processing."),
}

enum class Weighting(val label: String) { Z("Z (flat)"), A("A"), C("C") }

enum class FreqScale(val label: String) { LOG("Logarithmic"), LINEAR("Linear") }

enum class SpectrumStyle(val label: String) { BARS("Bars"), LINE("Line"), FILLED("Filled curve") }

enum class ColorMap(val label: String, val blurb: String) {
    NEBULA("Nebula", "Spectra's own violet to cyan"),
    MAGMA("Magma", "Perceptual, black to cream"),
    VIRIDIS("Viridis", "Perceptual, colour-blind safe"),
    ICE("Ice", "Deep blue to white"),
    MONO("Mono", "Grey scale, for print"),
    INFERNO("Inferno", "Perceptual, black to yellow-white"),
    TURBO("Turbo", "Rainbow, the most contrast"),
    HEAT("Heat", "Red to yellow to white, like restoration tools"),
    CLASSIC("Classic", "Blue to purple to red to yellow, the old analysers' look"),
    PHOSPHOR("Phosphor", "Green, like an old scope screen"),
}

enum class ThemeMode(val label: String) { SYSTEM("Follow system"), DARK("Dark"), LIGHT("Light") }

enum class BandSlope(val label: String, val order: Int) {
    DB12("12 dB/oct", 2), DB24("24 dB/oct", 4), DB48("48 dB/oct", 8),
}

/** The pages the visualiser cycles through, in every surface. */
enum class VizPage(val label: String) {
    SPECTRUM("Spectrum"),
    BANDS("Bands"),
    SPECTROGRAM("Spectrogram"),
    LOUDNESS("Loudness"),
    STEREO("Stereo"),
    WAVEFORM("Waveform"),
    OSCILLOSCOPE("Oscilloscope"),
    STEMS("Stems"),
}

/** How the Oscilloscope page moves its beam. */
enum class OscMode(val label: String) {
    /**
     * The left channel moves the beam across and the right moves it up — the
     * way oscilloscope music is written to be watched. Anything else draws a
     * tangle around the diagonal.
     */
    XY("X-Y"),
    /** A time base sweeps it across, restarted by the mix crossing zero upwards: the bench scope. */
    YT("Y-T"),
}

/** The colour the Oscilloscope page's tube glows in. */
enum class Phosphor(val label: String) {
    /** P31, the green of nearly every analog scope. */
    GREEN("Green"),
    AMBER("Amber"),
    BLUE("Blue"),
    /** The app's own cyan. */
    SPECTRA("Spectra"),
}

/** What the Waveform page draws. */
enum class WaveformMode(val label: String) {
    /** The newest audio, scrolling — the classic scope. */
    FREE("Free-running"),
    /** Locked to the loudest note, standing still while it is held. */
    HOLD("Hold still"),
    /** The NES triangle channel against the chip's own 32-step staircase. */
    NES("2A03 triangle"),
}

/** A time base as a bench scope labels it: 100 µs, 2 ms. */
fun oscTimeLabel(ms: Float): String =
    if (ms < 1f) "${Math.round(ms * 1000f)} µs" else "${Math.round(ms)} ms"

/**
 * Full scale per division at [zoom]. Four divisions from the centre to the
 * edge, so at 1× a division is a quarter of full scale.
 */
fun oscFullScaleLabel(zoom: Float): String {
    val perDiv = 0.25f / zoom.coerceAtLeast(0.01f)
    return String.format(java.util.Locale.US, if (perDiv < 0.1f) "%.3f" else "%.2f", perDiv)
}

data class BandDef(
    val name: String,
    val lowHz: Float,
    val highHz: Float,
    val enabled: Boolean = true,
)

/**
 * Everything the user can change. One flat immutable object: the analysis thread
 * reads a volatile reference to it once per block, so a settings change takes
 * effect on the next block without a single lock, and can never be seen
 * half-applied.
 */
data class Settings(
    // ---- source ----------------------------------------------------------
    val source: SourceKind = SourceKind.MICROPHONE,
    val micPreset: MicPreset = MicPreset.UNPROCESSED,
    val micAgc: Boolean = false,
    val micNoiseSuppression: Boolean = false,
    val sampleRate: Int = 48000,
    val stereo: Boolean = true,
    /** Trim applied before analysis, dB. For matching a known reference level. */
    val inputGainDb: Float = 0f,
    /** Added to dBFS to display dB SPL. 94 dB SPL at −X dBFS ⇒ offset = 94 + X. */
    val splOffsetDb: Float = 0f,
    val showSpl: Boolean = false,

    // ---- transform -------------------------------------------------------
    val fftSize: Int = 4096,
    val window: WindowFunction = WindowFunction.HANN,
    /** 2 = 50 % overlap, 4 = 75 %, 8 = 87.5 %. Higher is smoother and costlier. */
    val overlap: Int = 4,

    // ---- spectrum display ------------------------------------------------
    val freqScale: FreqScale = FreqScale.LOG,
    val minHz: Float = 20f,
    val maxHz: Float = 20000f,
    val floorDb: Float = -100f,
    val ceilingDb: Float = 0f,
    /** Pink-noise tilt, dB per octave above 1 kHz. 3.0 makes pink noise flat. */
    val tiltDbPerOct: Float = 0f,
    val weighting: Weighting = Weighting.Z,
    val spectrumStyle: SpectrumStyle = SpectrumStyle.FILLED,
    val attackMs: Float = 20f,
    val releaseMs: Float = 300f,
    val peakHold: Boolean = true,
    val peakHoldMs: Float = 900f,
    val peakFallDbPerSec: Float = 24f,
    val showGrid: Boolean = true,
    val showLabels: Boolean = true,

    // ---- bands -----------------------------------------------------------
    val bands: List<BandDef> = DEFAULT_BANDS,
    val bandSlope: BandSlope = BandSlope.DB24,
    val bandAttackMs: Float = 8f,
    val bandReleaseMs: Float = 220f,

    // ---- spectrogram -----------------------------------------------------
    val colorMap: ColorMap = ColorMap.NEBULA,
    val spectrogramFloorDb: Float = -90f,
    val spectrogramCeilingDb: Float = -6f,

    // ---- loudness --------------------------------------------------------
    val loudnessEnabled: Boolean = true,
    val truePeakEnabled: Boolean = true,
    /** 4× is the BS.1770 minimum for true peak; 8× is closer at high frequencies. */
    val truePeakOversample: Int = 4,
    val loudnessTargetLufs: Float = -14f,

    // ---- stereo ----------------------------------------------------------
    val goniometerPersistence: Float = 0.55f,
    val correlationWindowMs: Float = 300f,

    // ---- held-still scopes and stems ------------------------------------
    val waveformMode: WaveformMode = WaveformMode.FREE,
    /**
     * The free-running Waveform page's height at full scale, as a share of each lane's half-height: 0.5 draws a
     * 0 dBFS peak halfway to the edge, so a loud master no longer fills the lane as a solid block. One of
     * [WAVEFORM_HEIGHTS]; above 1 a quiet signal is magnified and the peaks are cut at the lane's edge.
     */
    val waveformHeight: Float = 0.5f,
    /**
     * The same zoom for "hold still" and the 2A03 triangle, kept apart: their pictures arrive normalised (to the
     * trace's own peak, to the chip's ±1), so 1 fills the lane and the steps only shrink or magnify the shape.
     */
    val holdHeight: Float = 1f,
    val nesHeight: Float = 1f,
    /**
     * Width of every held-still picture. Fixed in time rather than in cycles,
     * so a higher note shows more, narrower cycles — the picture squeezes and
     * stretches with the melody the way chiptune channel scopes do.
     */
    val scopeWindowMs: Float = 35f,
    /**
     * How much of a held note's recent past is averaged into the picture, in
     * ms. Time rather than a count of cycles, so a high note and a low one are
     * cleaned by the same amount and follow a melody equally fast. 0 = off.
     */
    val scopeCleanMs: Float = 60f,
    /**
     * Which Stems lanes are held still; the rest scroll like a plain scope.
     * Only bass by default: a bass line is one note at a time and locks
     * cleanly, while vocals, leads and drums in a real mix rarely hold one
     * shape long enough to read held still. A free lane also skips the pitch
     * detector, the phase and the fold, which are most of what a lane costs.
     */
    val holdVocals: Boolean = false,
    val holdSynth: Boolean = false,
    val holdOther: Boolean = false,
    val holdBass: Boolean = true,
    val holdDrums: Boolean = false,
    /**
     * Split synths out of the vocals and other stems into a lane of their own,
     * when the build carries the synth model. A second, much smaller network,
     * on a core of its own.
     */
    val stemSynth: Boolean = true,
    /** CPU threads for the stem model. One is usually fastest: the work per call is tiny. */
    val stemThreads: Int = 1,
    /** Which model separates a playing file: SpectraGate (ahead of the playhead) or the live one. */
    val stemEngine: StemEngine = StemEngine.GATE,
    /** Which model separates the mic and device audio, live: SpectraGateLive2a or StemgenRT. */
    val liveStemEngine: LiveStemEngine = LiveStemEngine.GATE,
    /** The kind of music playing, for the SpectraGate models ([SongStyle]). */
    val songStyle: SongStyle = SongStyle.ANY,
    /** How tall each Stems lane is drawn against the loudest lane; its level under the mix is beside its name. */
    val laneHeights: LaneHeights = LaneHeights.GENTLE,
    /** The lanes' colour preset. */
    val stemColors: StemColors = StemColors.SPECTRA,
    val nesRegion: Nes2A03.Region = Nes2A03.Region.NTSC,

    // ---- oscilloscope ----------------------------------------------------
    val oscMode: OscMode = OscMode.XY,
    val oscPhosphor: Phosphor = Phosphor.GREEN,
    /** Beam current, as a multiple of the default. The tube's brightness knob. */
    val oscIntensity: Float = 1f,
    /**
     * How long the phosphor keeps glowing, as the time for it to fall to 37 %.
     * About one frame's worth by default, which is what a camera filming a real
     * tube sees: the tube itself fades in microseconds.
     */
    val oscPersistenceMs: Float = 25f,
    /** Strength of the halo that bright strokes throw on the glass, 0–1. */
    val oscGlow: Float = 0.5f,
    /** Deflection gain. At 1, full scale reaches the edge of the graticule. */
    val oscZoom: Float = 1f,
    /** Y-T time base, per division; one of [OSC_TIME_DIVS]. The graticule is ten divisions wide. */
    val oscTimeDivMs: Float = 1f,

    // ---- display ---------------------------------------------------------
    val theme: ThemeMode = ThemeMode.SYSTEM,
    val page: VizPage = VizPage.SPECTRUM,
    /** In-app frame cap. The S24 Ultra runs at 120 Hz; 60 is plenty and halves the draw cost. */
    val uiFps: Int = 60,
    /**
     * How much Settings shows ([SettingsMode]). An install from before has stored settings and opens in
     * Advanced, as it always did; a fresh install starts in Simple, and the welcome tour asks.
     */
    val settingsMode: SettingsMode = SettingsMode.ADVANCED,

    // ---- background surfaces --------------------------------------------
    val notificationEnabled: Boolean = true,
    /** The platform throttles notification updates; above ~12 they are dropped, not queued. */
    val notificationFps: Int = 10,
    val notificationPage: VizPage = VizPage.SPECTRUM,
    val overlayEnabled: Boolean = false,
    val overlayFps: Int = 60,
    val overlayPage: VizPage = VizPage.SPECTRUM,
    val overlayOpacity: Float = 1f,
    val widgetEnabled: Boolean = false,
    val widgetFps: Int = 2,
    val widgetPage: VizPage = VizPage.BANDS,
    /** Stop rendering (not capturing) while the screen is off. Saves most of the battery. */
    val pauseRenderWhenScreenOff: Boolean = true,
) {
    /** Hop between analysis blocks, in samples. */
    val hopSize: Int get() = fftSize / overlap

    /** The height the Waveform page's stepper shows and sets: the current mode's own. */
    val waveformModeHeight: Float
        get() = when (waveformMode) {
            WaveformMode.FREE -> waveformHeight
            WaveformMode.HOLD -> holdHeight
            WaveformMode.NES -> nesHeight
        }

    fun withWaveformModeHeight(h: Float): Settings = when (waveformMode) {
        WaveformMode.FREE -> copy(waveformHeight = h)
        WaveformMode.HOLD -> copy(holdHeight = h)
        WaveformMode.NES -> copy(nesHeight = h)
    }

    companion object {
        val DEFAULT_BANDS = listOf(
            // Sub and bass are split at 60 Hz because that is roughly where a
            // phone speaker stops reproducing anything at all — keeping them
            // separate is what makes an 808 legible on this device.
            BandDef("Sub", 20f, 60f),
            BandDef("Bass", 60f, 150f),
            BandDef("Low mid", 150f, 400f),
            BandDef("Mid", 400f, 1500f),
            BandDef("High mid", 1500f, 4000f),
            BandDef("Presence", 4000f, 10000f),
            BandDef("Air", 10000f, 20000f),
        )

        /** The Waveform page's height steps. */
        val WAVEFORM_HEIGHTS = listOf(0.25f, 0.5f, 0.75f, 1f, 1.5f, 2f, 4f)

        /** Off, light, medium, strong. */
        val SCOPE_CLEANS = listOf(0f, 30f, 60f, 120f)

        /** Y-T time bases, ms per division, in a bench scope's 1-2-5 steps. */
        val OSC_TIME_DIVS = listOf(0.1f, 0.2f, 0.5f, 1f, 2f, 5f, 10f)

        val FFT_SIZES = listOf(512, 1024, 2048, 4096, 8192, 16384)
        val SAMPLE_RATES = listOf(44100, 48000)
        val OVERLAPS = listOf(2, 4, 8)
    }
}
