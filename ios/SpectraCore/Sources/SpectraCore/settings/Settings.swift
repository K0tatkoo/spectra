import Foundation

// Settings.kt, for iPhone. Every field that decides a number — the transform,
// the display ranges, the ballistics, the bands, loudness, the scopes, the tube —
// is the same field with the same default as on Android and Windows. What differs
// is what the platform differs on: where the audio comes from, and that iOS has
// no notification graphs, overlay or widget to configure.

/// Where the analysed audio comes from.
public enum SourceKind: String, CaseIterable, Codable, Sendable {
    case microphone = "MICROPHONE"
    /// An audio file played through Spectra — the clean digital signal that
    /// device-audio capture gives on Android, and what oscilloscope music needs.
    case file = "FILE"
    /// Other apps' sound, through a screen broadcast (ReplayKit) — iOS's only
    /// route to it. DRM-protected audio (Apple Music) arrives as silence.
    case otherApps = "OTHER_APPS"

    public var label: String {
        switch self {
        case .microphone: "Microphone"
        case .file: "Audio file"
        case .otherApps: "Other apps"
        }
    }
}

/// How iOS prepares the microphone. The measurement mode is iOS's counterpart
/// of Android's UNPROCESSED source: no automatic gain, no noise suppression,
/// no voice processing — the only defensible choice for measurement.
/// The model that separates a playing file on the Stems page.
public enum StemEngine: String, CaseIterable, Codable, Sendable {
    /// Spectra's own model, trained on clean data; sees seconds on both sides, so files only.
    case gate = "GATE"
    /// The live model, as for the mic (`Settings.liveStemEngine`): following the sound as it plays.
    case live = "LIVE"

    public var label: String {
        switch self {
        case .gate: "SpectraGateV11"
        case .live: "The live model"
        }
    }
}

/// The kind of music playing, for Spectra's own stem models (SpectraGate): the models do not know genres, so
/// this re-routes what they separated the way that kind of music usually is. The lanes still add up to the mix.
public enum SongStyle: String, CaseIterable, Codable, Sendable {
    /// As the model separates it.
    case any = "ANY"
    /// Electronic music: what the model calls instruments is nearly always a synth, so most of it joins Synth.
    case electronic = "ELECTRONIC"
    /// Bands and acoustic music: what the model calls synth is nearly always keys or guitars, so most of it joins
    /// Instruments.
    case band = "BAND"

    public var label: String {
        switch self {
        case .any: "Any music"
        case .electronic: "Electronic"
        case .band: "Band & acoustic"
        }
    }
}

/// The model that separates the mic and other apps, live, on the Stems page.
/// How tall each Stems lane is drawn, against the loudest lane. iOS only.
public enum LaneHeights: String, CaseIterable, Codable, Sendable {
    /// By the square root of its loudness: a lane 20 dB under the loudest is drawn a third as tall, leftovers
    /// 40 dB under a tenth. The default since 2026-12-07: under a loud 808, a guitar 20 dB down was drawn a tenth
    /// as tall by its real loudness and read as nothing (the owner, on a rawstyle intro).
    case gentle = "GENTLE"
    /// By its loudness: 20 dB under the loudest lane is a tenth as tall.
    case real = "REAL"
    /// Every lane full height, scaled to its own peak: a faint leftover looks as big as the kick.
    case full = "FULL"

    public var label: String {
        switch self {
        case .gentle: "Gentle"
        case .real: "Real loudness"
        case .full: "Full height"
        }
    }

    /// The share of its full height a lane is drawn at, `dbUnderTop` (≤ 0) under the loudest lane.
    public func scale(_ dbUnderTop: Double) -> Float {
        switch self {
        case .gentle: Float(pow(10, min(dbUnderTop, 0) / 40))
        case .real: Float(pow(10, min(dbUnderTop, 0) / 20))
        case .full: 1
        }
    }
}

public enum LiveStemEngine: String, CaseIterable, Codable, Sendable {
    /// Spectra's own live model (live2a, trained on clean data): five stems, synth included, 46 ms behind the sound.
    case gate = "GATE"
    /// StemgenRT: four stems (the synth splitter adds the fifth), 2.9 ms behind the sound.
    case stemgen = "STEMGEN"

    public var label: String {
        switch self {
        case .gate: "SpectraGateLive2a"
        case .stemgen: "StemgenRT"
        }
    }
}

public enum MicMode: String, CaseIterable, Codable, Sendable {
    case measurement = "MEASUREMENT"
    case standard = "STANDARD"
    case voice = "VOICE"

    public var label: String {
        switch self {
        case .measurement: "Measurement"
        case .standard: "Default mic"
        case .voice: "Voice processing"
        }
    }

    public var blurb: String {
        switch self {
        case .measurement: "Raw mic, no gain control or noise suppression. Correct for measurement."
        case .standard: "Whatever iOS does for recording apps. Expect some processing."
        case .voice: "Echo cancellation and noise suppression, tuned for speech. Not for measuring."
        }
    }
}

public enum Weighting: String, CaseIterable, Codable, Sendable {
    case z = "Z", a = "A", c = "C"
    public var label: String {
        switch self {
        case .z: "Z (flat)"
        case .a: "A"
        case .c: "C"
        }
    }
}

public enum FreqScale: String, CaseIterable, Codable, Sendable {
    case log = "LOG", linear = "LINEAR"
    public var label: String { self == .log ? "Logarithmic" : "Linear" }
}

public enum SpectrumStyle: String, CaseIterable, Codable, Sendable {
    case bars = "BARS", line = "LINE", filled = "FILLED"
    public var label: String {
        switch self {
        case .bars: "Bars"
        case .line: "Line"
        case .filled: "Filled curve"
        }
    }
}

public enum ColorMap: String, CaseIterable, Codable, Sendable {
    case nebula = "NEBULA", magma = "MAGMA", viridis = "VIRIDIS", ice = "ICE", mono = "MONO"
    // iPhone only for now (2026-12-05): Palette.kt has the five above, and the fixture test compares those.
    case inferno = "INFERNO", turbo = "TURBO", heat = "HEAT", classic = "CLASSIC", phosphor = "PHOSPHOR"
    public var label: String {
        switch self {
        case .nebula: "Nebula"
        case .magma: "Magma"
        case .viridis: "Viridis"
        case .ice: "Ice"
        case .mono: "Mono"
        case .inferno: "Inferno"
        case .turbo: "Turbo"
        case .heat: "Heat"
        case .classic: "Classic"
        case .phosphor: "Phosphor"
        }
    }

    /// What it looks like, for the page's colour menu.
    public var blurb: String {
        switch self {
        case .nebula: "Spectra's own violet to cyan"
        case .magma: "Perceptual, black to cream"
        case .viridis: "Perceptual, colour-blind safe"
        case .ice: "Deep blue to white"
        case .mono: "Grey scale, for print"
        case .inferno: "Perceptual, black to yellow-white"
        case .turbo: "Rainbow, the most contrast"
        case .heat: "Red to yellow to white, like restoration tools"
        case .classic: "Blue to purple to red to yellow, the old analysers' look"
        case .phosphor: "Green, like an old scope screen"
        }
    }

    /// Whether Palette.kt (Android, Windows) has it too.
    public var inKotlin: Bool {
        switch self {
        case .nebula, .magma, .viridis, .ice, .mono: true
        default: false
        }
    }
}

/// The Stems lanes' colours, one preset for all five lanes. Every colour clears 4.5:1 against the page in
/// both themes, as the lane's name is written in it.
public enum StemColors: String, CaseIterable, Codable, Sendable {
    case spectra = "SPECTRA", neon = "NEON", studio = "STUDIO", ocean = "OCEAN", mono = "MONO"
    public var label: String {
        switch self {
        case .spectra: "Spectra"
        case .neon: "Neon"
        case .studio: "Studio"
        case .ocean: "Ocean"
        case .mono: "Mono"
        }
    }
}

/// A professional starting point for the Spectrum page: transform size, range, slope, speed and style
/// together, the way an analyser plug-in's presets set them. Picking one sets those settings; changing any
/// of them afterwards makes it "Custom" (`matching` returns nil).
public enum SpectrumPreset: String, CaseIterable, Sendable {
    case standard, mixing, mastering, lowEnd, vocals, live, rta, hiRes

    public var label: String {
        switch self {
        case .standard: "Spectra default"
        case .mixing: "Mixing · 4.5 dB/oct"
        case .mastering: "Mastering · slow average"
        case .lowEnd: "Low end · 20–500 Hz"
        case .vocals: "Vocals · 80 Hz–16 kHz"
        case .live: "Live · fast bars"
        case .rta: "RTA · pink flat"
        case .hiRes: "Hi-res · 16k line"
        }
    }

    /// Short, for the page's own button.
    public var short: String {
        switch self {
        case .standard: "Default"
        case .mixing: "Mixing"
        case .mastering: "Mastering"
        case .lowEnd: "Low end"
        case .vocals: "Vocals"
        case .live: "Live"
        case .rta: "RTA"
        case .hiRes: "Hi-res"
        }
    }

    public var blurb: String {
        switch self {
        case .standard: "4096 points, full range, quick and smooth"
        case .mixing: "8192 points, tilted 4.5 dB/oct: a balanced mix reads about flat"
        case .mastering: "16384 points, a 1.5 s average, tilted: the whole track's tonal balance"
        case .lowEnd: "16384 points over 20–500 Hz: kick, bass and 808 tuning"
        case .vocals: "80 Hz–16 kHz, tilted 3 dB/oct: sibilance and mud"
        case .live: "2048 points, bars, fast fall: a stage or a room as it happens"
        case .rta: "Bars tilted 3 dB/oct, so pink noise reads flat: speakers and rooms"
        case .hiRes: "16384 points, 87.5 % overlap, line to −120 dB: every partial"
        }
    }

    private struct Values: Equatable {
        var fftSize: Int, overlap: Int, freqScale: FreqScale, minHz: Float, maxHz: Float
        var floorDb: Float, ceilingDb: Float, tiltDbPerOct: Float, weighting: Weighting
        var spectrumStyle: SpectrumStyle, attackMs: Float, releaseMs: Float, peakHold: Bool
    }

    private var values: Values {
        switch self {
        case .standard: Values(fftSize: 4096, overlap: 4, freqScale: .log, minHz: 20, maxHz: 20000, floorDb: -100, ceilingDb: 0,
                               tiltDbPerOct: 0, weighting: .z, spectrumStyle: .filled, attackMs: 20, releaseMs: 300, peakHold: true)
        case .mixing: Values(fftSize: 8192, overlap: 4, freqScale: .log, minHz: 20, maxHz: 20000, floorDb: -90, ceilingDb: 0,
                             tiltDbPerOct: 4.5, weighting: .z, spectrumStyle: .filled, attackMs: 30, releaseMs: 600, peakHold: true)
        case .mastering: Values(fftSize: 16384, overlap: 8, freqScale: .log, minHz: 20, maxHz: 20000, floorDb: -90, ceilingDb: 0,
                                tiltDbPerOct: 4.5, weighting: .z, spectrumStyle: .line, attackMs: 300, releaseMs: 1500, peakHold: true)
        case .lowEnd: Values(fftSize: 16384, overlap: 8, freqScale: .log, minHz: 20, maxHz: 500, floorDb: -80, ceilingDb: 0,
                             tiltDbPerOct: 0, weighting: .z, spectrumStyle: .filled, attackMs: 20, releaseMs: 400, peakHold: true)
        case .vocals: Values(fftSize: 4096, overlap: 4, freqScale: .log, minHz: 80, maxHz: 16000, floorDb: -90, ceilingDb: 0,
                             tiltDbPerOct: 3, weighting: .z, spectrumStyle: .filled, attackMs: 15, releaseMs: 250, peakHold: true)
        case .live: Values(fftSize: 2048, overlap: 4, freqScale: .log, minHz: 20, maxHz: 20000, floorDb: -90, ceilingDb: 0,
                           tiltDbPerOct: 0, weighting: .z, spectrumStyle: .bars, attackMs: 5, releaseMs: 120, peakHold: true)
        case .rta: Values(fftSize: 8192, overlap: 4, freqScale: .log, minHz: 20, maxHz: 20000, floorDb: -80, ceilingDb: 0,
                          tiltDbPerOct: 3, weighting: .z, spectrumStyle: .bars, attackMs: 50, releaseMs: 800, peakHold: false)
        case .hiRes: Values(fftSize: 16384, overlap: 8, freqScale: .log, minHz: 20, maxHz: 20000, floorDb: -120, ceilingDb: 0,
                            tiltDbPerOct: 0, weighting: .z, spectrumStyle: .line, attackMs: 10, releaseMs: 200, peakHold: true)
        }
    }

    private static func values(of s: Settings) -> Values {
        Values(fftSize: s.fftSize, overlap: s.overlap, freqScale: s.freqScale, minHz: s.minHz, maxHz: s.maxHz,
               floorDb: s.floorDb, ceilingDb: s.ceilingDb, tiltDbPerOct: s.tiltDbPerOct, weighting: s.weighting,
               spectrumStyle: s.spectrumStyle, attackMs: s.attackMs, releaseMs: s.releaseMs, peakHold: s.peakHold)
    }

    public func apply(to s: inout Settings) {
        let v = values
        s.fftSize = v.fftSize
        s.overlap = v.overlap
        s.freqScale = v.freqScale
        s.minHz = v.minHz
        s.maxHz = v.maxHz
        s.floorDb = v.floorDb
        s.ceilingDb = v.ceilingDb
        s.tiltDbPerOct = v.tiltDbPerOct
        s.weighting = v.weighting
        s.spectrumStyle = v.spectrumStyle
        s.attackMs = v.attackMs
        s.releaseMs = v.releaseMs
        s.peakHold = v.peakHold
    }

    /// The preset these settings are, or nil when something was changed by hand.
    public static func matching(_ s: Settings) -> SpectrumPreset? {
        let v = values(of: s)
        return allCases.first { $0.values == v }
    }
}

public enum ThemeMode: String, CaseIterable, Codable, Sendable {
    case system = "SYSTEM", dark = "DARK", light = "LIGHT"
    public var label: String {
        switch self {
        case .system: "Follow system"
        case .dark: "Dark"
        case .light: "Light"
        }
    }
}

/// How much Settings shows. iOS only for now (2026-12-09). Simple offers a few choices in everyday words,
/// each of which sets the numbers underneath it (`SimpleDetail`, `SimpleMovement`, `SimpleSmoothness`,
/// `LoudnessReference`). Advanced shows every number. Both edit the same settings, so a number changed in
/// Advanced still applies in Simple, where the choice it belongs to reads "Custom".
public enum SettingsMode: String, CaseIterable, Codable, Sendable {
    case simple = "SIMPLE", advanced = "ADVANCED"
    public var label: String { self == .simple ? "Simple" : "Advanced" }
}

/// Simple's "Detail": the transform size, in words. More detail tells close notes apart but reacts later.
public enum SimpleDetail: CaseIterable, Sendable {
    case low, normal, high, highest

    public var label: String {
        switch self {
        case .low: "Low"
        case .normal: "Normal"
        case .high: "High"
        case .highest: "Highest"
        }
    }

    public var fftSize: Int {
        switch self {
        case .low: 2048
        case .normal: 4096
        case .high: 8192
        case .highest: 16384
        }
    }

    public func apply(to s: inout Settings) { s.fftSize = fftSize }

    /// The choice these settings are, or nil (Custom) for a size Simple doesn't offer.
    public static func matching(_ s: Settings) -> SimpleDetail? { allCases.first { $0.fftSize == s.fftSize } }
}

/// Simple's "Movement": how fast the spectrum and the band meters rise and fall, in words.
public enum SimpleMovement: CaseIterable, Sendable {
    case fast, normal, smooth

    public var label: String {
        switch self {
        case .fast: "Fast"
        case .normal: "Normal"
        case .smooth: "Smooth"
        }
    }

    /// Attack and release of the spectrum, then of the band meters, in ms. Normal is the defaults; Fast is the
    /// Live view preset's spectrum.
    private var values: (attack: Float, release: Float, bandAttack: Float, bandRelease: Float) {
        switch self {
        case .fast: (5, 120, 3, 100)
        case .normal: (20, 300, 8, 220)
        case .smooth: (60, 900, 25, 700)
        }
    }

    public func apply(to s: inout Settings) {
        let v = values
        s.attackMs = v.attack
        s.releaseMs = v.release
        s.bandAttackMs = v.bandAttack
        s.bandReleaseMs = v.bandRelease
    }

    public static func matching(_ s: Settings) -> SimpleMovement? {
        allCases.first {
            let v = $0.values
            return v.attack == s.attackMs && v.release == s.releaseMs && v.bandAttack == s.bandAttackMs
                && v.bandRelease == s.bandReleaseMs
        }
    }
}

/// Simple's "Animation": the redraw cap, in words. The analysis runs at its own rate either way.
public enum SimpleSmoothness: CaseIterable, Sendable {
    case batterySaver, normal, smoothest

    public var label: String {
        switch self {
        case .batterySaver: "Battery saver"
        case .normal: "Normal"
        case .smoothest: "Smoothest"
        }
    }

    public var fps: Int {
        switch self {
        case .batterySaver: 30
        case .normal: 60
        case .smoothest: 120
        }
    }

    public static func matching(_ s: Settings) -> SimpleSmoothness? { allCases.first { $0.fps == s.uiFps } }
}

/// Simple's "Compare loudness with": the Loudness page's target, by where the sound will be played.
/// Spotify, YouTube and Tidal turn tracks to −14 LUFS; Apple Music (Sound Check) and Apple's podcast
/// guidance use −16; European TV and radio (EBU R 128) −23; US TV (ATSC A/85) −24.
public enum LoudnessReference: CaseIterable, Sendable {
    case streaming, apple, tvEurope, tvUS

    public var label: String {
        switch self {
        case .streaming: "Spotify, YouTube, Tidal"
        case .apple: "Apple Music, podcasts"
        case .tvEurope: "TV and radio, Europe"
        case .tvUS: "TV, United States"
        }
    }

    public var lufs: Float {
        switch self {
        case .streaming: -14
        case .apple: -16
        case .tvEurope: -23
        case .tvUS: -24
        }
    }

    public static func matching(_ s: Settings) -> LoudnessReference? {
        allCases.first { $0.lufs == s.loudnessTargetLufs }
    }
}

extension LaneHeights {
    /// The same choice in Simple's words.
    public var simpleLabel: String {
        switch self {
        case .gentle: "Easier to see"
        case .real: "True to life"
        case .full: "All the same height"
        }
    }
}

public enum BandSlope: String, CaseIterable, Codable, Sendable {
    case db12 = "DB12", db24 = "DB24", db48 = "DB48"
    public var label: String {
        switch self {
        case .db12: "12 dB/oct"
        case .db24: "24 dB/oct"
        case .db48: "48 dB/oct"
        }
    }
    public var order: Int {
        switch self {
        case .db12: 2
        case .db24: 4
        case .db48: 8
        }
    }
}

/// The pages the visualiser shows.
public enum VizPage: String, CaseIterable, Codable, Sendable {
    case spectrum = "SPECTRUM"
    case bands = "BANDS"
    case spectrogram = "SPECTROGRAM"
    case loudness = "LOUDNESS"
    case stereo = "STEREO"
    case waveform = "WAVEFORM"
    case oscilloscope = "OSCILLOSCOPE"
    case stems = "STEMS"

    public var label: String {
        switch self {
        case .spectrum: "Spectrum"
        case .bands: "Bands"
        case .spectrogram: "Spectrogram"
        case .loudness: "Loudness"
        case .stereo: "Stereo"
        case .waveform: "Waveform"
        case .oscilloscope: "Oscilloscope"
        case .stems: "Stems"
        }
    }
}

/// How the Oscilloscope page moves its beam.
public enum OscMode: String, CaseIterable, Codable, Sendable {
    /// The left channel moves the beam across and the right moves it up — the
    /// way oscilloscope music is written to be watched. Anything else draws a
    /// tangle around the diagonal.
    case xy = "XY"
    /// A time base sweeps it across, restarted by the mix crossing zero upwards: the bench scope.
    case yt = "YT"

    public var label: String { self == .xy ? "X-Y" : "Y-T" }
}

/// The colour the Oscilloscope page's tube glows in.
public enum Phosphor: String, CaseIterable, Codable, Sendable {
    /// P31, the green of nearly every analog scope.
    case green = "GREEN"
    case amber = "AMBER"
    case blue = "BLUE"
    /// The app's own cyan.
    case spectra = "SPECTRA"

    public var label: String {
        switch self {
        case .green: "Green"
        case .amber: "Amber"
        case .blue: "Blue"
        case .spectra: "Spectra"
        }
    }
}

/// What the Waveform page draws.
public enum WaveformMode: String, CaseIterable, Codable, Sendable {
    /// The newest audio, scrolling — the classic scope.
    case free = "FREE"
    /// Locked to the loudest note, standing still while it is held.
    case hold = "HOLD"
    /// The NES triangle channel against the chip's own 32-step staircase.
    case nes = "NES"

    public var label: String {
        switch self {
        case .free: "Free-running"
        case .hold: "Hold still"
        case .nes: "2A03 triangle"
        }
    }
}

/// A time base as a bench scope labels it: 100 µs, 2 ms.
public func oscTimeLabel(_ ms: Float) -> String {
    ms < 1 ? "\(ktRoundToInt(ms * 1000)) µs" : "\(ktRoundToInt(ms)) ms"
}

/// Full scale per division at `zoom`. Four divisions from the centre to the
/// edge, so at 1× a division is a quarter of full scale.
public func oscFullScaleLabel(_ zoom: Float) -> String {
    let perDiv = 0.25 / max(zoom, 0.01)
    return String(format: perDiv < 0.1 ? "%.3f" : "%.2f", locale: Locale(identifier: "en_US_POSIX"), Double(perDiv))
}

public struct BandDef: Codable, Hashable, Sendable {
    public var name: String
    public var lowHz: Float
    public var highHz: Float
    public var enabled: Bool = true

    public init(_ name: String, _ lowHz: Float, _ highHz: Float, enabled: Bool = true) {
        self.name = name
        self.lowHz = lowHz
        self.highHz = highHz
        self.enabled = enabled
    }
}

/// Everything the user can change. One flat value: the analysis thread takes a
/// copy once per block, so a settings change takes effect on the next block
/// without a single lock, and can never be seen half-applied.
public struct Settings: Codable, Equatable, Sendable {
    // ---- source ----------------------------------------------------------
    public var source: SourceKind = .microphone
    public var micMode: MicMode = .measurement
    public var sampleRate: Int = 48000
    public var stereo: Bool = true
    /// Trim applied before analysis, dB. For matching a known reference level.
    public var inputGainDb: Float = 0
    /// Added to dBFS to display dB SPL. 94 dB SPL at −X dBFS ⇒ offset = 94 + X.
    public var splOffsetDb: Float = 0
    public var showSpl: Bool = false

    // ---- transform -------------------------------------------------------
    public var fftSize: Int = 4096
    public var window: WindowFunction = .hann
    /// 2 = 50 % overlap, 4 = 75 %, 8 = 87.5 %. Higher is smoother and costlier.
    public var overlap: Int = 4

    // ---- spectrum display ------------------------------------------------
    public var freqScale: FreqScale = .log
    public var minHz: Float = 20
    public var maxHz: Float = 20000
    public var floorDb: Float = -100
    public var ceilingDb: Float = 0
    /// Pink-noise tilt, dB per octave above 1 kHz. 3.0 makes pink noise flat.
    public var tiltDbPerOct: Float = 0
    public var weighting: Weighting = .z
    public var spectrumStyle: SpectrumStyle = .filled
    public var attackMs: Float = 20
    public var releaseMs: Float = 300
    public var peakHold: Bool = true
    public var peakHoldMs: Float = 900
    public var peakFallDbPerSec: Float = 24
    public var showGrid: Bool = true
    public var showLabels: Bool = true

    // ---- bands -----------------------------------------------------------
    public var bands: [BandDef] = Settings.defaultBands
    public var bandSlope: BandSlope = .db24
    public var bandAttackMs: Float = 8
    public var bandReleaseMs: Float = 220

    // ---- spectrogram -----------------------------------------------------
    public var colorMap: ColorMap = .nebula
    public var spectrogramFloorDb: Float = -90
    public var spectrogramCeilingDb: Float = -6

    // ---- loudness --------------------------------------------------------
    public var loudnessEnabled: Bool = true
    public var truePeakEnabled: Bool = true
    /// 4× is the BS.1770 minimum for true peak; 8× is closer at high frequencies.
    public var truePeakOversample: Int = 4
    public var loudnessTargetLufs: Float = -14

    // ---- stereo ----------------------------------------------------------
    public var goniometerPersistence: Float = 0.55
    public var correlationWindowMs: Float = 300

    // ---- held-still scopes and stems ------------------------------------
    public var waveformMode: WaveformMode = .free
    /// The free-running Waveform page's height at full scale, as a share of each lane's half-height: 0.5 draws
    /// a 0 dBFS peak halfway to the edge, so a loud master no longer fills the lane as a solid block. One of
    /// `waveformHeights`; above 1 a quiet signal is magnified and the peaks are cut at the lane's edge.
    public var waveformHeight: Float = 0.5
    /// The same zoom for "hold still" and the 2A03 triangle, kept apart: their pictures arrive normalised (to the
    /// trace's own peak, to the chip's ±1), so 1 fills the lane and the steps only shrink or magnify the shape.
    public var holdHeight: Float = 1
    public var nesHeight: Float = 1

    /// The height the Waveform page's stepper shows and sets: the current mode's own.
    public var waveformModeHeight: Float {
        get {
            switch waveformMode {
            case .free: waveformHeight
            case .hold: holdHeight
            case .nes: nesHeight
            }
        }
        set {
            switch waveformMode {
            case .free: waveformHeight = newValue
            case .hold: holdHeight = newValue
            case .nes: nesHeight = newValue
            }
        }
    }
    /// Width of every held-still picture. Fixed in time rather than in cycles,
    /// so a higher note shows more, narrower cycles — the picture squeezes and
    /// stretches with the melody the way chiptune channel scopes do.
    public var scopeWindowMs: Float = 35
    /// How much of a held note's recent past is averaged into the picture, in
    /// ms. Time rather than a count of cycles, so a high note and a low one are
    /// cleaned by the same amount and follow a melody equally fast. 0 = off.
    public var scopeCleanMs: Float = 60
    /// Which Stems lanes are held still; the rest scroll like a plain scope.
    /// Only bass by default: a bass line is one note at a time and locks
    /// cleanly, while vocals, leads and drums in a real mix rarely hold one
    /// shape long enough to read held still. A free lane also skips the pitch
    /// detector, the phase and the fold, which are most of what a lane costs.
    public var holdVocals: Bool = false
    public var holdSynth: Bool = false
    public var holdOther: Bool = false
    public var holdBass: Bool = true
    public var holdDrums: Bool = false
    /// Split synths out of the vocals and other stems into a lane of their own,
    /// when the build carries the synth model. A second, much smaller network.
    public var stemSynth: Bool = true
    /// CPU threads for the stem model. One is usually fastest: the work per call is tiny.
    public var stemThreads: Int = 1
    /// Which model separates a playing file: Spectra's own SpectraGate (ahead of the playhead) or the live
    /// StemgenRT. iOS only for now.
    public var stemEngine: StemEngine = .gate
    /// Which model separates the mic and other apps, live: Spectra's own SpectraGate live, or StemgenRT. iOS only.
    public var liveStemEngine: LiveStemEngine = .gate
    /// The kind of music playing, for the SpectraGate models (`SongStyle`). iOS only.
    public var songStyle: SongStyle = .any
    /// How tall each Stems lane is drawn against the loudest lane (`LaneHeights`); its level under the mix is
    /// beside its name either way. Replaces the on/off "real loudness" (stemTrueLevel), whose stored value is ignored.
    public var laneHeights: LaneHeights = .gentle
    /// The lanes' colour preset.
    public var stemColors: StemColors = .spectra
    public var nesRegion: Nes2A03.Region = .ntsc

    // ---- oscilloscope ----------------------------------------------------
    public var oscMode: OscMode = .xy
    public var oscPhosphor: Phosphor = .green
    /// Beam current, as a multiple of the default. The tube's brightness knob.
    public var oscIntensity: Float = 1
    /// How long the phosphor keeps glowing, as the time for it to fall to 37 %.
    /// About one frame's worth by default, which is what a camera filming a real
    /// tube sees: the tube itself fades in microseconds.
    public var oscPersistenceMs: Float = 25
    /// Strength of the halo that bright strokes throw on the glass, 0–1.
    public var oscGlow: Float = 0.5
    /// Deflection gain. At 1, full scale reaches the edge of the graticule.
    public var oscZoom: Float = 1
    /// Y-T time base, per division; one of `oscTimeDivs`. The graticule is ten divisions wide.
    public var oscTimeDivMs: Float = 1

    // ---- display ---------------------------------------------------------
    public var theme: ThemeMode = .system
    public var page: VizPage = .spectrum
    /// In-app frame cap. ProMotion iPhones run at 120 Hz; 60 is plenty and halves the draw cost.
    public var uiFps: Int = 60
    /// How much Settings shows (`SettingsMode`). An install from before 2026-12-09 has no stored value and
    /// opens in Advanced, as it always did. A fresh install starts in Simple, and the welcome tour asks.
    /// iOS only.
    public var settingsMode: SettingsMode = .advanced

    public init() {}

    /// Hop between analysis blocks, in samples.
    public var hopSize: Int { fftSize / overlap }

    public static let defaultBands: [BandDef] = [
        // Sub and bass are split at 60 Hz because that is roughly where a
        // phone speaker stops reproducing anything at all — keeping them
        // separate is what makes an 808 legible on this device.
        BandDef("Sub", 20, 60),
        BandDef("Bass", 60, 150),
        BandDef("Low mid", 150, 400),
        BandDef("Mid", 400, 1500),
        BandDef("High mid", 1500, 4000),
        BandDef("Presence", 4000, 10000),
        BandDef("Air", 10000, 20000),
    ]

    /// The Waveform page's height steps.
    public static let waveformHeights: [Float] = [0.25, 0.5, 0.75, 1, 1.5, 2, 4]

    /// Off, light, medium, strong.
    public static let scopeCleans: [Float] = [0, 30, 60, 120]

    /// Y-T time bases, ms per division, in a bench scope's 1-2-5 steps.
    public static let oscTimeDivs: [Float] = [0.1, 0.2, 0.5, 1, 2, 5, 10]

    public static let fftSizes = [512, 1024, 2048, 4096, 8192, 16384]
    public static let sampleRates = [44100, 48000]
    public static let overlaps = [2, 4, 8]
}
