import SpectraCore

/// A live separator the Stems page can show for the mic and other-apps input: StemgenRT (`StemSeparator`) or
/// Spectra's own SpectraGate live (`LiveGateSeparator`). Both take the mix at 44.1 kHz from the analysis thread and
/// write each stem, mono, into history rings that the held-still lanes read.
public protocol LiveSeparator: AnyObject, Sendable {
    var status: StemSeparator.Status { get }
    /// Each stem it makes, mono at 44.1 kHz, by `Stem.ordinal`, all written together: StemgenRT makes the first four,
    /// SpectraGate live all five.
    var stems: [HistoryRing] { get }
    /// The same stems low-passed for pitch detection, sample-aligned with `stems`.
    var pitched: [HistoryRing] { get }
    /// Absolute stem index from which the output can be trusted (past the start and the latest skip).
    var cleanFrom: Int64 { get }
    var isRunning: Bool { get }
    /// Called on the worker after the stems grow, with their new length: the synth splitter's cue.
    var onHop: (@Sendable (Int64) -> Void)? { get set }
    func start()
    func stop()
    func push(left: [Float], right: [Float], frames: Int)
    /// True when it separates synth itself, so no synth splitter runs behind it.
    var makesSynth: Bool { get }
    /// The model's name, for the page.
    var modelName: String { get }
    /// Audio per call, and how far behind the sound its output is, in milliseconds.
    var hopMs: Float { get }
    var latencyMs: Float { get }
}

extension StemSeparator: LiveSeparator {
    public var makesSynth: Bool { false }
    public var modelName: String { "StemgenRT" }
    /// 128 samples a call, and its output lags its input by one call.
    public var hopMs: Float { Float(StemSeparator.hop) * 1000 / Float(StemSeparator.sampleRate) }
    public var latencyMs: Float { hopMs }
}
