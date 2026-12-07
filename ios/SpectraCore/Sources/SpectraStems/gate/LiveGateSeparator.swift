import Foundation
import OnnxRuntimeBindings
import SpectraCore
import Synchronization

/// SpectraGate live on a stream: the mix in from the analysis thread, five stems out, 46 ms behind the sound.
///
/// The same shape as `StemSeparator` (StemgenRT): `push` is called by the analysis thread and never blocks; one
/// worker thread owns the `LiveGateStream` and does nothing else. The stream runs a frame every 512 samples
/// (11.6 ms), and every frame writes 512 samples of each stem. If the phone cannot keep up, the worker does not
/// queue audio forever: it skips to the present and counts the skip. The model keeps its memory across a skip, as
/// StemgenRT does, and the lanes are not trusted until the frames that straddle the jump have gone by.
///
/// `start`, `stop` and `push` belong to one thread (the analysis thread); the status, `cleanFrom` and `onHop` may
/// be read or set from any. Call `stop()` before letting go.
public final class LiveGateSeparator: LiveSeparator, @unchecked Sendable {
    private let modelFile: URL
    private let threads: Int
    private let hooks: any StemWorkerHooks

    /// - Parameters:
    ///   - modelFile: the model (`LiveGate.asset`): `SpectraGateLive2a.mlmodelc`, run on Core ML, or `.onnx`.
    ///   - threads: ONNX Runtime's intra-op threads, 1 to 4 (unused by Core ML).
    ///   - maxBacklog: how late (in 44.1 kHz frames) the output may fall before the worker skips to the present.
    public init(modelFile: URL, threads: Int = 1, hooks: any StemWorkerHooks = .none,
                maxBacklog: Int = LiveGateSeparator.maxBacklogFrames) {
        self.modelFile = modelFile
        self.threads = threads
        self.hooks = hooks
        self.maxBacklog = maxBacklog
    }

    private let maxBacklog: Int

    private let statusBox = Mutex<StemSeparator.Status>(.idle)
    public var status: StemSeparator.Status { statusBox.withLock { $0 } }
    private func setStatus(_ s: StemSeparator.Status) { statusBox.withLock { $0 = s } }

    /// The mix, at 44.1 kHz, from the analysis thread.
    public let input = StereoFeed(capacityFrames: 131_072)

    /// Every stem, mono, by `Stem.ordinal` (synth included).
    public let stems: [HistoryRing] = Stem.allCases.map { _ in HistoryRing(capacity: StemSeparator.history) }
    public let pitched: [HistoryRing] = Stem.allCases.map { _ in HistoryRing(capacity: StemSeparator.history) }

    public var makesSynth: Bool { true }
    public var modelName: String { LiveGate.name }
    public var hopMs: Float { Float(LiveGate.hop) * 1000 / Float(LiveGate.sampleRate) }
    public var latencyMs: Float { Float(LiveGate.latency) * 1000 / Float(LiveGate.sampleRate) }

    private final class HopCallback: Sendable {
        let call: @Sendable (Int64) -> Void
        init(_ call: @escaping @Sendable (Int64) -> Void) { self.call = call }
    }

    private let onHopBox = Mutex<HopCallback?>(nil)
    public var onHop: (@Sendable (Int64) -> Void)? {
        get { onHopBox.withLock { $0?.call } }
        set { onHopBox.withLock { $0 = newValue.map(HopCallback.init) } }
    }

    private let styleBox = Mutex<SongStyle?>(nil)
    /// The kind of music, for the lanes' routing (`StemRouting`), from the worker's next read on. Nil: the model's
    /// own split (the tests); the Stems page always sets one.
    public var songStyle: SongStyle? {
        get { styleBox.withLock { $0 } }
        set { styleBox.withLock { $0 = newValue } }
    }

    private let _cleanFrom = Atomic<Int64>(Int64(LiveGateSeparator.warmupFrames))
    public var cleanFrom: Int64 { _cleanFrom.load(ordering: .acquiring) }

    private let running = Atomic<Bool>(false)
    private let parker = Parker()
    private var finished: DispatchSemaphore?

    public func start() {
        if running.load(ordering: .acquiring) { return }
        running.store(true, ordering: .releasing)
        setStatus(.loading)
        let done = DispatchSemaphore(value: 0)
        finished = done
        let thread = Thread { [self] in
            hooks.onStart()
            runSession()
            hooks.onStop()
            done.signal()
        }
        thread.name = "spectra-stems-gate"
        thread.qualityOfService = .userInteractive
        thread.start()
    }

    public func stop() {
        running.store(false, ordering: .releasing)
        if let done = finished {
            parker.unpark()
            _ = done.wait(timeout: .now() + 2)
        }
        finished = nil
        if case .failed = status {} else { setStatus(.idle) }
    }

    public var isRunning: Bool { running.load(ordering: .acquiring) }

    /// Queues audio for separation. Never blocks. Both channels at 44.1 kHz.
    public func push(left: UnsafePointer<Float>, right: UnsafePointer<Float>, frames: Int) {
        if !running.load(ordering: .relaxed) || frames <= 0 { return }
        input.write(left: left, right: right, count: frames)
        parker.unpark()
    }

    public func push(left: [Float], right: [Float], frames: Int) {
        precondition(frames <= left.count && frames <= right.count, "push past the end of the source")
        left.withUnsafeBufferPointer { l in
            right.withUnsafeBufferPointer { r in push(left: l.baseAddress!, right: r.baseAddress!, frames: frames) }
        }
    }

    // ------------------------------------------------------------------------

    private func runSession() {
        let stream: LiveGateStream
        do {
            stream = try LiveGateStream.open(env: OrtEnvironment.getEnvironment(), modelFile: modelFile, threads: threads)
        } catch {
            setStatus(.failed(message: "SpectraGate live could not be loaded: \(messageOf(error))"))
            running.store(false, ordering: .releasing)
            return
        }
        do {
            try loop(stream)
        } catch {
            setStatus(.failed(message: "SpectraGate live stopped: \(messageOf(error))"))
        }
        running.store(false, ordering: .releasing)
    }

    private func loop(_ stream: LiveGateStream) throws {
        let hop = LiveGate.hop
        let chunk = 4096
        let planar = floats(2 * chunk)
        let low = floats(hop)
        defer {
            planar.deallocate()
            low.deallocate()
        }
        // One pitch filter chain per stem, by `Stem.ordinal`.
        let filters = Stem.allCases.map { StemSeparator.pitchFilter($0) }
        let order = LiveGate.stems.map(\.ordinal)

        var readPos = input.written
        var skips = 0
        setStatus(.running(load: 0, skips: 0, msPerHop: 0))
        var busyNs = 0.0
        var framesDone: Int64 = 0
        var load: Float = 0
        var msPerFrame: Float = 0
        var lastReport = nanoTime()

        while running.load(ordering: .relaxed) {
            var backlog = input.written - readPos
            if backlog > Int64(maxBacklog) {
                // Behind by more than we are willing to show late: on to the present, keeping the model's memory.
                readPos = input.written - Int64(hop)
                skips += 1
                // The frames whose window straddles the jump, and the overlap-add after them, are not to be measured.
                _cleanFrom.store(stems[0].written + Int64(LiveGate.latency + LiveGate.nFft), ordering: .releasing)
                setStatus(.running(load: load, skips: skips, msPerHop: msPerFrame))
                backlog = input.written - readPos
            }
            if backlog < Int64(hop) {
                parker.park(nanos: LiveGateSeparator.parkNs)
                continue
            }
            let n = Int(min(backlog, Int64(chunk)))
            if !input.readPlanar(from: readPos, count: n, into: planar.baseAddress!) {
                readPos = input.written - Int64(hop)
                continue
            }
            readPos += Int64(n)

            stream.style = songStyle
            let before = stream.frame
            let t0 = nanoTime()
            // readPlanar lays the n left samples first and the n right ones straight after them.
            try stream.feed(left: planar.baseAddress!, right: planar.baseAddress! + n, count: n) { out, count in
                for (i, o) in order.enumerated() {
                    let src = out + i * count
                    stems[o].write(src, offset: 0, count: count)
                    for j in 0..<count {
                        var v = Double(src[j])
                        for f in filters[o] { v = f.process(v) }
                        low[j] = Float(v)
                    }
                    pitched[o].write(low.baseAddress!, offset: 0, count: count)
                }
                onHop?(stems[0].written)
            }
            let work = nanoTime() - t0
            let frames = stream.frame - before
            if frames > 0 {
                busyNs += Double(work)
                framesDone += frames
                hooks.onWork(workNanos: work, audioNanos: frames * LiveGateSeparator.frameNanos)
            }

            let now = nanoTime()
            if now - lastReport >= LiveGateSeparator.reportNs && framesDone > 0 {
                let audioNs = Double(framesDone * Int64(hop)) * 1e9 / Double(LiveGate.sampleRate)
                let instant = Float(busyNs / audioNs)
                load = load == 0 ? instant : load * 0.6 + instant * 0.4
                msPerFrame = Float(busyNs / Double(framesDone) / 1e6)
                setStatus(.running(load: load, skips: skips, msPerHop: msPerFrame))
                busyNs = 0
                framesDone = 0
                lastReport = now
            }
        }
    }

    /// How late the picture may fall before the worker skips to the present: 150 ms, as StemgenRT's.
    public static let maxBacklogFrames = 6_615
    /// Output not yet worth measuring at the start: the model's 46 ms plus the first frames hearing silence.
    public static let warmupFrames = 4_410
    private static let parkNs: Int64 = 2_000_000
    private static let frameNanos = Int64(LiveGate.hop) * 1_000_000_000 / Int64(LiveGate.sampleRate)
    private static let reportNs: Int64 = 500_000_000
}
