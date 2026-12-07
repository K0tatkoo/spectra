import AVFoundation
import Foundation
import OnnxRuntimeBindings
import SpectraCore
import Synchronization

/// SpectraGate over one file, separated ahead of the playhead on a worker thread.
///
/// The worker decodes the whole file once (resampled to 44.1 kHz stereo), then separates it in 4 s chunks
/// that start every 3 s, crossfaded over the 1 s they share exactly as train/tools/separate.py does. It
/// always takes the first chunk not done at or after the playhead, so a seek is answered from where it
/// lands; once everything after the playhead is done it goes back for what lies before. Each stem is kept
/// as mono Float16 for the whole song (a four-minute song: about 106 MB), so nothing is separated twice.
///
/// The Stems page reads it through `read`, at the player's own position. The worker only works while
/// `active`: the app turns it on as soon as a song is picked, playing or paused, on whichever page, so the
/// song is ready by the time the Stems page is opened. Given `playhead`, the worker follows the player
/// itself, so a seek while paused still moves where it separates next.
///
/// `start`, `stop`, `setActive`, `want`, `read` and `status` may be called from any thread.
public final class GateFileStems: @unchecked Sendable {

    public enum Status: Sendable, Equatable {
        case idle
        case loading
        /// `done`: share of the song separated, 0...1. `speed`: seconds of music per second of work
        /// (above 1 it keeps ahead of playback). `ahead`: whether the chunk under the playhead is ready.
        case running(done: Float, speed: Float, ahead: Bool)
        case failed(message: String)
    }

    public let fileURL: URL
    private let modelFile: URL
    private let threads: Int
    private let hooks: any StemWorkerHooks
    /// Where the player is, in 44.1 kHz frames, read by the worker before it picks each chunk. Nil: only `want`.
    private let follow: (@Sendable () -> Int64)?

    /// The kind of music the lanes are routed for (`StemRouting`). A different one is a new separation: `restyled`.
    public let style: SongStyle

    public init(fileURL: URL, modelFile: URL, threads: Int = 2, hooks: any StemWorkerHooks = .none,
                playhead: (@Sendable () -> Int64)? = nil, style: SongStyle = .any) {
        self.fileURL = fileURL
        self.modelFile = modelFile
        self.threads = threads
        self.hooks = hooks
        self.follow = playhead
        self.style = style
    }

    /// The same file, to be separated again for another kind of music.
    public func restyled(_ style: SongStyle) -> GateFileStems {
        GateFileStems(fileURL: fileURL, modelFile: modelFile, threads: threads, hooks: hooks, playhead: follow, style: style)
    }

    deinit { stop() }

    // ---- state shared with the readers -----------------------------------------

    private let statusBox = Mutex<Status>(.idle)
    public var status: Status { statusBox.withLock { $0 } }
    private func setStatus(_ s: Status) { statusBox.withLock { $0 = s } }

    /// The song's length at 44.1 kHz, once decoded; 0 before.
    private let _length = Atomic<Int64>(0)
    public var length: Int64 { _length.load(ordering: .acquiring) }

    /// Per chunk, whether its span [k·step, (k+1)·step) — to the end for the last — is final. The worker
    /// writes a chunk's samples, then sets its flag under the lock; a reader checks the flags under the
    /// same lock before it reads the samples, so it never sees a half-written chunk.
    private let doneBox = Mutex<[Bool]>([])
    private var stems: [UnsafeMutableBufferPointer<Float16>] = []

    private let _playhead = Atomic<Int64>(0)
    private let _active = Atomic<Bool>(false)
    private let running = Atomic<Bool>(false)
    private let parker = Parker()
    private var finished: DispatchSemaphore?

    /// Where the player is, in 44.1 kHz frames: the worker separates from here on.
    public func want(_ frame: Int64) {
        if _playhead.exchange(max(0, frame), ordering: .relaxed) / Int64(Gate.step) != frame / Int64(Gate.step) {
            parker.unpark()
        }
    }

    /// Work only while on: from the moment a song is picked, while Settings choose SpectraGate.
    public func setActive(_ on: Bool) {
        if _active.exchange(on, ordering: .relaxed) != on && on { parker.unpark() }
    }

    public func start() {
        if running.load(ordering: .acquiring) { return }
        running.store(true, ordering: .releasing)
        setStatus(.loading)
        let done = DispatchSemaphore(value: 0)
        finished = done
        let thread = Thread { [self] in
            hooks.onStart()
            run()
            hooks.onStop()
            done.signal()
        }
        thread.name = "spectra-gate"
        thread.qualityOfService = .utility
        thread.start()
    }

    /// Stops the worker and waits for it. What it separated stays readable.
    public func stop() {
        guard running.exchange(false, ordering: .acquiringAndReleasing) else { return }
        parker.unpark()
        _ = finished?.wait(timeout: .now() + 10)
        finished = nil
    }

    /// Copies `count` mono samples of `stem` starting at 44.1 kHz frame `from` into `dst`. Returns false,
    /// writing nothing, unless every chunk they touch is final. Past the end of the song reads as silence.
    public func read(_ stem: Stem, from: Int64, count: Int, into dst: UnsafeMutablePointer<Float>) -> Bool {
        guard let s = Gate.stems.firstIndex(of: stem) else { return false }
        let len = length
        if len == 0 || count <= 0 { return false }
        let a = max(0, from), b = min(len, from + Int64(count))
        if a < b {
            let first = chunkOf(a), last = chunkOf(b - 1)
            let ready = doneBox.withLock { d in (first...last).allSatisfy { $0 < d.count && d[$0] } }
            if !ready { return false }
        }
        let src = stems[s]
        for i in 0..<count {
            let f = from + Int64(i)
            dst[i] = f >= 0 && f < len ? Float(src[Int(f)]) : 0
        }
        return true
    }

    /// Whether the samples around `frame` are final.
    public func isReady(at frame: Int64) -> Bool {
        let len = length
        if len == 0 { return false }
        let k = chunkOf(min(max(0, frame), len - 1))
        return doneBox.withLock { k < $0.count && $0[k] }
    }

    // ---- the worker ------------------------------------------------------------

    private var chunks = 0

    /// The chunk whose final span holds `frame`.
    private func chunkOf(_ frame: Int64) -> Int {
        min(Int(frame / Int64(Gate.step)), max(0, chunks - 1))
    }

    private func run() {
        let left: [Float], right: [Float]
        do {
            (left, right) = try decode(fileURL)
        } catch {
            setStatus(.failed(message: "The file could not be read for separation: \(messageOf(error))"))
            running.store(false, ordering: .releasing)
            return
        }
        let len = left.count
        chunks = len <= Gate.chunk ? 1 : (len - Gate.chunk + Gate.step - 1) / Gate.step + 1
        stems = Gate.stems.map { _ in
            let b = UnsafeMutableBufferPointer<Float16>.allocate(capacity: max(1, len))
            b.initialize(repeating: 0)
            return b
        }
        doneBox.withLock { $0 = [Bool](repeating: false, count: chunks) }
        _length.store(Int64(len), ordering: .releasing)

        let session: GateSession
        do {
            session = try GateSession.open(env: try OrtEnvironment.getEnvironment(), modelFile: modelFile, threads: threads)
            session.style = style
        } catch {
            setStatus(.failed(message: "The SpectraGate model could not be loaded: \(messageOf(error))"))
            running.store(false, ordering: .releasing)
            return
        }

        let n = Gate.chunk, fade = Gate.fade
        let inL = UnsafeMutablePointer<Float>.allocate(capacity: n)
        let inR = UnsafeMutablePointer<Float>.allocate(capacity: n)
        let out = Gate.stems.map { _ in UnsafeMutablePointer<Float>.allocate(capacity: n) }
        defer {
            inL.deallocate()
            inR.deallocate()
            out.forEach { $0.deallocate() }
        }
        // Each chunk's last second, by the chunk it fades into, until that one is separated: up to four kept.
        var tails: [Int: [[Float]]] = [:]
        var tailOrder: [Int] = []
        var workNs = 0.0, audioNs = 0.0
        var speed: Float = 0
        setStatus(.running(done: 0, speed: 0, ahead: false))

        while running.load(ordering: .relaxed) {
            if let follow { _playhead.store(max(0, follow()), ordering: .relaxed) }
            guard _active.load(ordering: .relaxed), let k = nextChunk() else {
                publish(speed)
                parker.park(nanos: 200_000_000)
                continue
            }
            let start = k * Gate.step
            let have = max(0, min(n, len - start))
            left.withUnsafeBufferPointer { l in inL.update(from: l.baseAddress! + start, count: have) }
            right.withUnsafeBufferPointer { r in inR.update(from: r.baseAddress! + start, count: have) }
            if have < n {
                (inL + have).update(repeating: 0, count: n - have)
                (inR + have).update(repeating: 0, count: n - have)
            }
            let t0 = nanoTime()
            do {
                try session.separate(left: inL, right: inR, into: out)
            } catch {
                setStatus(.failed(message: "SpectraGate stopped: \(messageOf(error))"))
                break
            }
            let work = nanoTime() - t0
            hooks.onWork(workNanos: work, audioNanos: Int64(Gate.step) * 1_000_000_000 / Int64(Gate.sampleRate))
            workNs += Double(work)
            audioNs += Double(Gate.step) * 1e9 / Double(Gate.sampleRate)
            speed = Float(audioNs / max(workNs, 1))

            let isLast = k == chunks - 1
            let doneNext = doneBox.withLock { k + 1 < $0.count && $0[k + 1] }
            let head = tails.removeValue(forKey: k)
            tailOrder.removeAll { $0 == k }
            for (s, buf) in out.enumerated() {
                let dst = stems[s]
                // The first second: crossfaded with the chunk before, when its tail is at hand.
                let finalEnd = isLast ? have : min(Gate.step, have)
                for i in 0..<finalEnd {
                    var v = buf[i]
                    if i < fade, let head {
                        let up = Float(i + 1) / Float(fade + 1)
                        v = head[s][i] * (1 - up) + v * up
                    }
                    dst[start + i] = Float16(v)
                }
                if isLast { continue }
                // The last second fades into the next chunk: into what is already there, or kept for it.
                let tailCount = min(fade, max(0, have - Gate.step))
                if doneNext {
                    for i in 0..<tailCount {
                        let up = Float(i + 1) / Float(fade + 1)
                        let at = start + Gate.step + i
                        dst[at] = Float16(Float(dst[at]) * up + buf[Gate.step + i] * (1 - up))
                    }
                }
            }
            if !isLast && !doneNext {
                tails[k + 1] = out.map { Array(UnsafeBufferPointer(start: $0 + Gate.step, count: fade)) }
                tailOrder.append(k + 1)
                if tailOrder.count > 4 { tails.removeValue(forKey: tailOrder.removeFirst()) }
            }
            doneBox.withLock { $0[k] = true }
            publish(speed)
        }
        running.store(false, ordering: .releasing)
    }

    private func publish(_ speed: Float) {
        if case .failed = status { return }
        let (count, here) = doneBox.withLock { d -> (Int, Bool) in
            let k = chunkOf(_playhead.load(ordering: .relaxed))
            return (d.filter { $0 }.count, k < d.count && d[k])
        }
        setStatus(.running(done: chunks == 0 ? 0 : Float(count) / Float(chunks), speed: speed, ahead: here))
    }

    /// The first chunk not done at or after the playhead's, else the first not done at all.
    private func nextChunk() -> Int? {
        let from = chunkOf(_playhead.load(ordering: .relaxed))
        return doneBox.withLock { d -> Int? in
            if let k = d[from...].firstIndex(of: false) { return k }
            return d.firstIndex(of: false)
        }
    }

    /// The whole file as 44.1 kHz stereo floats (a mono file on both sides).
    private func decode(_ url: URL) throws -> ([Float], [Float]) {
        let file = try AVAudioFile(forReading: url)
        let inFormat = file.processingFormat
        guard let src = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: AVAudioFrameCount(file.length)) else {
            throw StemsError("no memory for the decoded file")
        }
        try file.read(into: src)
        guard let outFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(Gate.sampleRate),
                                            channels: 2, interleaved: false) else {
            throw StemsError("no 44.1 kHz format")
        }
        let ratio = Double(Gate.sampleRate) / inFormat.sampleRate
        let capacity = AVAudioFrameCount(Double(src.frameLength) * ratio) + 4096
        guard let converter = AVAudioConverter(from: inFormat, to: outFormat),
              let dst = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: capacity) else {
            throw StemsError("cannot convert this file to 44.1 kHz")
        }
        if inFormat.channelCount == 1 { converter.channelMap = [0, 0] }
        converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
        final class Once { var given = false }
        let once = Once()
        var convError: NSError?
        let status = converter.convert(to: dst, error: &convError) { _, outStatus in
            // The whole file in one go, then the end.
            if once.given {
                outStatus.pointee = .endOfStream
                return nil
            }
            once.given = true
            outStatus.pointee = .haveData
            return src
        }
        if status == .error { throw convError ?? StemsError("conversion to 44.1 kHz failed") }
        let frames = Int(dst.frameLength)
        guard let ch = dst.floatChannelData else { throw StemsError("no samples after conversion") }
        return (Array(UnsafeBufferPointer(start: ch[0], count: frames)), Array(UnsafeBufferPointer(start: ch[1], count: frames)))
    }
}
