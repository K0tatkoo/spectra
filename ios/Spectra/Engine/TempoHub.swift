import AVFoundation
import Foundation
import Synchronization
import SpectraCore

/// The tempo the player bar shows and the beat it flashes on, for whatever is
/// heard: SpectraCore's `TempoTracker` live (the mic, other apps, and a file
/// until it has been read), and for a file `SongTempo`, the whole song read
/// ahead in the background — its tempo, its tempo over time, and every beat.
///
/// The analysis thread feeds it; the UI reads `reading(...)`, a copy, on any
/// thread. Beat times are on the `ProcessInfo.systemUptime` clock (live) or the
/// file's own (a file), so the flash can be placed at display time.
final class TempoHub: @unchecked Sendable {

    struct Point: Sendable {
        let seconds: Double
        let bpm: Double
        let steady: Bool
    }

    /// What the UI reads.
    struct Reading: Sendable {
        /// The newest estimate; nil until there have been ~4 s of sound.
        var estimate: TempoEstimate?
        /// Live: the beats, as an uptime one fell or will fall on and the period, both seconds.
        var beatAt: Double?
        var period: Double?
        /// Live: the estimates so far (stream seconds), for the tempo-over-time graph.
        var history: [Point] = []
        /// A file, once read: everything about it.
        var song: SongTempo?
        var listening = false
    }

    private struct LiveState {
        var tracker: TempoTracker?
        var rate = 48000
        var samples = 0               // pushed into the tracker
        var readUptime = 0.0          // when the newest block arrived
        var latency = 0.0             // capture latency, seconds
        var reading = Reading()
    }

    /// The tracker is a plain class the analysis thread drives, so this is a lock
    /// around a var rather than a Mutex (which would want it Sendable).
    private let lock = NSLock()
    private var live = LiveState()
    private let songBox = Mutex<(url: URL?, song: SongTempo?)>((nil, nil))
    private var songTask: Task<Void, Never>?

    /// Live graph length.
    static let historySeconds = 300.0

    // ---- analysis thread ---------------------------------------------------------

    /// A new capture at `sampleRate`, `latency` seconds behind the sound.
    func begin(sampleRate: Int, latency: Double) {
        let t = TempoTracker(sampleRate: sampleRate)
        lock.withLock {
            live = LiveState(tracker: t, rate: sampleRate, samples: 0, readUptime: 0, latency: latency,
                             reading: Reading(listening: true))
        }
    }

    func end() {
        lock.withLock { live = LiveState() }
    }

    /// Feeds a block of mono samples that arrived just now.
    func feed(_ x: UnsafePointer<Float>, count: Int) {
        let now = ProcessInfo.processInfo.systemUptime
        lock.lock()
        defer { lock.unlock() }
        do {
            guard let t = live.tracker else { return }
            var s = live
            let before = t.history.count
            t.push(UnsafeBufferPointer(start: x, count: count))
            s.samples += count
            s.readUptime = now
            var r = s.reading
            r.estimate = t.current
            if let (frame, period) = t.nextBeat() {
                // frame × hop is the sample the beat falls on; that sample was heard
                // (samples - it) / rate before this block arrived, less the capture's own lag.
                let sample = frame * Double(t.onsets.hop)
                r.beatAt = now - (Double(s.samples) - sample) / Double(s.rate) - s.latency
                r.period = period / t.fps
            } else {
                r.beatAt = nil
                r.period = nil
            }
            if t.history.count != before {
                let from = t.history.last.map { $0.seconds - Self.historySeconds } ?? 0
                r.history = t.history.filter { $0.seconds >= from }.map {
                    Point(seconds: $0.seconds, bpm: $0.estimate.bpm, steady: $0.estimate.steady)
                }
            }
            s.reading = r
            live = s
        }
    }

    // ---- files -------------------------------------------------------------------

    /// Reads `url` in the background (nil: no file). The live tracker covers the
    /// first seconds until it is done.
    func attachFile(_ url: URL?) {
        if let url, songBox.withLock({ $0.url == url && $0.song != nil }) { return }   // read already
        songTask?.cancel()
        songBox.withLock { $0 = (url, nil) }
        guard let url else { return }
        songTask = Task.detached(priority: .utility) { [weak self] in
            guard let song = Self.read(url) else { return }
            if Task.isCancelled { return }
            self?.songBox.withLock { if $0.url == url { $0.song = song } }
        }
    }

    /// Decodes the whole file to mono, a second at a time, straight into onsets.
    private static func read(_ url: URL) -> SongTempo? {
        guard let file = try? AVAudioFile(forReading: url) else { return nil }
        let format = file.processingFormat
        let rate = Int(format.sampleRate.rounded())
        let chunk = AVAudioFrameCount(rate)
        guard let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: chunk) else { return nil }
        let onsets = TempoOnsets(sampleRate: rate)
        var rows: [Float] = []
        rows.reserveCapacity(Int(file.length) / onsets.hop * TempoOnsets.width + 64)
        var mono = [Float](repeating: 0, count: Int(chunk))
        let channels = Int(format.channelCount)
        while file.framePosition < file.length {
            if Task.isCancelled { return nil }
            do { try file.read(into: buf, frameCount: chunk) } catch { return nil }
            let n = Int(buf.frameLength)
            if n == 0 { break }
            guard let data = buf.floatChannelData else { return nil }
            for i in 0..<n {
                var v: Float = 0
                for c in 0..<channels { v += data[c][i] }
                mono[i] = v / Float(channels)
            }
            mono.withUnsafeBufferPointer { m in
                onsets.push(UnsafeBufferPointer(rebasing: m[0..<n])) { rows.append(contentsOf: $0) }
            }
        }
        if rows.count < TempoOnsets.width * 400 { return nil }     // under 4 s: live does better
        return rows.withUnsafeBufferPointer { SongTempo.analyse(onsets: $0, fps: onsets.fps) }
    }

    // ---- UI ----------------------------------------------------------------------

    /// The current reading. A file read through gives the song's own; the rest is live.
    func reading() -> Reading {
        var r = lock.withLock { live.reading }
        r.song = songBox.withLock { $0.song }
        return r
    }
}

extension SongTempo {
    /// The tempo at `seconds` into the song: the song's own unless the curve says
    /// it has moved (a section at another tempo), so a steady song shows one steady number.
    func bpm(at seconds: Double) -> Double {
        guard curveSeconds.count > 1 else { return tempo.bpm }
        let local = interpolate(seconds, curveSeconds, curveBpm)
        return Swift.abs(local / tempo.bpm - 1) < 0.02 ? tempo.bpm : local
    }

    /// The newest beat at or before `seconds`, and the one after it.
    func beats(around seconds: Double) -> (last: Double?, next: Double?) {
        var lo = 0, hi = beatSeconds.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if beatSeconds[mid] <= seconds { lo = mid + 1 } else { hi = mid }
        }
        return (lo > 0 ? beatSeconds[lo - 1] : nil, lo < beatSeconds.count ? beatSeconds[lo] : nil)
    }
}

private func interpolate(_ x: Double, _ xs: [Double], _ ys: [Double]) -> Double {
    if x <= xs[0] { return ys[0] }
    if x >= xs[xs.count - 1] { return ys[ys.count - 1] }
    var lo = 0, hi = xs.count - 1
    while hi - lo > 1 {
        let mid = (lo + hi) / 2
        if xs[mid] <= x { lo = mid } else { hi = mid }
    }
    return ys[lo] + (x - xs[lo]) / (xs[hi] - xs[lo]) * (ys[hi] - ys[lo])
}
