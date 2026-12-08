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
        /// Live bars: beats per bar, and a beat (its uptime) with its place in the bar, 0 = beat 1.
        var barPerBar: Int?
        var barRefUptime: Double?
        var barRefPos: Int?
        /// A file's bars: beats per bar, the index of a beat 1 among `song.beatSeconds`, and the
        /// listener's own shift of the 1.
        var songBars: SongBars?
    }

    struct SongBars: Sendable {
        var perBar: Int
        var first: Int
        var shift = 0

        /// Where beat `i` of the song falls in its bar, 0 = beat 1.
        func position(_ i: Int) -> Int { (((i - first) % perBar + perBar) % perBar + shift) % perBar }
    }

    private struct LiveState {
        var tracker: TempoTracker?
        var bars: LiveBars?
        /// The newest seconds of sound, for the bars' beat-long stretches.
        var ring: AudioRing?
        /// The tempo the listener set the 1 at; a new tempo forgets it.
        var lockBpm: Double?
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
    private let songBox = Mutex<(url: URL?, song: SongTempo?, bars: SongBars?)>((nil, nil, nil))
    private var songTask: Task<Void, Never>?

    /// Live graph length.
    static let historySeconds = 300.0

    // ---- analysis thread ---------------------------------------------------------

    /// A new capture at `sampleRate`, `latency` seconds behind the sound.
    func begin(sampleRate: Int, latency: Double) {
        let t = TempoTracker(sampleRate: sampleRate)
        t.recordBeats = true
        let b = LiveBars(sampleRate: sampleRate)
        lock.withLock {
            live = LiveState(tracker: t, bars: b, ring: AudioRing(capacity: sampleRate * Self.ringSeconds),
                             rate: sampleRate, samples: 0, readUptime: 0, latency: latency,
                             reading: Reading(listening: true))
        }
    }

    static let ringSeconds = 6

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
            s.ring?.write(x, count)
            s.samples += count
            s.readUptime = now
            var r = s.reading
            if let bars = s.bars, let ring = s.ring {
                let hop = Double(t.onsets.hop)
                // the sound between two frames, from what the ring still holds
                let audio: (Double, Double) -> [Float] = { a, b in ring.slice(Int(a * hop), Int(b * hop)) }
                for b in t.drainBeats() {
                    guard let period = t.clock.period else { continue }
                    bars.tick(frame: b, period: period, audio: audio, onsetAt: { t.onsetAt($0) })
                }
                if bars.locked, let lb = s.lockBpm, let e = t.current, Swift.abs(e.bpm / lb - 1) > 0.08 {
                    bars.reset()
                    s.lockBpm = nil
                }
                if let shown = bars.shown, let last = bars.last, let pos = bars.position(bars.count) {
                    r.barPerBar = shown.perBar
                    r.barRefUptime = now - (Double(s.samples) - last * hop) / Double(s.rate) - s.latency
                    r.barRefPos = pos
                } else {
                    r.barPerBar = nil
                    r.barRefUptime = nil
                    r.barRefPos = nil
                }
            }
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
        songBox.withLock { $0 = (url, nil, nil) }
        guard let url else { return }
        songTask = Task.detached(priority: .utility) { [weak self] in
            guard let (song, rows, fps) = Self.read(url) else { return }
            if Task.isCancelled { return }
            self?.songBox.withLock { if $0.url == url { $0.song = song } }
            // the bars: a second pass over the file, a beat at a time
            guard let bars = Self.readBars(url, song: song, rows: rows, fps: fps), !Task.isCancelled else { return }
            self?.songBox.withLock { if $0.url == url { $0.bars = bars } }
        }
    }

    /// Decodes the whole file to mono, a second at a time, straight into onsets.
    private static func read(_ url: URL) -> (SongTempo, [Float], Double)? {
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
        let song = rows.withUnsafeBufferPointer { SongTempo.analyse(onsets: $0, fps: onsets.fps) }
        return (song, rows, onsets.fps)
    }

    /// Beats per bar and beat 1 for a read song: the sound of every beat (decoded again, a second at
    /// a time) and the kick and snare on it.
    private static func readBars(_ url: URL, song: SongTempo, rows: [Float], fps: Double) -> SongBars? {
        let beats = song.beatSeconds
        guard song.tempo.steady, beats.count >= 8, let file = try? AVAudioFile(forReading: url) else { return nil }
        let format = file.processingFormat
        let rate = Int(format.sampleRate.rounded())
        let chunk = AVAudioFrameCount(rate)
        guard let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: chunk) else { return nil }
        let channels = Int(format.channelCount)
        let spectra = BeatSpectra(sampleRate: rate)
        let diffs = zip(beats.dropFirst(), beats).map { $0 - $1 }.sorted()
        let period = diffs.count % 2 == 1 ? diffs[diffs.count / 2] : 0.5 * (diffs[diffs.count / 2 - 1] + diffs[diffs.count / 2])
        var pending: [Float] = []          // mono samples from `pendingStart` on
        var pendingStart = 0
        var decoded = 0
        var out: [BeatSpectrum] = []
        for i in beats.indices {
            if Task.isCancelled { return nil }
            let a = beats[i], b = i + 1 < beats.count ? beats[i + 1] : a + period
            let i0 = Int(a * Double(rate)), i1 = Int(b * Double(rate))
            while decoded < i1 && file.framePosition < file.length {
                do { try file.read(into: buf, frameCount: chunk) } catch { return nil }
                let n = Int(buf.frameLength)
                if n == 0 { break }
                guard let data = buf.floatChannelData else { return nil }
                for j in 0..<n {
                    var v: Float = 0
                    for c in 0..<channels { v += data[c][j] }
                    pending.append(v / Float(channels))
                }
                decoded += n
            }
            let lo = max(0, i0 - pendingStart), hi = max(lo, min(pending.count, min(decoded, i1) - pendingStart))
            out.append(pending.withUnsafeBufferPointer { spectra.analyse(UnsafeBufferPointer(rebasing: $0[lo..<hi])) })
            // keep from the next beat on
            if i + 1 < beats.count {
                let next = Int(beats[i + 1] * Double(rate))
                let drop = min(pending.count, max(0, next - pendingStart))
                pending.removeFirst(drop)
                pendingStart += drop
            }
        }
        let ks = rows.withUnsafeBufferPointer { e in beats.map { Bars.onsetAt(e, frame: Int(($0 * fps).rounded(.toNearestOrEven))) } }
        let r = BarFinder.find(out, kick: ks.map(\.kick), snare: ks.map(\.snare))
        return SongBars(perBar: r.perBar, first: r.first)
    }

    // ---- the listener's 1 -------------------------------------------------------

    /// The listener says the beat heard at `uptime` (live) is a 1.
    func setLiveOne(at uptime: Double) {
        lock.withLock {
            guard let bars = live.bars, bars.shown != nil, let ref = live.reading.barRefUptime,
                  let p = live.reading.period, p > 0 else { return }
            let k = bars.count + Int(((uptime - ref) / p).rounded())
            bars.setOne(k)
            live.lockBpm = live.tracker?.current?.bpm
        }
    }

    /// The listener says the beat of the read song nearest `seconds` is a 1.
    func setSongOne(at seconds: Double) {
        songBox.withLock { box in
            guard var b = box.bars, let beats = box.song?.beatSeconds, !beats.isEmpty else { return }
            var index = 0
            for i in beats.indices where Swift.abs(beats[i] - seconds) < Swift.abs(beats[index] - seconds) { index = i }
            b.shift = 0
            b.shift = (b.perBar - b.position(index)) % b.perBar
            box.bars = b
        }
    }

    // ---- UI ----------------------------------------------------------------------

    /// The current reading. A file read through gives the song's own; the rest is live.
    func reading() -> Reading {
        var r = lock.withLock { live.reading }
        let (song, bars) = songBox.withLock { ($0.song, $0.bars) }
        r.song = song
        r.songBars = bars
        return r
    }
}

/// The newest samples, by their index in the stream. Used under TempoHub's lock.
final class AudioRing {
    let capacity: Int
    private let buf: UnsafeMutableBufferPointer<Float>
    private var head = 0
    /// Samples written so far.
    private(set) var total = 0

    init(capacity: Int) {
        self.capacity = capacity
        buf = .allocate(capacity: capacity)
        buf.initialize(repeating: 0)
    }

    deinit { buf.deallocate() }

    func write(_ x: UnsafePointer<Float>, _ n: Int) {
        for i in 0..<n {
            buf[head] = x[i]
            head = head + 1 == capacity ? 0 : head + 1
        }
        total += n
    }

    /// Samples [s0, s1) of the stream, cut to what is still held.
    func slice(_ s0: Int, _ s1: Int) -> [Float] {
        let lo = max(s0, max(0, total - capacity)), hi = min(s1, total)
        if hi <= lo { return [] }
        return (lo..<hi).map { buf[((head - (total - $0)) % capacity + capacity) % capacity] }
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

    /// The index of the newest beat at or before `seconds`.
    func beatIndex(atOrBefore seconds: Double) -> Int? {
        var lo = 0, hi = beatSeconds.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if beatSeconds[mid] <= seconds { lo = mid + 1 } else { hi = mid }
        }
        return lo > 0 ? lo - 1 : nil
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
