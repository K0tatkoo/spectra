import Foundation
import Synchronization

/// One song's separated stems, stereo at 44.1 kHz, as Float16: what the Stems page draws (as mono) and what
/// the player plays (`StemPlayer`). A four-minute song is about 212 MB.
///
/// One worker writes it a span at a time and marks each span final once written (`markDone`); readers only
/// read spans marked final. The marks only ever go from not final to final, so what a reader once saw as
/// final stays so. The render thread reads it too, and never waits: `allDoneNoWait`.
public final class StemTracks: @unchecked Sendable {
    /// In storage order: `Gate.stems` for SpectraGate.
    public let stems: [Stem]
    /// Frames per channel.
    public let length: Int
    /// Frames per span: the unit marked final. The last span runs on to the end.
    public let span: Int
    public let spans: Int
    /// (stem, channel, frame), zero until written. calloc'd: pages cost memory only once written.
    private let samples: UnsafeMutablePointer<Float16>
    private let done: Mutex<[Bool]>

    /// `spans`: how many, the last running to the end; by default as many as `span` needs.
    public init(stems: [Stem], length: Int, span: Int, spans: Int? = nil) {
        self.stems = stems
        self.length = max(1, length)
        self.span = span
        self.spans = max(1, spans ?? (max(1, length) + span - 1) / span)
        let count = stems.count * 2 * self.length
        guard let raw = calloc(count, MemoryLayout<Float16>.stride) else { fatalError("no memory for the stems") }
        samples = raw.bindMemory(to: Float16.self, capacity: count)
        done = Mutex([Bool](repeating: false, count: self.spans))
    }

    deinit { free(samples) }

    /// Channel `channel` (0 left, 1 right) of the stem at `index` in `stems`: `length` samples.
    public func channel(_ index: Int, _ channel: Int) -> UnsafeMutablePointer<Float16> {
        samples + (index * 2 + channel) * length
    }

    /// The span holding `frame` (clamped to the song).
    public func spanOf(_ frame: Int) -> Int { min(max(0, frame) / span, spans - 1) }

    public func markDone(_ k: Int) { done.withLock { $0[k] = true } }

    public func isDone(_ k: Int) -> Bool { done.withLock { k >= 0 && k < $0.count && $0[k] } }

    /// Whether spans `first...last` are all final.
    public func allDone(_ first: Int, _ last: Int) -> Bool {
        done.withLock { d in first <= last && (first...last).allSatisfy { $0 >= 0 && $0 < d.count && d[$0] } }
    }

    /// `allDone` for the render thread: nil, rather than a wait, if the worker is marking a span this instant.
    public func allDoneNoWait(_ first: Int, _ last: Int) -> Bool? {
        done.withLockIfAvailable { d in first <= last && (first...last).allSatisfy { $0 >= 0 && $0 < d.count && d[$0] } }
    }

    public var doneCount: Int { done.withLock { $0.filter { $0 }.count } }

    /// The first span not final at or after `from`, else the first not final at all; nil when all are.
    public func nextUndone(from: Int) -> Int? {
        done.withLock { d -> Int? in
            if from < d.count, let k = d[from...].firstIndex(of: false) { return k }
            return d.firstIndex(of: false)
        }
    }

    /// Copies `count` mono samples (the two channels averaged) of the stem at `index` from frame `from` into
    /// `dst`. Returns false, writing nothing, unless every span they touch is final. Past the end reads as silence.
    public func readMono(_ index: Int, from: Int64, count: Int, into dst: UnsafeMutablePointer<Float>) -> Bool {
        if count <= 0 { return false }
        let len = Int64(length)
        let a = max(0, from), b = min(len, from + Int64(count))
        if a < b && !allDone(spanOf(Int(a)), spanOf(Int(b - 1))) { return false }
        let l = channel(index, 0), r = channel(index, 1)
        for i in 0..<count {
            let f = from + Int64(i)
            dst[i] = f >= 0 && f < len ? 0.5 * (Float(l[Int(f)]) + Float(r[Int(f)])) : 0
        }
        return true
    }
}

/// Where a song's stems turn up: empty while the file is still being decoded, then its `StemTracks`, set
/// once. Readable from any thread; the render thread reads it without a lock or a retain.
public final class StemFeed: @unchecked Sendable {
    private let held = Mutex<StemTracks?>(nil)
    private let raw = Atomic<UnsafeRawPointer?>(nil)

    public init(_ tracks: StemTracks? = nil) {
        if let tracks { publish(tracks) }
    }

    /// Sets the tracks, once: they stay as long as the feed does.
    public func publish(_ tracks: StemTracks) {
        held.withLock { $0 = tracks }
        raw.store(UnsafeRawPointer(Unmanaged.passUnretained(tracks).toOpaque()), ordering: .releasing)
    }

    public var tracks: StemTracks? { held.withLock { $0 } }

    /// The render thread's way in: no lock, no retain, valid for as long as the feed lives.
    fileprivate func withTracks<R>(_ body: (StemTracks) -> R) -> R? {
        guard let p = raw.load(ordering: .acquiring) else { return nil }
        return Unmanaged<StemTracks>.fromOpaque(p)._withUnsafeGuaranteedRef(body)
    }
}

/// Plays a song's separated stems in place of the song itself, from inside the player's own render
/// callback: what is chosen in `solo` is heard, the rest is not, and with nothing chosen the song plays
/// untouched. Changes glide over `rampMs`, so switching never clicks.
///
/// The stems are 44.1 kHz; a file at another rate is read between their samples through a windowed sinc
/// (`prepare`; on the real song 48 kHz comes back 72 dB under it, where Catmull-Rom managed 42). Where a
/// stem is not separated yet — just after a seek past what the worker has done — the chosen stems are
/// silent rather than the whole song.
///
/// `render` runs on the render thread and never allocates, locks or waits; everything else may be called
/// from any other thread.
public final class StemPlayer: @unchecked Sendable {
    /// The stems in `StemTracks` order.
    public let stems: [Stem]
    private let rampMs: Double
    /// Which stems are heard, one bit per index in `stems`; 0: the song itself.
    private let heard = Atomic<Int>(0)
    private let source = Mutex<StemFeed?>(nil)
    private let raw = Atomic<UnsafeRawPointer?>(nil)

    // The render thread's own state.
    private var gainMix: Float = 1
    private let gains: UnsafeMutablePointer<Float>
    private var gainReady: Float = 0
    /// Spans known final in the tracks at `knownTracks`: once final, always final.
    private var knownTracks: UnsafeRawPointer?
    private var knownFirst = 0, knownLast = -1

    /// Reading between the stems' samples: `taps` of a Kaiser-windowed sinc, in `phases` steps between
    /// two samples (linear between steps), for the one file rate `kernelRate`.
    private static let taps = 16, phases = 512
    private var kernel: UnsafeMutablePointer<Float>?
    private var kernelRate = 0.0

    public init(stems: [Stem] = Gate.stems, rampMs: Double = 10) {
        self.stems = stems
        self.rampMs = rampMs
        gains = .allocate(capacity: stems.count)
        gains.initialize(repeating: 0, count: stems.count)
    }

    deinit {
        gains.deallocate()
        kernel?.deallocate()
    }

    /// Readies the player for a file at `fileRate`, once, before it plays: a 16-tap Kaiser-windowed sinc
    /// (β 8) cut at the lower of the two rates' Nyquists, tabled. A 44.1 kHz file needs nothing; another rate
    /// without it falls back to Catmull-Rom.
    public func prepare(fileRate: Double) {
        guard fileRate != Double(Gate.sampleRate), kernel == nil else { return }
        let taps = Self.taps, phases = Self.phases, half = taps / 2
        let c = min(1, fileRate / Double(Gate.sampleRate))
        func i0(_ x: Double) -> Double {
            var sum = 1.0, term = 1.0, k = 1.0
            while term > 1e-12 * sum {
                term *= (x / (2 * k)) * (x / (2 * k))
                sum += term
                k += 1
            }
            return sum
        }
        let beta = 8.0, norm = i0(beta)
        let table = UnsafeMutablePointer<Float>.allocate(capacity: (phases + 1) * taps)
        for j in 0...phases {
            let t = Double(j) / Double(phases)
            for k in 0..<taps {
                let x = Double(k - half + 1) - t
                let u = x / Double(half)
                let w = u * u < 1 ? i0(beta * (1 - u * u).squareRoot()) / norm : 0
                let sinc = x == 0 ? 1 : sin(.pi * c * x) / (.pi * c * x)
                table[j * taps + k] = Float(c * sinc * w)
            }
        }
        kernel = table
        kernelRate = fileRate
    }

    /// The stems heard instead of the song; empty, or all of them, plays the song itself.
    public var solo: Set<Stem> {
        get {
            let m = heard.load(ordering: .relaxed)
            return Set(stems.indices.filter { m & (1 << $0) != 0 }.map { stems[$0] })
        }
        set {
            var m = 0
            for (i, s) in stems.enumerated() where newValue.contains(s) { m |= 1 << i }
            // All of them is the song: play it as it is, not rebuilt from its parts.
            if m == (1 << stems.count) - 1 { m = 0 }
            heard.store(m, ordering: .relaxed)
        }
    }

    /// The song whose stems are played; nil: none, so only the song itself can be heard. The one before is
    /// let go two seconds later, off this thread, once no render can still be reading it.
    public func setSource(_ feed: StemFeed?) {
        let old = source.withLock { s -> StemFeed? in
            let o = s
            s = feed
            return o
        }
        raw.store(feed.map { UnsafeRawPointer(Unmanaged.passUnretained($0).toOpaque()) }, ordering: .releasing)
        if let old, old !== feed {
            DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 2) { withExtendedLifetime(old) {} }
        }
    }

    /// Render thread. Replaces the song in `left` (and `right`; nil for a mono file) with the stems chosen,
    /// for `frames` frames. `fileFrame`: the frame of the file the first one is, at the file's own rate
    /// `fileRate`; nil when that is not known (paused, or just after a seek), which silences the stems.
    /// `fileLength`: the file's length at that rate; past it, with `loops`, the song starts over.
    public func render(left: UnsafeMutablePointer<Float>, right: UnsafeMutablePointer<Float>?, frames: Int,
                       fileFrame: Double?, fileRate: Double, fileLength: Int64, loops: Bool) {
        let mask = heard.load(ordering: .relaxed)
        let count = stems.count
        if mask == 0 && gainMix == 1 && (0..<count).allSatisfy({ gains[$0] == 0 }) {
            #if DEBUG || targetEnvironment(simulator)
            if checkClock { checkClock(left, frames, fileFrame, fileRate, fileLength, loops) }
            #endif
            return
        }
        if let p = raw.load(ordering: .acquiring) {
            Unmanaged<StemFeed>.fromOpaque(p)._withUnsafeGuaranteedRef { feed in
                let done: Void? = feed.withTracks { tracks in
                    mix(tracks, mask, left, right, frames, fileFrame, fileRate, fileLength, loops)
                }
                if done == nil { mix(nil, mask, left, right, frames, fileFrame, fileRate, fileLength, loops) }
            }
        } else {
            mix(nil, mask, left, right, frames, fileFrame, fileRate, fileLength, loops)
        }
    }

    private func mix(_ tracks: StemTracks?, _ mask: Int, _ left: UnsafeMutablePointer<Float>,
                     _ right: UnsafeMutablePointer<Float>?, _ frames: Int, _ fileFrame: Double?,
                     _ fileRate: Double, _ fileLength: Int64, _ loops: Bool) {
        let count = stems.count
        let step = Float(1 / max(1, rampMs * fileRate / 1000))
        let toMix: Float = mask == 0 ? 1 : 0
        let ratio = Double(Gate.sampleRate) / fileRate
        let length = Double(max(1, fileLength))
        let table = kernelRate == fileRate ? kernel : nil
        // Whether the stems can be read for this whole callback: known place, final spans.
        var usable = false
        var start = 0.0
        if let tracks, let at = fileFrame {
            start = loops ? at.truncatingRemainder(dividingBy: length) : at
            if start < 0 { start += length }
            usable = ready(tracks, from: start, frames: frames, ratio: ratio, length: length, loops: loops)
        }
        if !usable { gainReady = 0 }
        for i in 0..<frames {
            gainMix += max(-step, min(step, toMix - gainMix))
            var sumL: Float = 0, sumR: Float = 0
            if usable { gainReady = min(1, gainReady + step) }
            var f = start + Double(i)
            if f >= length && loops { f -= length }
            let p = f * ratio
            for s in 0..<count {
                let target: Float = mask & (1 << s) != 0 ? 1 : 0
                let g = gains[s] + max(-step, min(step, target - gains[s]))
                gains[s] = g
                guard usable, g != 0, let tracks else { continue }
                let w = g * gainReady
                let (l, r) = StemPlayer.sample(tracks, s, at: p, table)
                sumL += w * l
                sumR += w * r
            }
            if let right {
                left[i] = gainMix * left[i] + sumL
                right[i] = gainMix * right[i] + sumR
            } else {
                // A mono file: each stem's two channels, averaged.
                left[i] = gainMix * left[i] + 0.5 * (sumL + sumR)
            }
        }
    }

    #if DEBUG || targetEnvironment(simulator)
    /// Debug builds: with nothing picked, measures how far the song is from the sum of its stems at the
    /// frames the player believes it is playing. Right, that is the stems' own rounding (about −60 dB);
    /// a sample off, far more. Read with `takeClockCheck` (racy, for a log line).
    public var checkClock = false
    private var clockErr = 0.0, clockRef = 0.0, clockFrames = 0

    public func takeClockCheck() -> (dB: Double, seconds: Double)? {
        guard clockFrames > 0, clockRef > 0 else { return nil }
        let r = (10 * log10(max(clockErr, 1e-30) / clockRef), Double(clockFrames) / Double(Gate.sampleRate))
        clockErr = 0; clockRef = 0; clockFrames = 0
        return r
    }

    private func checkClock(_ left: UnsafeMutablePointer<Float>, _ frames: Int, _ fileFrame: Double?,
                            _ fileRate: Double, _ fileLength: Int64, _ loops: Bool) {
        guard let at = fileFrame, let p = raw.load(ordering: .acquiring) else { return }
        Unmanaged<StemFeed>.fromOpaque(p)._withUnsafeGuaranteedRef { feed in
            _ = feed.withTracks { tracks in
                let ratio = Double(Gate.sampleRate) / fileRate, length = Double(max(1, fileLength))
                var start = loops ? at.truncatingRemainder(dividingBy: length) : at
                if start < 0 { start += length }
                guard ready(tracks, from: start, frames: frames, ratio: ratio, length: length, loops: loops) else { return }
                for i in 0..<frames {
                    var f = start + Double(i)
                    if f >= length && loops { f -= length }
                    var sum: Float = 0
                    let table = kernelRate == fileRate ? kernel : nil
                    for s in 0..<stems.count { sum += StemPlayer.sample(tracks, s, at: f * ratio, table).0 }
                    let d = Double(left[i] - sum)
                    clockErr += d * d
                    clockRef += Double(left[i]) * Double(left[i])
                }
                clockFrames += frames
            }
        }
    }
    #endif

    /// Whether every span the callback reads — with the interpolator's neighbours — is final.
    private func ready(_ tracks: StemTracks, from start: Double, frames: Int, ratio: Double, length: Double,
                       loops: Bool) -> Bool {
        let half = Self.taps / 2
        let first = Int((start * ratio).rounded(.down)) - half
        let endFrame = start + Double(frames - 1)
        if loops && endFrame >= length {
            // Across the loop's seam: the end of the song, then its start.
            let last = Int(((endFrame - length) * ratio).rounded(.down)) + half + 1
            return spansReady(tracks, first, tracks.length - 1) && spansReady(tracks, 0, last)
        }
        let last = Int((endFrame * ratio).rounded(.down)) + half + 1
        if first >= tracks.length { return true } // past the end: silence, which is ready
        return spansReady(tracks, first, min(last, tracks.length - 1))
    }

    private func spansReady(_ tracks: StemTracks, _ fromFrame: Int, _ toFrame: Int) -> Bool {
        let a = tracks.spanOf(fromFrame), b = tracks.spanOf(toFrame)
        let key = UnsafeRawPointer(Unmanaged.passUnretained(tracks).toOpaque())
        if key == knownTracks && a >= knownFirst && b <= knownLast { return true }
        guard tracks.allDoneNoWait(a, b) == true else { return false }
        if key == knownTracks && a <= knownLast + 1 && b >= knownFirst - 1 {
            knownFirst = min(knownFirst, a)
            knownLast = max(knownLast, b)
        } else {
            knownTracks = key
            knownFirst = a
            knownLast = b
        }
        return true
    }

    /// Stem `s`'s two channels at 44.1 kHz position `p`: the samples themselves on them; between them the
    /// windowed sinc in `table`, or Catmull-Rom without one; silence outside the song.
    @inline(__always)
    private static func sample(_ tracks: StemTracks, _ s: Int, at p: Double,
                               _ table: UnsafeMutablePointer<Float>?) -> (Float, Float) {
        let i = Int(p.rounded(.down))
        let td = p - Double(i)
        let l = tracks.channel(s, 0), r = tracks.channel(s, 1), n = tracks.length
        if td == 0 { return i >= 0 && i < n ? (Float(l[i]), Float(r[i])) : (0, 0) }
        if let table {
            let taps = Self.taps
            let jf = td * Double(Self.phases)
            let j0 = min(Int(jf), Self.phases - 1)
            let a = Float(jf - Double(j0))
            let row0 = table + j0 * taps, row1 = row0 + taps
            let base = i - taps / 2 + 1
            var sl: Float = 0, sr: Float = 0
            if base >= 0 && base + taps <= n {
                for k in 0..<taps {
                    let w = row0[k] + a * (row1[k] - row0[k])
                    sl += w * Float(l[base + k])
                    sr += w * Float(r[base + k])
                }
            } else {
                for k in 0..<taps where base + k >= 0 && base + k < n {
                    let w = row0[k] + a * (row1[k] - row0[k])
                    sl += w * Float(l[base + k])
                    sr += w * Float(r[base + k])
                }
            }
            return (sl, sr)
        }
        let t = Float(td)
        @inline(__always) func at(_ c: UnsafeMutablePointer<Float16>, _ k: Int) -> Float { k >= 0 && k < n ? Float(c[k]) : 0 }
        @inline(__always) func cubic(_ c: UnsafeMutablePointer<Float16>) -> Float {
            let y0 = at(c, i - 1), y1 = at(c, i), y2 = at(c, i + 1), y3 = at(c, i + 2)
            return y1 + 0.5 * t * (y2 - y0 + t * (2 * y0 - 5 * y1 + 4 * y2 - y3 + t * (3 * (y1 - y2) + y3 - y0)))
        }
        return (cubic(l), cubic(r))
    }
}
