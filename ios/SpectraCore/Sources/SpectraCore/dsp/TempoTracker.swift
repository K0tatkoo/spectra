import Foundation

/// Live tempo, for the mic and other apps: `LiveTracker` and `BeatClock` in
/// tools/tempo/tempo.py.
///
/// Every `updateSeconds` it scores the newest `windowSeconds` of onsets, averages
/// that with the earlier scores (time constant `smoothSeconds`), and gives a
/// small bonus to the tempo already on screen, so the count doesn't flip
/// between 87 and 174 from one update to the next. Measured on the test sets,
/// it is about as right after 20 s as file mode is over the whole song, and the
/// number on screen changes ~0.6 times a minute. A new song's tempo takes over
/// 5–8 s after it starts.
///
/// The beat flash runs off `beatClock`, which re-aligns to the onsets every
/// `clockSeconds`.
///
/// Not thread safe; the analysis thread owns it. Readers on other threads get
/// `TempoReading`s.
public final class TempoTracker {
    public let params: TempoParams
    public let onsets: TempoOnsets
    public var fps: Double { onsets.fps }

    /// The newest estimate (nil until 4 s of sound).
    public private(set) var current: TempoEstimate?
    /// Frames seen so far (the stream clock the beats are in).
    public private(set) var framesSeen = 0
    /// Every estimate with its time in seconds of stream (bounded: the newest `historyLimit`).
    public private(set) var history: [(seconds: Double, estimate: TempoEstimate)] = []
    public var historyLimit = 7200            // an hour at one every 0.5 s
    /// Beat frames the clock ticked on (kept only when `recordBeats`, for tests).
    public private(set) var beats: [Double] = []
    public var recordBeats = false
    public let clock: BeatClock

    private var math: TempoMath
    private let win: Int, step: Int, clockStep: Int, keep: Int
    /// The onset rows, newest last, `keep` of them at most (a ring, unrolled on read).
    private var ring: [Float]
    private var ringRows = 0, ringHead = 0
    private var flat: [Float]
    private var avg: [Double]?
    private var shown: Double?

    public init(sampleRate: Int, params: TempoParams = TempoParams()) {
        self.params = params
        onsets = TempoOnsets(sampleRate: sampleRate)
        let fps = onsets.fps
        math = TempoMath(params, fps: fps)
        win = pyRound(params.windowSeconds * fps)
        step = pyRound(params.updateSeconds * fps)
        clockStep = pyRound(params.clockSeconds * fps)
        clock = BeatClock(fps: fps, lookSeconds: params.clockLookSeconds, pull: params.clockPull)
        keep = max(win, clock.look)
        ring = [Float](repeating: 0, count: keep * TempoOnsets.width)
        flat = [Float](repeating: 0, count: keep * TempoOnsets.width)
    }

    /// Feeds mono samples at the tracker's sample rate.
    public func push(_ x: UnsafeBufferPointer<Float>) {
        onsets.push(x) { row in self.frame(row) }
    }

    /// The beats ticked since the last call (stream frames); needs `recordBeats`.
    public func drainBeats() -> [Double] {
        let b = beats
        beats.removeAll(keepingCapacity: true)
        return b
    }

    /// Kick and snare on stream frame `frame`, from the onset rows still held (for `LiveBars`).
    public func onsetAt(_ frame: Int) -> (kick: Double, snare: Double) {
        unroll()
        let rows = ringRows
        return flat.withUnsafeBufferPointer {
            Bars.onsetAt(UnsafeBufferPointer(rebasing: $0[0..<(rows * TempoOnsets.width)]), frame: frame, start: framesSeen - rows)
        }
    }

    /// Forgets everything (a new source).
    public func reset() {
        ringRows = 0; ringHead = 0; framesSeen = 0
        avg = nil; shown = nil; current = nil
        history.removeAll(); beats.removeAll()
        clock.next = nil; clock.period = nil
    }

    /// Seconds of stream until the next beat after `frame`, and the beat period, or nil.
    public func nextBeat() -> (frame: Double, period: Double)? {
        guard let c = current, c.steady, let n = clock.next, let p = clock.period else { return nil }
        return (n, p)
    }

    private func frame(_ row: UnsafeBufferPointer<Float>) {
        let w = TempoOnsets.width
        for j in 0..<w { ring[ringHead * w + j] = row[j] }
        ringHead = (ringHead + 1) % keep
        ringRows = min(ringRows + 1, keep)
        framesSeen += 1
        let now = framesSeen
        if now % step == 0 && min(ringRows, win) >= win / 2 {      // 4 s before the first guess
            update()
        }
        if now % clockStep == 0, let c = current, c.steady {
            unroll()
            let o = flat.withUnsafeBufferPointer { tempoBeatCurve($0, from: 0, rows: ringRows, fps: fps) }
            clock.update(o, now: now, bpm: c.bpm)
        }
        if let c = current, c.steady, var next = clock.next, let period = clock.period {
            while next < Double(now) {
                if recordBeats { beats.append(next) }
                next += period
            }
            clock.next = next
        }
    }

    /// Copies the ring into `flat`, oldest first.
    private func unroll() {
        let w = TempoOnsets.width
        let start = (ringHead - ringRows + keep) % keep
        for r in 0..<ringRows {
            let src = ((start + r) % keep) * w
            for j in 0..<w { flat[r * w + j] = ring[src + j] }
        }
    }

    private func update() {
        unroll()
        let n = min(ringRows, win)
        let from = ringRows - n
        let (s, act) = flat.withUnsafeBufferPointer { f in
            (math.combScores(math.acf(f, from: from, rows: n)), tempoActivity(f, from: from, rows: n))
        }
        let a = exp(-params.updateSeconds / params.smoothSeconds)
        if var v = avg {
            for j in 0..<v.count { v[j] = a * v[j] + (1 - a) * s[j] }
            avg = v
        } else {
            avg = s
        }
        let g = Tempo.grid
        var i = 0, best = -Double.infinity
        let hw = log1p(params.holdWidth)
        for j in 0..<g.count {
            var v = max(avg![j], 0) * math.prior[j]
            if let sh = shown {
                let d = log(g[j] / sh) / hw
                v *= 1 + params.hold * exp(-0.5 * d * d)
            }
            if v > best { best = v; i = j }
        }
        let e = math.estimate(avg!, at: i, activity: act)
        shown = e.steady ? e.bpm : nil
        if !e.steady { clock.next = nil }
        current = e
        history.append((Double(framesSeen) / fps, e))
        if history.count > historyLimit { history.removeFirst(history.count - historyLimit) }
    }
}

/// The live beat flash: a clock that ticks once a beat, pulled into phase with
/// the music at every update. `update` finds where the beats of the newest
/// seconds fall (a comb over the onset curve, recent beats counting most); the
/// clock moves `pull` of the way there, so one smeared beat can't make it jump.
/// Measured: ~70 % of its ticks land within 70 ms of a hand-tapped beat (file
/// mode, which sees the whole song, ~80 %).
public final class BeatClock {
    public let fps: Double
    public let look: Int
    public let pull: Double
    /// Stream frame of the next beat, and the beat period in frames.
    public var next: Double?
    public var period: Double?

    public init(fps: Double, lookSeconds: Double, pull: Double) {
        self.fps = fps
        look = pyRound(lookSeconds * fps)
        self.pull = pull
    }

    /// `curve` is the beat curve ending at frame `now` (exclusive).
    public func update(_ curve: [Double], now: Int, bpm: Double) {
        let P = 60.0 * fps / bpm
        let o = curve.count > look ? Array(curve[(curve.count - look)...]) : curve
        let n = o.count
        if Double(n) < 2 * P { return }
        let count = Int(ceil(P / 0.25))                 // np.arange(0, P, 0.25)
        var score = [Double](repeating: 0, count: count)
        var k = 0
        while true {
            let lastPos = Double(n - 1) - Double(count - 1) * 0.25 - Double(k) * P
            if lastPos < 0 { break }
            let weight = exp(-Double(k) * P / (2.0 * fps))
            for q in 0..<count {
                let pos = Double(n - 1) - Double(q) * 0.25 - Double(k) * P
                if pos < 0 { continue }
                let i = Int(floor(pos))
                let fr = pos - Double(i)
                let nx = min(i + 1, n - 1)
                score[q] += weight * (o[i] * (1 - fr) + o[nx] * fr)
            }
            k += 1
        }
        var best = 0
        for q in 1..<count where score[q] > score[best] { best = q }
        let last = Double(now) - 1 - Double(best) * 0.25
        let measuredNext = last + P * ceil((Double(now) - last) / P)
        guard var nx = next, let per = period, Swift.abs(P / per - 1) <= 0.04 else {
            next = measuredNext
            period = P
            return
        }
        period = P
        while nx < Double(now) { nx += P }
        var err = (measuredNext - nx + P / 2).truncatingRemainder(dividingBy: P)
        if err < 0 { err += P }                          // Python's %: the result takes P's sign
        err -= P / 2
        next = nx + pull * err
    }
}
