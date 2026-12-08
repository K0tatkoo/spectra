import Foundation

/// File mode: the whole song read ahead of the playhead — its tempo, the tempo
/// over time, and every beat. `song_tempo`, `tempo_curve`, `track_beats` and
/// `analyse_song` in tools/tempo/tempo.py.
///
/// A two-minute song takes well under a second (onsets are most of it).
public struct SongTempo: Sendable {
    /// The whole song's tempo (DJ count) and the other count.
    public let tempo: TempoEstimate
    /// The tempo over time: a value a second, at the window centres.
    public let curveSeconds: [Double]
    public let curveBpm: [Double]
    public let curveConfidence: [Double]
    /// Every beat, in seconds from the start.
    public let beatSeconds: [Double]

    /// Onsets for a whole mono signal.
    public static func onsets(_ x: UnsafeBufferPointer<Float>, sampleRate: Int) -> (rows: [Float], fps: Double) {
        let o = TempoOnsets(sampleRate: sampleRate)
        var rows: [Float] = []
        rows.reserveCapacity((x.count / o.hop + 1) * TempoOnsets.width)
        o.push(x) { rows.append(contentsOf: $0) }
        return (rows, o.fps)
    }

    /// Reads a whole song.
    public static func analyse(_ x: UnsafeBufferPointer<Float>, sampleRate: Int, params: TempoParams = TempoParams()) -> SongTempo {
        let (rows, fps) = onsets(x, sampleRate: sampleRate)
        return rows.withUnsafeBufferPointer { analyse(onsets: $0, fps: fps, params: params) }
    }

    /// Reads a whole song from its onset rows.
    public static func analyse(onsets env: UnsafeBufferPointer<Float>, fps: Double, params p: TempoParams = TempoParams()) -> SongTempo {
        let n = env.count / TempoOnsets.width
        var math = TempoMath(p, fps: fps)
        let win = pyRound(p.windowSeconds * fps)
        let hop = pyRound(fps)

        // the tempo: the autocorrelation averaged over a window every second
        // (the comb is linear, so this equals averaging the tempograms)
        var r: [Double]
        if n <= win {
            r = math.acf(env, from: 0, rows: n)
        } else {
            r = [Double](repeating: 0, count: win)
            var count = 0
            var s = 0
            while s <= n - win {
                let a = math.acf(env, from: s, rows: win)
                for i in 0..<win { r[i] += a[i] }
                count += 1
                s += hop
            }
            for i in 0..<win { r[i] /= Double(count) }
        }
        let est = math.choose(math.combScores(r), activity: tempoActivity(env, from: 0, rows: n))

        // the tempo over time
        let curve = tempoCurve(env, rows: n, fps: fps, math: &math, win: win, hop: hop)
        var bpm = curve.bpm
        for i in 0..<bpm.count {               // keep the curve at the song's count
            if bpm[i] > est.bpm * 1.41 { bpm[i] *= 0.5 } else if bpm[i] < est.bpm / 1.41 { bpm[i] *= 2 }
        }

        // the beats, a local period at every frame
        var period = [Double](repeating: 60 * fps / est.bpm, count: n)
        if curve.seconds.count > 1 {
            for t in 0..<n { period[t] = 60 * fps / interp(Double(t) / fps, curve.seconds, bpm) }
        }
        let o = tempoBeatCurve(env, from: 0, rows: n, fps: fps)
        let beats = trackBeats(o, period).map { Double($0) / fps }
        return SongTempo(tempo: est, curveSeconds: curve.seconds, curveBpm: bpm,
                         curveConfidence: curve.confidence, beatSeconds: beats)
    }

    /// A tempogram every second, then the path through them (Viterbi) that best
    /// follows each window's peaks while paying `stepCost` per octave of drift
    /// and `jumpCost` for a sudden change (a DJ transition, a new section).
    static func tempoCurve(_ env: UnsafeBufferPointer<Float>, rows n: Int, fps: Double, math: inout TempoMath,
                           win: Int, hop: Int, stepCost: Double = 30, jumpCost: Double = 4, band: Double = 0.05)
        -> (seconds: [Double], bpm: [Double], confidence: [Double]) {
        let g = Tempo.grid
        let G = g.count
        var starts: [Int] = []
        var s0 = 0
        while s0 < max(1, n - win + 1) { starts.append(s0); s0 += hop }
        let pr = math.prior.map { log($0 + 1e-6) }
        var S: [[Double]] = []
        var conf: [Double] = []
        for s in starts {
            let rows = min(win, n - s)
            let sc = math.combScores(math.acf(env, from: s, rows: rows))
            S.append(sc)
            conf.append(sc.max()! - median(sc))
        }
        let E: [[Double]] = S.map { sc in
            let m = max(1e-9, sc.max()!)
            return (0..<G).map { log(max(sc[$0] / m, 1e-3)) + pr[$0] }
        }
        let B = pyRound(log1p(band) / Tempo.gridStep)
        let perStep = stepCost * Tempo.gridStep / log(2.0)
        var V = E[0]
        var back = [[Int32]](repeating: [Int32](repeating: 0, count: G), count: S.count)
        for w in 1..<max(1, S.count) {
            var best = [Double](repeating: -.infinity, count: G)
            var arg = [Int32](repeating: 0, count: G)
            for d in -B...B {                      // np.roll(V, d): src[i] = V[i - d]
                let cost = perStep * Double(Swift.abs(d))
                for i in 0..<G {
                    let j = i - d
                    if j < 0 || j >= G { continue }
                    let src = V[j] - cost
                    if src > best[i] { best[i] = src; arg[i] = Int32(j) }
                }
            }
            var jmax = 0
            for j in 1..<G where V[j] > V[jmax] { jmax = j }
            let jump = V[jmax] - jumpCost
            for i in 0..<G where jump > best[i] { best[i] = jump; arg[i] = Int32(jmax) }
            for i in 0..<G { V[i] = best[i] + E[w][i] }
            back[w] = arg
        }
        var path = [Int](repeating: 0, count: S.count)
        var last = 0
        for j in 1..<G where V[j] > V[last] { last = j }
        path[S.count - 1] = last
        if S.count > 1 {
            for w in stride(from: S.count - 1, to: 0, by: -1) { path[w - 1] = Int(back[w][path[w]]) }
        }
        let secs = starts.map { (Double($0) + Double(win) / 2) / fps }
        let bpm = (0..<S.count).map { math.refine(S[$0], path[$0]) }
        return (secs, bpm, conf)
    }

    /// Beat frames by dynamic programming (Ellis 2007): each frame's best chain
    /// of beats, where a beat's predecessor should sit one local period back.
    static func trackBeats(_ o: [Double], _ period: [Double], tightness: Double = 100) -> [Int] {
        let n = o.count
        if n == 0 { return [] }
        var score = o
        var back = [Int](repeating: -1, count: n)
        for t in 0..<n {
            let P = period[t]
            let lo = pyRound(Double(t) - 2 * P), hi = pyRound(Double(t) - P / 2)
            if hi <= 0 { continue }
            var bestV = -Double.infinity, bestTau = -1
            for tau in max(0, lo)..<hi {
                let l = log(Double(t - tau) / P)
                let v = score[tau] - tightness * l * l
                if v > bestV { bestV = v; bestTau = tau }
            }
            score[t] = o[t] + bestV
            back[t] = bestTau
        }
        let P = period[n - 1]
        var t = max(0, n - pyRound(P))
        for k in max(0, n - pyRound(P))..<n where score[k] > score[t] { t = k }
        var beats: [Int] = []
        while t >= 0 {
            beats.append(t)
            t = back[t]
        }
        return beats.reversed()
    }
}

/// np.interp: linear, held at the ends.
func interp(_ x: Double, _ xs: [Double], _ ys: [Double]) -> Double {
    if x <= xs[0] { return ys[0] }
    if x >= xs[xs.count - 1] { return ys[ys.count - 1] }
    var lo = 0, hi = xs.count - 1
    while hi - lo > 1 {
        let mid = (lo + hi) / 2
        if xs[mid] <= x { lo = mid } else { hi = mid }
    }
    let f = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + f * (ys[hi] - ys[lo])
}
