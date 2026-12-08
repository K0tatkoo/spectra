import Accelerate
import Foundation

/// Steps 2–4 of the tempo tracker, shared by live mode (`TempoTracker`) and file
/// mode (`TempoSong`). A port of tools/tempo/tempo.py; its README has the
/// method and what it measured (GiantSteps 87 % right count / 95 % right up to
/// an octave, GTZAN 72 / 92, Ballroom 75 / 95).
///
/// 2. Periodicity: each onset group over the newest 8 s is high-passed (0.5 s),
///    Hann-windowed and autocorrelated; the four normalised autocorrelations
///    are averaged, so a song whose pulse is all in the hats counts as much as
///    one whose pulse is all in the kick.
/// 3. Tempo: every tempo on a 0.2 % log grid from 40 to 250 BPM is scored by the
///    autocorrelation at 1–6 beats plus half a beat — a pulse train, which
///    dotted and triplet periods fail at the half beat.
/// 4. The count: half and double time score alike, so which one to show is a
///    convention. Spectra shows the DJ one (drum & bass 174, dubstep 140,
///    hip-hop 90): a preference for 76–178 BPM, falling off outside. The other
///    count is offered beside it.
public enum Tempo {
    public static let bpmLo = 40.0
    public static let bpmHi = 250.0
    public static let gridStep = 0.002
    /// Below this confidence: "no steady beat" (right under half the time there).
    public static let noBeatConfidence = 0.03
    /// At or above: a confident reading (right ~95 % of the time).
    public static let goodConfidence = 0.08
    /// Rises per unit of level below which there is nothing to beat (a held chord sits near 0.001).
    public static let minActivity = 0.003

    /// The log grid of tempos, 917 of them.
    public static let grid: [Double] = {
        let n = Int(floor(log(bpmHi / bpmLo) / gridStep)) + 1
        return (0..<n).map { bpmLo * exp(gridStep * Double($0)) }
    }()

    public static func gridIndex(_ bpm: Double) -> Int {
        pyRound(log(bpm / bpmLo) / gridStep)
    }
}

public struct TempoParams: Sendable {
    public var windowSeconds = 8.0
    public var highpassSeconds = 0.5
    /// Weight of the autocorrelation at 1, 2, … beats.
    public var comb: [Double] = [1, 1, 1, 1, 1, 1]
    public var groupWeights: [Double] = [1, 1, 1, 1]
    /// The DJ count's preferred range, BPM.
    public var plateauLo = 76.0
    public var plateauHi = 178.0
    /// Gaussian fall-off outside it, in octaves.
    public var falloffOctaves = 0.18
    /// Weight of the autocorrelation at half a beat.
    public var subBeat = 1.0
    // live mode
    public var updateSeconds = 0.5
    public var smoothSeconds = 4.0
    /// Bonus for staying near the tempo on screen, within holdWidth of it.
    public var hold = 0.15
    public var holdWidth = 0.03
    public var clockSeconds = 0.1
    public var clockLookSeconds = 6.0
    public var clockPull = 0.5

    public init() {}
}

/// One reading: the tempo, the other count (half or double), and how sure.
public struct TempoEstimate: Sendable, Equatable {
    public var bpm: Double
    public var other: Double
    /// The tempogram's peak over its median.
    public var confidence: Double
    /// Rises per unit of level over the window.
    public var activity: Double

    public var steady: Bool { confidence >= Tempo.noBeatConfidence && activity >= Tempo.minActivity }
    public var confident: Bool { steady && confidence >= Tempo.goodConfidence }
}

/// The maths, on onset rows of `TempoOnsets.width` floats.
struct TempoMath {
    let p: TempoParams
    let fps: Double
    let prior: [Double]
    private var fft: DoubleFft?
    private var re: [Double] = [], im: [Double] = []

    init(_ p: TempoParams, fps: Double) {
        self.p = p
        self.fps = fps
        let lo = log2(p.plateauLo), hi = log2(p.plateauHi)
        prior = Tempo.grid.map { g in
            let lg = log2(g)
            let d = max(0, max(lo - lg, lg - hi))
            return exp(-0.5 * (d / p.falloffOctaves) * (d / p.falloffOctaves))
        }
    }

    /// The average normalised autocorrelation of the groups' onset curves.
    /// `env` is rows × width, row-major; uses `rows` rows from `from`.
    mutating func acf(_ env: UnsafeBufferPointer<Float>, from: Int, rows n: Int) -> [Double] {
        let nfft = 1 << Int(ceil(log2(Double(2 * n))))
        if fft?.size != nfft {
            fft = DoubleFft(size: nfft)
            re = [Double](repeating: 0, count: nfft)
            im = [Double](repeating: 0, count: nfft)
        }
        var total = [Double](repeating: 0, count: n)
        var wsum = 0.0
        let hp = pyRound(p.highpassSeconds * fps)
        var e = [Double](repeating: 0, count: n)
        for g in 0..<4 {
            let gw = p.groupWeights[g]
            if gw == 0 { continue }
            for t in 0..<n { e[t] = Double(env[(from + t) * TempoOnsets.width + g]) }
            let avg = movingAverage(e, hp)
            for t in 0..<n {
                // np.hanning(n + 2)[1:-1]
                let w = 0.5 - 0.5 * cos(2 * Double.pi * Double(t + 1) / Double(n + 1))
                re[t] = (e[t] - avg[t]) * w
                im[t] = 0
            }
            for t in n..<nfft { re[t] = 0; im[t] = 0 }
            fft!.transform(&re, &im)
            for k in 0..<nfft {
                re[k] = re[k] * re[k] + im[k] * im[k]
                im[k] = 0
            }
            fft!.transform(&re, &im)       // the power spectrum is even, so forward = inverse × N
            let r0 = re[0]
            if r0 <= 1e-12 * Double(nfft) { continue }
            for t in 0..<n { total[t] += gw * re[t] / r0 }
            wsum += gw
        }
        if wsum > 0 { for t in 0..<n { total[t] /= wsum } }
        return total
    }

    /// The pulse-train score of every tempo on the grid.
    func combScores(_ r: [Double]) -> [Double] {
        let g = Tempo.grid
        var s = [Double](repeating: 0, count: g.count)
        let n = r.count
        func at(_ lag: Double) -> Double {
            if !(lag < Double(n - 1)) { return 0 }
            let i = Int(floor(lag))
            let f = lag - Double(i)
            return r[i] * (1 - f) + r[i + 1] * f
        }
        for j in 0..<g.count {
            let beat = 60.0 * fps / g[j]
            var v = 0.0
            for (k, a) in p.comb.enumerated() where a != 0 { v += a * at(Double(k + 1) * beat) }
            if p.subBeat != 0 { v += p.subBeat * at(0.5 * beat) }
            s[j] = v
        }
        let norm = p.comb.reduce(0, +) + p.subBeat
        for j in 0..<s.count { s[j] /= norm }
        return s
    }

    /// The estimate at grid index `i` of `scores`: refined tempo, the other count, confidence.
    func estimate(_ scores: [Double], at i: Int, activity: Double) -> TempoEstimate {
        let g = Tempo.grid
        let bpm = refine(scores, i)
        var best: (Double, Double)? = nil
        for f in [0.5, 2.0] {
            let t = bpm * f
            if t >= Tempo.bpmLo && t <= Tempo.bpmHi {
                let j = Tempo.gridIndex(t)
                let lo = max(0, j - 3), hi = min(g.count, j + 4)
                var jj = lo
                for k in lo..<hi where scores[k] > scores[jj] { jj = k }
                let c = (scores[jj], refine(scores, jj))
                if best == nil || c.0 > best!.0 || (c.0 == best!.0 && c.1 > best!.1) { best = c }
            }
        }
        return TempoEstimate(bpm: bpm, other: best?.1 ?? bpm, confidence: scores[i] - median(scores), activity: activity)
    }

    /// The best tempo with the DJ preference.
    func choose(_ scores: [Double], activity: Double) -> TempoEstimate {
        var i = 0, best = -Double.infinity
        for j in 0..<scores.count {
            let v = max(scores[j], 0) * prior[j]
            if v > best { best = v; i = j }
        }
        return estimate(scores, at: i, activity: activity)
    }

    func refine(_ s: [Double], _ i: Int) -> Double {
        let g = Tempo.grid
        if i > 0 && i < s.count - 1 {
            let a = s[i - 1], b = s[i], c = s[i + 1]
            let den = a - 2 * b + c
            if den < 0 { return g[i] * exp(Tempo.gridStep * 0.5 * (a - c) / den) }
        }
        return g[i]
    }
}

// MARK: - shared helpers

/// The rises per unit of level over rows [from, from + n): near zero for a held chord.
func tempoActivity(_ env: UnsafeBufferPointer<Float>, from: Int, rows n: Int) -> Double {
    var rise = 0.0, level = 0.0
    for t in from..<(from + n) {
        let r = env[t * TempoOnsets.width..<(t * TempoOnsets.width + 4)]
        rise += Double(r.reduce(Float(0), +))
        level += Double(env[t * TempoOnsets.width + 4])
    }
    return (rise / Double(n)) / max(1e-9, level / Double(n))
}

/// One onset curve for placing beats: the four groups, each scaled to unit
/// spread, summed, high-passed over half a second, rectified and scaled.
func tempoBeatCurve(_ env: UnsafeBufferPointer<Float>, from: Int, rows n: Int, fps: Double,
                    weights: [Double] = [1, 1, 1, 1]) -> [Double] {
    var o = [Double](repeating: 0, count: n)
    for g in 0..<4 {
        var mean = 0.0
        for t in 0..<n { mean += Double(env[(from + t) * TempoOnsets.width + g]) }
        mean /= Double(n)
        var v = 0.0
        for t in 0..<n {
            let d = Double(env[(from + t) * TempoOnsets.width + g]) - mean
            v += d * d
        }
        let sd = max(1e-9, (v / Double(n)).squareRoot())
        for t in 0..<n { o[t] += weights[g] * Double(env[(from + t) * TempoOnsets.width + g]) / sd }
    }
    let avg = movingAverage(o, pyRound(0.5 * fps))
    for t in 0..<n { o[t] = max(0, o[t] - avg[t]) }
    var mean = 0.0
    for v in o { mean += v }
    mean /= Double(n)
    var v2 = 0.0
    for v in o { v2 += (v - mean) * (v - mean) }
    let sd = max(1e-9, (v2 / Double(n)).squareRoot())
    return o.map { $0 / sd }
}

/// A centred moving average over `n` values with the ends held (the
/// reference's `_movavg`: np.pad(mode="edge") then a box filter).
func movingAverage(_ x: [Double], _ n: Int) -> [Double] {
    if n <= 1 || x.isEmpty { return x }
    let left = n / 2
    let count = x.count
    func at(_ i: Int) -> Double { x[min(max(i, 0), count - 1)] }
    var out = [Double](repeating: 0, count: count)
    var sum = 0.0
    for j in 0..<n { sum += at(j - left) }
    out[0] = sum / Double(n)
    if count > 1 {
        for i in 1..<count {
            sum += at(i - left + n - 1) - at(i - left - 1)
            out[i] = sum / Double(n)
        }
    }
    return out
}

func median(_ x: [Double]) -> Double {
    let s = x.sorted()
    let n = s.count
    if n == 0 { return 0 }
    return n % 2 == 1 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2])
}

/// A double-precision complex FFT (vDSP), forward and unscaled like `Fft`.
final class DoubleFft {
    let size: Int
    private let log2n: vDSP_Length
    private let setup: FFTSetupD

    init(size: Int) {
        precondition(size >= 2 && size & (size - 1) == 0)
        self.size = size
        log2n = vDSP_Length(size.trailingZeroBitCount)
        setup = vDSP_create_fftsetupD(log2n, FFTRadix(kFFTRadix2))!
    }

    deinit { vDSP_destroy_fftsetupD(setup) }

    func transform(_ re: inout [Double], _ im: inout [Double]) {
        re.withUnsafeMutableBufferPointer { r in
            im.withUnsafeMutableBufferPointer { i in
                var split = DSPDoubleSplitComplex(realp: r.baseAddress!, imagp: i.baseAddress!)
                vDSP_fft_zipD(setup, &split, 1, log2n, FFTDirection(kFFTDirection_Forward))
            }
        }
    }
}
