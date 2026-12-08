import Foundation

/// Step 1 of the tempo tracker: onsets. A port of `Onsets` in
/// tools/tempo/tempo.py, which is the reference for everything Tempo*.swift
/// does (tempo is iPhone-first: Android and Windows will port these files, not
/// the other way round, and Tests/SpectraCoreTests/TempoTests.swift checks them
/// against results the Python wrote).
///
/// A 46 ms Hann STFT every 10 ms (100 frames a second at any sample rate),
/// log-spaced bands (6 per octave, 30 Hz to 16 kHz), log-compressed, and each
/// band's rise over the previous frame, where the previous frame is first
/// max-filtered across neighbouring bands (SuperFlux), so vibrato and glides
/// don't count as new notes. The rises are summed into four groups — kick/bass,
/// low mids, high mids (snare crack), hats — and a fifth value is the frame's
/// level, the sum of its log bands, which the steady-beat gate compares the
/// rises with.
///
/// Not thread safe; the analysis thread owns it.
public final class TempoOnsets {
    public static let fpsTarget = 100.0
    public static let windowSeconds = 0.046
    public static let bandsPerOctave = 6
    public static let fLo = 30.0
    public static let fHi = 16000.0
    /// kick/bass | low mids | high mids | hats
    public static let groupEdges: [Double] = [150, 800, 4000]
    public static let logGain: Float = 1000
    /// Values per frame: the four groups' rises, then the level.
    public static let width = 5

    public let sampleRate: Int
    public let hop: Int
    public let fftSize: Int
    /// Frames a second: sampleRate / hop (100.227 at 22.05 kHz).
    public let fps: Double
    /// Each band's centre in Hz (for tests).
    public let bandCentres: [Double]

    private let fft: Fft
    private let window: [Float]
    private let scale: Float
    /// Bands as sparse rows: the first bin and the weights from there.
    private let bandStart: [Int]
    private let bandWeights: [[Float]]
    private let groupOf: [Int]

    private var buf: [Float]
    private var fill: Int
    private var re: [Float]
    private var im: [Float]
    private var mag: [Float]
    private var logb: [Float]
    private var prev: [Float]
    private var hasPrev = false

    public init(sampleRate: Int) {
        self.sampleRate = sampleRate
        hop = pyRound(Double(sampleRate) / TempoOnsets.fpsTarget)
        fftSize = 1 << Int(ceil(log2(TempoOnsets.windowSeconds * Double(sampleRate))))
        let fftSize = self.fftSize
        let size = 1 << Int(ceil(log2(TempoOnsets.windowSeconds * Double(sampleRate))))
        fps = Double(sampleRate) / Double(hop)
        fft = Fft(size: size)
        // np.hanning(N + 1)[:-1]: the periodic Hann window
        let win = (0..<size).map { k in Float(0.5 - 0.5 * cos(2 * Double.pi * Double(k) / Double(size))) }
        window = win
        scale = 2 / win.reduce(0, +)

        let sr = Double(sampleRate)
        let hi = min(TempoOnsets.fHi, sr / 2 * 0.95)
        let bpo = Double(TempoOnsets.bandsPerOctave)
        let n = Int(floor(log2(hi / TempoOnsets.fLo) * bpo))
        let edges = (0..<(n + 2)).map { TempoOnsets.fLo * pow(2.0, Double($0) / bpo) }
        let bins = fftSize / 2 + 1
        var starts: [Int] = [], rows: [[Float]] = [], centres: [Double] = [], lastPeak = -1
        for b in 0..<n {
            let lo = edges[b], c = edges[b + 1], up = edges[b + 2]
            var w = [Double](repeating: 0, count: bins)
            for k in 0..<bins {
                let f = Double(k) * sr / Double(fftSize)
                if f >= lo && f <= c { w[k] = (f - lo) / (c - lo) }
                else if f > c && f <= up { w[k] = (up - f) / (up - c) }
            }
            var sum = w.reduce(0, +)
            if sum == 0 {                     // narrower than a bin: the nearest bin
                w[pyRound(c * Double(fftSize) / sr)] = 1
                sum = 1
            }
            for k in 0..<bins { w[k] /= sum }
            var peak = 0
            for k in 1..<bins where w[k] > w[peak] { peak = k }
            if !rows.isEmpty && peak == lastPeak && w[peak] == 1 { continue }   // the same single bin as below
            guard let first = w.firstIndex(where: { $0 != 0 }), let last = w.lastIndex(where: { $0 != 0 }) else { continue }
            starts.append(first)
            rows.append((first...last).map { Float(w[$0]) })
            centres.append(c)
            lastPeak = peak
        }
        bandStart = starts
        bandWeights = rows
        bandCentres = centres
        groupOf = centres.map { c in TempoOnsets.groupEdges.filter { $0 < c }.count }

        buf = [Float](repeating: 0, count: fftSize)
        fill = fftSize - hop
        re = [Float](repeating: 0, count: fftSize)
        im = [Float](repeating: 0, count: fftSize)
        mag = [Float](repeating: 0, count: bins)
        logb = [Float](repeating: 0, count: rows.count)
        prev = [Float](repeating: 0, count: rows.count)
    }

    /// Feeds samples; calls `frame` with each completed frame's five values.
    public func push(_ x: UnsafeBufferPointer<Float>, _ frame: (UnsafeBufferPointer<Float>) -> Void) {
        var row = [Float](repeating: 0, count: TempoOnsets.width)
        var i = 0
        while i < x.count {
            let take = min(fftSize - fill, x.count - i)
            for j in 0..<take { buf[fill + j] = x[i + j] }
            fill += take
            i += take
            if fill == fftSize {
                analyse(&row)
                row.withUnsafeBufferPointer { frame($0) }
                // keep the newest fftSize - hop samples
                for j in 0..<(fftSize - hop) { buf[j] = buf[j + hop] }
                fill = fftSize - hop
            }
        }
    }

    private func analyse(_ row: inout [Float]) {
        for k in 0..<fftSize {
            re[k] = buf[k] * window[k]
            im[k] = 0
        }
        fft.transform(&re, &im)
        for k in 0..<mag.count { mag[k] = (re[k] * re[k] + im[k] * im[k]).squareRoot() * scale }
        let bands = bandWeights.count
        for b in 0..<bands {
            let s = bandStart[b]
            var e: Float = 0
            let w = bandWeights[b]
            for j in 0..<w.count { e += mag[s + j] * w[j] }
            logb[b] = log1p(TempoOnsets.logGain * e)
        }
        if !hasPrev {
            prev = logb
            hasPrev = true
        }
        for g in 0..<TempoOnsets.width { row[g] = 0 }
        var level: Float = 0
        for b in 0..<bands {
            var pm = prev[b]
            if b > 0 { pm = max(pm, prev[b - 1]) }
            if b + 1 < bands { pm = max(pm, prev[b + 1]) }
            row[groupOf[b]] += max(0, logb[b] - pm)
            level += logb[b]
        }
        row[4] = level
        swap(&prev, &logb)
    }
}

/// Python's round(): halves go to the even neighbour. The reference uses it for
/// every seconds-to-frames conversion, so the ports must too.
@inline(__always) func pyRound(_ x: Double) -> Int {
    Int(x.rounded(.toNearestOrEven))
}
