import Foundation

/// Beats per bar and where beat 1 falls: a port of tools/tempo/bars.py, which
/// has the measurements (README there).
///
/// Each beat gets a few numbers from the sound between it and the next beat:
/// how much the spectrum, the pitch content (chroma) and the bass note change
/// going into it — sections, chords and bass lines change at the start of a bar
/// — and how strong the kick is on it. Beats per bar: the beat-by-beat spectra
/// repeat every bar, so whether they look more alike 3 beats apart or 4 apart.
/// Beat 1: of the 3 or 4 places in the bar, the one where those numbers stand
/// out most.
///
/// Measured on GTZAN and Ballroom with Spectra's own beats: 3 or 4 right 91 % /
/// 82 % of the time; beat 1 right about half the time where Spectra counts the
/// song as its labels do — signal maths can't do much better, so the listener
/// can set the 1 by hand (`LiveBars.setOne`).
public enum Bars {
    public static let specLo = 40.0
    public static let specHi = 8000.0
    public static let specPerOctave = 3
    public static let chromaLo = 55.0
    public static let chromaHi = 1760.0
    public static let bassHi = 220.0
    public static var specBands: Int { Int(floor(log2(specHi / specLo) * Double(specPerOctave))) }

    /// Kick and snare strength on a beat: the onset groups' peaks within 30 ms of
    /// `frame`. `rows` are onset rows (`TempoOnsets.width` floats each), the first
    /// of them stream frame `start`.
    public static func onsetAt(_ rows: UnsafeBufferPointer<Float>, frame: Int, start: Int = 0) -> (kick: Double, snare: Double) {
        let n = rows.count / TempoOnsets.width
        let lo = max(0, frame - start - 3), hi = min(n, frame - start + 4)
        if hi <= lo { return (0, 0) }
        var k = -Float.infinity, s = -Float.infinity
        for r in lo..<hi {
            k = max(k, rows[r * TempoOnsets.width])
            s = max(s, rows[r * TempoOnsets.width + 2])
        }
        return (Double(k), Double(s))
    }
}

public struct BarParams: Sendable {
    /// Weights of the cues for beat 1.
    public var wSpec = 0.5
    public var wChroma = 0.5
    public var wBass = 1.0
    public var wKick = 0.5
    /// Snares sit on 2 and 4 in pop, not in ballroom; measured best at 0.
    public var wSnare = 0.0
    /// How much more alike 3 beats apart than 4 apart before calling it 3.
    public var threeBias = 0.15
    // live
    public var windowBeats = 32
    public var minBeats = 12
    /// Beats a new answer must hold before it is shown.
    public var switchAfter = 4

    public init() {}
}

/// One beat's sound: log band spectrum, chroma, and the bass's chroma.
public struct BeatSpectrum: Sendable {
    public var spec: [Double]
    public var chroma: [Double]
    public var bass: [Double]

    static var zero: BeatSpectrum {
        BeatSpectrum(spec: [Double](repeating: 0, count: Bars.specBands),
                     chroma: [Double](repeating: 0, count: 12), bass: [Double](repeating: 0, count: 12))
    }
}

public struct BarReading: Sendable, Equatable {
    /// Beats per bar, 3 or 4.
    public var perBar: Int
    /// Index (among the beats judged) of a beat that is beat 1.
    public var first: Int
    public var sim3: Double
    public var sim4: Double
    /// How clearly beat 1 stood out.
    public var strength: Double
}

/// The spectra of beat-long stretches of sound. Not thread safe.
public final class BeatSpectra {
    public let sampleRate: Int
    private var ffts: [Int: DoubleFft] = [:]
    private var re: [Double] = [], im: [Double] = []
    private let edges: [Double]

    public init(sampleRate: Int) {
        self.sampleRate = sampleRate
        let nb = Bars.specBands
        edges = (0...nb).map { Bars.specLo * pow(2.0, Double($0) / Double(Bars.specPerOctave)) }
    }

    /// The spectra of `seg`, one beat of sound (`beat_spectra` for one interval).
    public func analyse(_ seg: UnsafeBufferPointer<Float>) -> BeatSpectrum {
        var out = BeatSpectrum.zero
        let L = seg.count
        if L < 64 { return out }
        let nfft = 1 << Int(ceil(log2(Double(L))))
        let fft = ffts[nfft] ?? { let f = DoubleFft(size: nfft); ffts[nfft] = f; return f }()
        if re.count != nfft {
            re = [Double](repeating: 0, count: nfft)
            im = [Double](repeating: 0, count: nfft)
        }
        for k in 0..<L {
            // np.hanning(L): the symmetric Hann window
            let w = L > 1 ? 0.5 - 0.5 * cos(2 * Double.pi * Double(k) / Double(L - 1)) : 1
            re[k] = Double(seg[k]) * w
            im[k] = 0
        }
        for k in L..<nfft { re[k] = 0; im[k] = 0 }
        fft.transform(&re, &im)
        let nb = Bars.specBands
        var power = [Double](repeating: 0, count: nb)
        var count = [Int](repeating: 0, count: nb)
        let scale = 2.0 / Double(L)
        let sr = Double(sampleRate)
        for k in 0...(nfft / 2) {
            let m = (re[k] * re[k] + im[k] * im[k]).squareRoot() * scale
            let p = m * m
            let f = Double(k) * sr / Double(nfft)
            // the band whose lower edge is the last at or below f
            var lo = 0, hi = edges.count
            while lo < hi {
                let mid = (lo + hi) / 2
                if edges[mid] <= f { lo = mid + 1 } else { hi = mid }
            }
            let band = lo - 1
            if band >= 0 && band < nb {
                power[band] += p
                count[band] += 1
            }
            if f >= Bars.chromaLo && f <= Bars.chromaHi {
                let pc = ((Int((12 * log2(f / 440)).rounded(.toNearestOrEven)) + 9) % 12 + 12) % 12   // 0 = C
                out.chroma[pc] += p
                if f <= Bars.bassHi { out.bass[pc] += p }
            }
        }
        for b in 0..<nb { out.spec[b] = log1p(1e4 * power[b] / Double(max(1, count[b]))) }
        let cs = out.chroma.reduce(0, +)
        if cs > 0 { for i in 0..<12 { out.chroma[i] /= cs } }
        let bs = out.bass.reduce(0, +)
        if bs > 0 { for i in 0..<12 { out.bass[i] /= bs } }
        return out
    }
}

/// The judgement over a run of consecutive beats.
public enum BarFinder {
    public static func find(_ beats: [BeatSpectrum], kick: [Double], snare: [Double],
                            params p: BarParams = BarParams(), perBar: Int? = nil) -> BarReading {
        let n = kick.count
        var dspec = [Double](repeating: 0, count: n)
        for i in 1..<max(1, n) {
            var s = 0.0
            for b in 0..<Bars.specBands { s += Swift.abs(beats[i].spec[b] - beats[i - 1].spec[b]) }
            dspec[i] = s / Double(Bars.specBands)
        }
        if n > 1 { dspec[0] = dspec[1...].reduce(0, +) / Double(n - 1) }
        let dchroma = cosChange(beats.map(\.chroma))
        let dbass = cosChange(beats.map(\.bass))
        let zs = z(dspec), zc = z(dchroma), zb = z(dbass), zk = z(kick), zn = z(snare)
        var c = [Double](repeating: 0, count: n)
        for i in 0..<n {
            c[i] = p.wSpec * zs[i] + p.wChroma * zc[i] + p.wBass * zb[i] + p.wKick * zk[i] + p.wSnare * zn[i]
        }
        let spec = beats.map(\.spec)
        let s3 = similarity(spec, lag: 3), s4 = similarity(spec, lag: 4)
        let m = perBar ?? (s3 > s4 + p.threeBias ? 3 : 4)
        var means: [Double] = []
        var best = -1e9, first = 0
        for ph in 0..<m {
            var sum = 0.0, cnt = 0
            var i = ph
            while i < n { sum += c[i]; cnt += 1; i += m }
            let v = cnt > 0 ? sum / Double(cnt) : 0
            means.append(v)
            if v > best { best = v; first = ph }
        }
        let others = means.enumerated().filter { $0.offset != first }.map(\.element)
        let strength = best - (others.isEmpty ? 0 : others.reduce(0, +) / Double(others.count))
        return BarReading(perBar: m, first: first, sim3: s3, sim4: s4, strength: strength)
    }

    /// How alike the beat spectra are `lag` beats apart (mean cosine, centred).
    static func similarity(_ spec: [[Double]], lag: Int) -> Double {
        let n = spec.count
        if n <= lag + 2 { return 0 }
        let nb = spec[0].count
        var mean = [Double](repeating: 0, count: nb)
        for row in spec { for b in 0..<nb { mean[b] += row[b] } }
        for b in 0..<nb { mean[b] /= Double(n) }
        var sum = 0.0, cnt = 0
        for i in lag..<n {
            var num = 0.0, na = 0.0, nbb = 0.0
            for b in 0..<nb {
                let a = spec[i][b] - mean[b], c = spec[i - lag][b] - mean[b]
                num += a * c; na += a * a; nbb += c * c
            }
            let den = na.squareRoot() * nbb.squareRoot()
            if den > 1e-12 { sum += num / den; cnt += 1 }
        }
        return cnt > 0 ? sum / Double(cnt) : 0
    }

    static func cosChange(_ m: [[Double]]) -> [Double] {
        let n = m.count
        var d = [Double](repeating: 0, count: n)
        if n < 2 { return d }
        for i in 1..<n {
            var dot = 0.0, na = 0.0, nb = 0.0
            for k in 0..<m[i].count {
                dot += m[i][k] * m[i - 1][k]; na += m[i][k] * m[i][k]; nb += m[i - 1][k] * m[i - 1][k]
            }
            d[i] = na > 0 && nb > 0 ? 1 - dot / (na.squareRoot() * nb.squareRoot()) : 0
        }
        d[0] = d[1...].reduce(0, +) / Double(n - 1)
        return d
    }

    static func z(_ v: [Double]) -> [Double] {
        let n = Double(v.count)
        if v.isEmpty { return v }
        let mean = v.reduce(0, +) / n
        var s = 0.0
        for x in v { s += (x - mean) * (x - mean) }
        let sd = (s / n).squareRoot()
        return sd > 1e-12 ? v.map { ($0 - mean) / sd } : v.map { _ in 0 }
    }
}

/// Bars for live mode. Each time the beat clock ticks, the sound since the
/// previous beat is summed into that beat's spectra and the newest
/// `windowBeats` are judged. A new answer (3 or 4 a bar, or where 1 falls) is
/// shown only once it has held for `switchAfter` beats in a row, and never
/// once the listener has set the 1.
///
/// The clock can skip a tick when the tempo shifts, or tick twice close
/// together, so beats are counted by time: a gap of three periods is three
/// beats (its sound split evenly), a tick under half a period after the last
/// is ignored. Not thread safe.
public final class LiveBars {
    public let params: BarParams
    private let spectra: BeatSpectra
    private var beats: [BeatSpectrum] = []
    private var kick: [Double] = [], snare: [Double] = []
    /// Beats judged so far; the newest beat (not judged yet: its sound isn't over) is number `count`.
    public private(set) var count = 0
    /// (beats per bar, phase): beat k is a 1 when k % perBar == phase.
    public private(set) var shown: (perBar: Int, phase: Int)?
    private var pending: (Int, Int)?
    private var held = 0
    /// Frame of the newest beat.
    public private(set) var last: Double?
    public private(set) var locked = false

    public init(sampleRate: Int, params: BarParams = BarParams()) {
        self.params = params
        spectra = BeatSpectra(sampleRate: sampleRate)
    }

    /// The clock ticked on `frame` (`period` in frames). `audio(a, b)` gives the
    /// sound between two frames; `onsetAt(frame)` the kick and snare on one.
    public func tick(frame: Double, period: Double, audio: (Double, Double) -> [Float],
                     onsetAt: (Int) -> (kick: Double, snare: Double)) {
        guard let prev = last else { last = frame; return }
        let k = pyRound((frame - prev) / period)
        if k < 1 { return }
        let step = (frame - prev) / Double(k)
        for j in 0..<k {
            let a = prev + Double(j) * step
            let seg = audio(a, a + step)
            let bs = seg.withUnsafeBufferPointer { spectra.analyse($0) }
            beat(bs, onsetAt(pyRound(a)))
        }
        last = frame
    }

    private func beat(_ bs: BeatSpectrum, _ ks: (kick: Double, snare: Double)) {
        let keep = params.windowBeats
        beats.append(bs); kick.append(ks.kick); snare.append(ks.snare)
        if beats.count > keep {
            beats.removeFirst(beats.count - keep)
            kick.removeFirst(kick.count - keep)
            snare.removeFirst(snare.count - keep)
        }
        count += 1
        let n = kick.count
        if n < params.minBeats { return }
        let r = BarFinder.find(beats, kick: kick, snare: snare, params: params)
        let firstAbs = count - n + r.first
        let guess = (r.perBar, firstAbs % r.perBar)
        if locked { return }
        guard let s = shown else { shown = guess; return }
        if guess != s {
            if let p = pending, p == guess { held += 1 } else { pending = guess; held = 1 }
            if held >= params.switchAfter { shown = guess; pending = nil; held = 0 }
        } else {
            pending = nil; held = 0
        }
    }

    /// Where beat `k` falls in its bar, 0 = beat 1 (nil before a judgement).
    public func position(_ k: Int) -> Int? {
        guard let s = shown else { return nil }
        return ((k - s.phase) % s.perBar + s.perBar) % s.perBar
    }

    /// The listener says beat `k` is a 1: shown from now on, until `reset`.
    public func setOne(_ k: Int) {
        guard let s = shown else { return }
        shown = (s.perBar, ((k % s.perBar) + s.perBar) % s.perBar)
        locked = true
    }

    public func reset() {
        beats.removeAll(); kick.removeAll(); snare.removeAll()
        count = 0; shown = nil; pending = nil; held = 0; last = nil; locked = false
    }
}
