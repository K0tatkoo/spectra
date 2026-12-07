import Foundation
import SpectraCore

/// What the app does with a SpectraGate model's stems before they become lanes: one bin of one frame at a time,
/// on the stems' spectra after mixture consistency, so whatever moves from one lane to another still adds up to
/// the mix.
///
///  - The Bass/808 lane keeps the bass estimate up to 700 Hz and lets go of it by 1.4 kHz (a raised cosine). Above
///    that a bass stem holds only what bled into it, small, but drawn at the size of a quiet bass it looked like
///    noise riding on the wave. What it lets go goes to the other four lanes, each in proportion to its own power
///    in that bin: to where that sound already is.
///  - `SongStyle` then moves most of Instruments into Synth (electronic music) or most of Synth into Instruments
///    (bands and acoustic music). The models put a lot of electronic music into Instruments, the live one most.
struct StemRouting {
    let style: SongStyle
    /// Per bin, the share of the bass estimate the Bass/808 lane keeps.
    private let bassKeep: [Float]
    /// How much of one lane `style` moves into the other.
    static let styleShare: Float = 0.8
    static let bassKeepUpTo: Double = 700
    static let bassGoneAt: Double = 1400

    /// Stem order of the estimates: `Gate.stems` (vocals, synth, other, bass, drums), the same for both models.
    static let vocals = 0, synth = 1, other = 2, bass = 3, drums = 4

    init(style: SongStyle, bins: Int, nFft: Int, rate: Int) {
        self.style = style
        bassKeep = (0..<bins).map { f in
            let hz = Double(f) * Double(rate) / Double(nFft)
            if hz <= StemRouting.bassKeepUpTo { return 1 }
            if hz >= StemRouting.bassGoneAt { return 0 }
            let x = (hz - StemRouting.bassKeepUpTo) / (StemRouting.bassGoneAt - StemRouting.bassKeepUpTo)
            return Float(0.5 + 0.5 * cos(Double.pi * x))
        }
    }

    /// Re-routes bin `f` of one channel: `re`, `im` hold the five stems' values there, in `Gate.stems` order.
    @inline(__always)
    func apply(_ re: UnsafeMutablePointer<Float>, _ im: UnsafeMutablePointer<Float>, bin f: Int) {
        let keep = bassKeep[f]
        if keep < 1 {
            let b = StemRouting.bass
            let mr = re[b] * (1 - keep), mi = im[b] * (1 - keep)
            re[b] -= mr
            im[b] -= mi
            var power: Float = 0
            for s in 0..<5 where s != b { power += re[s] * re[s] + im[s] * im[s] }
            for s in 0..<5 where s != b {
                let w = power > 1e-20 ? (re[s] * re[s] + im[s] * im[s]) / power : 0.25
                re[s] += mr * w
                im[s] += mi * w
            }
        }
        let (from, to): (Int, Int)
        switch style {
        case .any: return
        case .electronic: (from, to) = (StemRouting.other, StemRouting.synth)
        case .band: (from, to) = (StemRouting.synth, StemRouting.other)
        }
        let k = StemRouting.styleShare
        re[to] += re[from] * k
        im[to] += im[from] * k
        re[from] *= 1 - k
        im[from] *= 1 - k
    }
}
