import Foundation
import OnnxRuntimeBindings
import SpectraCore

/// SpectraGate: Spectra's own stem model (trained on clean data only, train/STEMS.md), for files.
///
/// Unlike StemgenRT it is not live: it looks at four seconds of music on both sides of every moment, which
/// is what makes it better, and why it only runs on a file, separated ahead of the playhead
/// (`GateFileStems`). Mic and other-apps input keep the live model.
///
/// The ONNX file holds the network alone, from STFT features to complex masks (ONNX has no inverse STFT);
/// `GateSession` does the rest exactly as the trained model does in train/ownstems/model.py, and
/// train/tools/export_spectragate.py wrote the contract below and the fixture the tests hold this to.
public enum Gate {
    /// The owner's name for the model (v11 of the training runs, 2026-12-04).
    public static let name = "SpectraGateV11"
    /// The model file in the app bundle, `SpectraGateV11.onnx` (ios/tools/spectragate-model.sh puts it there).
    public static let asset = "SpectraGateV11"
    public static let sha256 = "24f6cc9026f0f95e8d53f88d603927dba0330066aeefc8c0ebcf9a1bb1c90105"

    public static let sampleRate = 44_100
    /// One chunk: four seconds, what the model trained on.
    public static let chunk = 4 * sampleRate
    public static let nFft = 2048
    public static let hop = 512
    public static let bins = nFft / 2 + 1
    /// STFT frames of a chunk: centred, so one more than chunk / hop.
    public static let frames = chunk / hop + 1
    public static let channels = 2
    /// The model's stems, in its output order (train/ownstems STEMS).
    public static let stems: [Stem] = [.vocals, .synth, .other, .bass, .drums]

    /// Chunks start every three seconds and overlap by one, crossfaded, as train/tools/separate.py does.
    public static let step = 3 * sampleRate
    public static let fade = chunk - step

    static let inFeatures = "features"
    static let outMasks = "masks"
    static let featureShape: [Int64] = [1, Int64(frames), Int64(bins), Int64(channels), 2]
    static let maskShape: [Int64] = [1, Int64(stems.count), Int64(channels), Int64(bins), Int64(frames), 2]
}

/// One ONNX Runtime session of SpectraGate and everything a chunk needs, allocated once.
///
/// `separate` takes one chunk of stereo audio at 44.1 kHz and gives each stem back, as mono (what the Stems
/// page draws) or as stereo (what it plays), through the same steps as StemsNet.forward:
///
///  1. scale = the chunk's standard deviation over both channels (unbiased), at least 1e-5;
///  2. STFT of mix / scale: 2048-point periodic Hann, hop 512, centred with reflect padding;
///  3. the network: features (1, 345, 1025, 2, 2) -> complex masks (1, 5, 2, 1025, 345, 2);
///  4. each stem = its mask × the mix's spectrum, then whatever the five leave over (or take twice)
///     shared out equally, so they sum to the mix exactly;
///  5. the inverse STFT of each channel, or of the two averaged for mono (linear, so before the transform:
///     half the transforms), with the window-squared normalisation torch.istft uses, × scale.
///
/// Not thread safe: one worker owns it.
public final class GateSession {
    private let session: ORTSession
    private let runOptions: ORTRunOptions
    private let feeds: NSDictionary
    private let pins: NSDictionary
    private let features: UnsafeMutablePointer<Float>
    private let masks: UnsafeMutablePointer<Float>
    private let fft = Fft(size: Gate.nFft)
    private let window: [Float]
    // Scratch, allocated once.
    private var padded = [Float](repeating: 0, count: Gate.chunk + Gate.nFft)
    private var re = [Float](repeating: 0, count: Gate.nFft)
    private var im = [Float](repeating: 0, count: Gate.nFft)
    /// Each stem's spectrum per channel, (stem, channel, frame, bin), real and imaginary.
    private var specRe: [Float]
    private var specIm: [Float]
    private var ola = [Float](repeating: 0, count: Gate.chunk + Gate.nFft)
    private var frameRe = [Float](repeating: 0, count: Gate.bins)
    private var frameIm = [Float](repeating: 0, count: Gate.bins)
    private let wsum: [Float]
    private let binRe = UnsafeMutablePointer<Float>.allocate(capacity: Gate.stems.count)
    private let binIm = UnsafeMutablePointer<Float>.allocate(capacity: Gate.stems.count)
    private var routing: StemRouting?
    /// The kind of music, for the lanes' routing (`StemRouting`), from the next chunk on. Nil: the model's own
    /// split, untouched (what the tests hold to the trained model). The app always sets one.
    public var style: SongStyle? {
        get { routing?.style }
        set {
            if newValue != routing?.style {
                routing = newValue.map { StemRouting(style: $0, bins: Gate.bins, nFft: Gate.nFft, rate: Gate.sampleRate) }
            }
        }
    }

    deinit {
        binRe.deallocate()
        binIm.deallocate()
    }

    private init(session: ORTSession, runOptions: ORTRunOptions, feeds: NSDictionary, pins: NSDictionary,
                 features: UnsafeMutablePointer<Float>, masks: UnsafeMutablePointer<Float>) {
        self.session = session
        self.runOptions = runOptions
        self.feeds = feeds
        self.pins = pins
        self.features = features
        self.masks = masks
        let n = Gate.nFft
        // torch.hann_window(n): periodic.
        window = (0..<n).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(n))) }
        let cells = Gate.stems.count * Gate.channels * Gate.frames * Gate.bins
        specRe = [Float](repeating: 0, count: cells)
        specIm = [Float](repeating: 0, count: cells)
        // The inverse STFT's normaliser: the squared window, overlap-added over every frame.
        var w = [Float](repeating: 0, count: Gate.chunk + n)
        for t in 0..<Gate.frames {
            for i in 0..<n { w[t * Gate.hop + i] += window[i] * window[i] }
        }
        wsum = w
    }

    /// Loads the model. `threads`: ONNX Runtime's intra-op threads, 1 to 4.
    public static func open(env: ORTEnv, modelFile: URL, threads: Int) throws -> GateSession {
        let session = try ORTSession(env: env, modelPath: modelFile.path, sessionOptions: sessionOptions(threads: threads))
        let input = try FloatTensor(shape: Gate.featureShape)
        let output = try FloatTensor(shape: Gate.maskShape)
        let feeds: NSDictionary = [Gate.inFeatures: input.value]
        let pins: NSDictionary = [Gate.outMasks: output.value]
        return GateSession(session: session, runOptions: try ORTRunOptions(), feeds: feeds, pins: pins,
                           features: input.data, masks: output.data)
    }

    /// Separates one chunk. `left`, `right`: `Gate.chunk` samples each. `out[i]` receives `Gate.chunk` mono
    /// samples of stem `Gate.stems[i]`.
    public func separate(left: UnsafePointer<Float>, right: UnsafePointer<Float>, into out: [UnsafeMutablePointer<Float>]) throws {
        precondition(out.count == Gate.stems.count)
        let scale = try analyse(left: left, right: right)
        for s in 0..<Gate.stems.count { inverse(stem: s, channel: nil, scale: scale, into: out[s]) }
    }

    /// Separates one chunk in stereo. `outLeft[i]`, `outRight[i]` receive `Gate.chunk` samples of stem
    /// `Gate.stems[i]`'s left and right channels; across the five they sum to `left` and `right`.
    public func separate(left: UnsafePointer<Float>, right: UnsafePointer<Float>,
                         intoLeft outLeft: [UnsafeMutablePointer<Float>], intoRight outRight: [UnsafeMutablePointer<Float>]) throws {
        precondition(outLeft.count == Gate.stems.count && outRight.count == Gate.stems.count)
        let scale = try analyse(left: left, right: right)
        for s in 0..<Gate.stems.count {
            inverse(stem: s, channel: 0, scale: scale, into: outLeft[s])
            inverse(stem: s, channel: 1, scale: scale, into: outRight[s])
        }
    }

    /// Steps 1–4: every stem's spectrum per channel into `specRe`/`specIm`. Returns the level, for step 5.
    private func analyse(left: UnsafePointer<Float>, right: UnsafePointer<Float>) throws -> Float {
        let n = Gate.chunk, nFft = Gate.nFft, hop = Gate.hop, bins = Gate.bins, frames = Gate.frames
        let half = nFft / 2

        // 1. The level: torch's std, unbiased, over both channels.
        var sum = 0.0
        for i in 0..<n { sum += Double(left[i]) + Double(right[i]) }
        let mean = sum / Double(2 * n)
        var sq = 0.0
        for i in 0..<n {
            let a = Double(left[i]) - mean, b = Double(right[i]) - mean
            sq += a * a + b * b
        }
        let scale = Float(max((sq / Double(2 * n - 1)).squareRoot(), 1e-5))

        // 2. The STFT of each channel, straight into the network's input: features[t, f, c, re/im].
        for c in 0..<Gate.channels {
            let x = c == 0 ? left : right
            padded.withUnsafeMutableBufferPointer { p in
                // Reflect padding, as torch.stft(center=True): the edge sample is not repeated.
                for i in 0..<half { p[i] = x[half - i] / scale }
                for i in 0..<n { p[half + i] = x[i] / scale }
                for i in 0..<half { p[half + n + i] = x[n - 2 - i] / scale }
            }
            for t in 0..<frames {
                let start = t * hop
                for i in 0..<nFft {
                    re[i] = padded[start + i] * window[i]
                    im[i] = 0
                }
                fft.transform(&re, &im)
                let base = (t * bins) * Gate.channels + c
                for f in 0..<bins {
                    let k = (base + f * Gate.channels) * 2
                    features[k] = re[f]
                    features[k + 1] = im[f]
                }
            }
        }

        // 3. The network.
        try runPinned(session, feeds, pins, runOptions)

        // 4. Masks × spectrum, mixture consistency and the lanes' routing, per bin and channel.
        let stems = Gate.stems.count
        let plane = bins * frames // one (stem, channel) slab of the masks, laid out (bin, frame)
        var estRe = [Float](repeating: 0, count: stems * Gate.channels)
        var estIm = [Float](repeating: 0, count: stems * Gate.channels)
        for t in 0..<frames {
            for f in 0..<bins {
                for c in 0..<Gate.channels {
                    let k = ((t * bins + f) * Gate.channels + c) * 2
                    let xr = features[k], xi = features[k + 1]
                    var sr: Float = 0, si: Float = 0
                    for s in 0..<stems {
                        let m = ((s * Gate.channels + c) * plane + f * frames + t) * 2
                        let mr = masks[m], mi = masks[m + 1]
                        let er = mr * xr - mi * xi, ei = mr * xi + mi * xr
                        estRe[s * Gate.channels + c] = er
                        estIm[s * Gate.channels + c] = ei
                        sr += er
                        si += ei
                    }
                    let lr = (xr - sr) / Float(stems), li = (xi - si) / Float(stems)
                    for s in 0..<stems {
                        binRe[s] = estRe[s * Gate.channels + c] + lr
                        binIm[s] = estIm[s * Gate.channels + c] + li
                    }
                    routing?.apply(binRe, binIm, bin: f)
                    for s in 0..<stems {
                        let cell = ((s * Gate.channels + c) * frames + t) * bins + f
                        specRe[cell] = binRe[s]
                        specIm[cell] = binIm[s]
                    }
                }
            }
        }

        return scale
    }

    /// Step 5 for one stem: the inverse STFT of channel `channel` (0 left, 1 right; nil: the two averaged),
    /// overlap-added and normalised, × `scale`, into `Gate.chunk` samples at `dst`.
    private func inverse(stem s: Int, channel: Int?, scale: Float, into dst: UnsafeMutablePointer<Float>) {
        let n = Gate.chunk, nFft = Gate.nFft, hop = Gate.hop, bins = Gate.bins, frames = Gate.frames
        let half = nFft / 2
        let invN = 1 / Float(nFft)
        let slab = frames * bins
        let left = (s * Gate.channels) * slab, right = left + slab
        for i in 0..<ola.count { ola[i] = 0 }
        for t in 0..<frames {
            let l = left + t * bins, r = right + t * bins
            // This frame's one-sided spectrum.
            for f in 0..<bins {
                switch channel {
                case nil:
                    frameRe[f] = 0.5 * (specRe[l + f] + specRe[r + f])
                    frameIm[f] = 0.5 * (specIm[l + f] + specIm[r + f])
                case 0?:
                    frameRe[f] = specRe[l + f]
                    frameIm[f] = specIm[l + f]
                default:
                    frameRe[f] = specRe[r + f]
                    frameIm[f] = specIm[r + f]
                }
            }
            // The full spectrum from the one-sided one (Hermitian), conjugated: the inverse transform as a
            // forward one, conj(FFT(conj(X))) / N, of which only the real part is wanted. That drops the
            // imaginary parts of DC and Nyquist, as torch.istft's C2R transform does.
            for f in 0..<bins {
                re[f] = frameRe[f]
                im[f] = -frameIm[f]
            }
            for f in 1..<half {
                re[nFft - f] = frameRe[f]
                im[nFft - f] = frameIm[f]
            }
            fft.transform(&re, &im)
            let start = t * hop
            for i in 0..<nFft { ola[start + i] += re[i] * invN * window[i] }
        }
        for j in 0..<n { dst[j] = ola[half + j] / wsum[half + j] * scale }
    }
}
