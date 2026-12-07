import CoreML
import Foundation
import OnnxRuntimeBindings
import SpectraCore

/// SpectraGate live: Spectra's own LIVE stem model (live2a, train/STEMS.md "live2 result"), for the mic and
/// other-apps input.
///
/// Unlike SpectraGateV11 (files, four seconds on both sides of every moment) it only ever looks back, at most
/// 2.97 s, so it can run on a stream: one STFT frame at a time, every 512 samples (11.6 ms), and every output
/// sample is final 2048 samples (46 ms) after the input that made it. It separates five stems itself, synth
/// included, so no synth splitter runs behind it.
///
/// The model is one streaming step: the new frame's features in, its masks out, and each block's attention keys
/// and values of the 255 frames before it kept between steps. It comes two ways, and `LiveGateStream` runs either:
///
/// - `SpectraGateLive2a.mlmodelc`, Core ML (train/tools/export_spectragate_coreml.py), what the app runs: the 255
///   slots are the model's own state, and the step writes the new frame's key and value into the slot it is given.
///   On the CPU in fp16 it takes half the time of the ONNX step on an iPhone 17 Pro Max (4.3 against 8.1 ms a
///   frame; its GPU is no faster than the ONNX step: a dispatch per small operation), and matches the trained model
///   to fp16's rounding (63 dB under the mix).
/// - `SpectraGateLive2a.onnx`, ONNX Runtime (train/tools/export_spectragate_live.py, which also wrote the contract
///   below and the fixture the tests hold both to): the 255 slots live here, as the input tensors themselves,
///   each new frame's key and value written over the oldest slot in place.
///
/// Either way the keys are kept already rotated, each by its own frame's absolute position (rotary attention only
/// ever sees the difference of two positions), so the slots' order does not matter.
public enum LiveGate {
    /// The name the app shows: the model, then the training run it is (live2a, 2026-12-07).
    public static let name = "SpectraGateLive2a"
    /// The model in the app bundle: `SpectraGateLive2a.mlmodelc`, else `SpectraGateLive2a.onnx`
    /// (ios/tools/spectragate-model.sh puts them there).
    public static let asset = "SpectraGateLive2a"
    /// The ONNX file's SHA-256.
    public static let sha256 = "fea7166da74bd05aff614ade7c55d10292f5b1b4d659fdde9d162beaa826a8c1"
    /// The Core ML package's digest, as spectragate-model.sh computes it (export_spectragate_coreml.py too).
    public static let coreMLDigest = "064a79f4ef171ce87d2f731c66b7ec32db053129ed0dc27d982c6dd6901de8d0"

    public static let sampleRate = 44_100
    public static let nFft = 2048
    public static let hop = 512
    public static let bins = nFft / 2 + 1
    public static let channels = 2
    /// The model's stems, in its output order (train/ownstems STEMS): synth is one of them.
    public static let stems: [Stem] = [.vocals, .synth, .other, .bass, .drums]
    /// How far behind the input an output sample is final, at most: the STFT's reach past a frame's centre
    /// (1024) plus the inverse STFT's overlap (1024).
    public static let latency = nFft

    static let blocks = 8
    static let bands = 56
    static let heads = 6
    static let headDim = 16
    static let dim = heads * headDim
    /// Earlier frames each block attends to: its trained context, 256, less the frame itself.
    static let slots = 255
    /// The rotary frequencies, exactly as the model holds them (float32), from the export's contract.
    static let rotaryInv: [Double] = [1.0, 0.3162277638912201, 0.10000000149011612, 0.03162277862429619,
                                      0.009999999776482582, 0.003162277862429619, 0.0010000000474974513,
                                      0.0003162277862429619]
    /// The mask's "may not attend" (finite, so a softmax row never turns into NaN).
    static let maskOff: Float = -1e30
    /// The input is scaled by the level of the last four seconds received, as the model was run.
    static let levelWindow = 4 * sampleRate

    static let featureShape: [Int64] = [1, 1, Int64(bins), Int64(channels), 2]
    /// The ONNX step's; Core ML's is the same without the ones (Core ML stops at rank 5): the same memory.
    static let maskShape: [Int64] = [1, Int64(stems.count), Int64(channels), Int64(bins), 1, 2]
    /// The kept keys, transposed (a slot is a column), and the values (a slot is a row).
    static let keyShape: [Int64] = [Int64(bands), Int64(heads), Int64(headDim), Int64(slots)]
    static let valueShape: [Int64] = [Int64(bands), Int64(heads), Int64(slots), Int64(headDim)]
    static let newShape: [Int64] = [Int64(bands), Int64(heads), 1, Int64(headDim)]
}

/// One frame of SpectraGate live's network: the frame's inputs written at `features`, `cosIn`, `sinIn` and
/// `maskIn`, `run` with the slot the frame's key and value are kept in, its masks read at `masks`, laid out
/// (stem, channel, bin, re/im). Where the attention memory lives is the backend's business.
protocol LiveGateNet: AnyObject {
    var features: UnsafeMutablePointer<Float> { get }
    var cosIn: UnsafeMutablePointer<Float> { get }
    var sinIn: UnsafeMutablePointer<Float> { get }
    var maskIn: UnsafeMutablePointer<Float> { get }
    var masks: UnsafeMutablePointer<Float> { get }
    func run(slot: Int) throws
}

/// The ONNX step on ONNX Runtime: the 255 slots are its input tensors, and the new frame's key and value, which
/// come out as outputs, are written into slot `slot` here.
final class OrtLiveNet: LiveGateNet {
    private let session: ORTSession
    private let runOptions: ORTRunOptions
    private let feeds: NSDictionary
    private let pins: NSDictionary
    let features: UnsafeMutablePointer<Float>
    let cosIn: UnsafeMutablePointer<Float>
    let sinIn: UnsafeMutablePointer<Float>
    let maskIn: UnsafeMutablePointer<Float>
    let masks: UnsafeMutablePointer<Float>
    private let kCache: [UnsafeMutablePointer<Float>]
    private let vCache: [UnsafeMutablePointer<Float>]
    private let kNew: [UnsafeMutablePointer<Float>]
    private let vNew: [UnsafeMutablePointer<Float>]
    /// Keeps the tensors' memory alive: the pointers above point into it.
    private let tensors: [FloatTensor]

    /// `threads`: ONNX Runtime's intra-op threads, 1 to 4 (1 is fastest: hundreds of tiny operations).
    init(env: ORTEnv, modelFile: URL, threads: Int) throws {
        session = try ORTSession(env: env, modelPath: modelFile.path, sessionOptions: sessionOptions(threads: threads))
        runOptions = try ORTRunOptions()
        let b = LiveGate.blocks
        var tensors = [try FloatTensor(shape: LiveGate.featureShape),
                       try FloatTensor(shape: [1, Int64(LiveGate.dim)]),
                       try FloatTensor(shape: [1, Int64(LiveGate.dim)]),
                       try FloatTensor(shape: [1, Int64(LiveGate.slots + 1)])]
        for _ in 0..<b { tensors.append(try FloatTensor(shape: LiveGate.keyShape)) }
        for _ in 0..<b { tensors.append(try FloatTensor(shape: LiveGate.valueShape)) }
        tensors.append(try FloatTensor(shape: LiveGate.maskShape))
        for _ in 0..<(2 * b) { tensors.append(try FloatTensor(shape: LiveGate.newShape)) }
        let feeds = NSMutableDictionary()
        feeds["features"] = tensors[0].value
        feeds["cos"] = tensors[1].value
        feeds["sin"] = tensors[2].value
        feeds["mask"] = tensors[3].value
        for i in 0..<b {
            feeds["k\(i)"] = tensors[4 + i].value
            feeds["v\(i)"] = tensors[4 + b + i].value
        }
        let pins = NSMutableDictionary()
        pins["masks"] = tensors[4 + 2 * b].value
        for i in 0..<b {
            pins["nk\(i)"] = tensors[5 + 2 * b + i].value
            pins["nv\(i)"] = tensors[5 + 3 * b + i].value
        }
        self.feeds = feeds.copy() as! NSDictionary
        self.pins = pins.copy() as! NSDictionary
        self.tensors = tensors
        features = tensors[0].data
        cosIn = tensors[1].data
        sinIn = tensors[2].data
        maskIn = tensors[3].data
        kCache = (0..<b).map { tensors[4 + $0].data }
        vCache = (0..<b).map { tensors[4 + b + $0].data }
        masks = tensors[4 + 2 * b].data
        kNew = (0..<b).map { tensors[5 + 2 * b + $0].data }
        vNew = (0..<b).map { tensors[5 + 3 * b + $0].data }
    }

    func run(slot: Int) throws {
        try runPinned(session, feeds, pins, runOptions)
        // The new frame's keys and values into the slot: a key is a column of its band and head's (16, 255)
        // block, a value a row of the (255, 16) one.
        let d = LiveGate.headDim, rows = LiveGate.bands * LiveGate.heads, slots = LiveGate.slots
        for b in 0..<LiveGate.blocks {
            let kc = kCache[b], vc = vCache[b], kn = kNew[b], vn = vNew[b]
            for r in 0..<rows {
                let src = r * d
                for j in 0..<d { kc[(src + j) * slots + slot] = kn[src + j] }
                (vc + (r * slots + slot) * d).update(from: vn + src, count: d)
            }
        }
    }
}

/// The Core ML step on the CPU, in fp16: the 255 slots are the model's state (MLState), and the step itself
/// writes the new frame's key and value into slot `slot`. Every input and the masks output are this object's own
/// memory, handed to Core ML once, so a frame allocates nothing.
final class CoreMLLiveNet: LiveGateNet {
    private let model: MLModel
    private let state: MLState
    private let input: MLFeatureProvider
    private let options = MLPredictionOptions()
    let features: UnsafeMutablePointer<Float>
    let cosIn: UnsafeMutablePointer<Float>
    let sinIn: UnsafeMutablePointer<Float>
    let maskIn: UnsafeMutablePointer<Float>
    let masks: UnsafeMutablePointer<Float>
    private let slotIn: UnsafeMutablePointer<Int32>

    /// `modelFile`: the compiled model, `SpectraGateLive2a.mlmodelc`.
    init(modelFile: URL) throws {
        let config = MLModelConfiguration()
        // The CPU: Core ML's GPU pays a dispatch for each of the step's small operations, and the Neural Engine
        // cannot hold the state's in-place write.
        config.computeUnits = .cpuOnly
        model = try MLModel(contentsOf: modelFile, configuration: config)
        state = model.makeState()
        func array<T>(_ shape: [Int], _ type: MLMultiArrayDataType, _: T.Type) throws -> (MLMultiArray, UnsafeMutablePointer<T>) {
            let count = shape.reduce(1, *)
            let p = UnsafeMutablePointer<T>.allocate(capacity: count)
            UnsafeMutableRawPointer(p).initializeMemory(as: UInt8.self, repeating: 0, count: count * MemoryLayout<T>.stride)
            var strides = [Int](repeating: 1, count: shape.count)
            for i in stride(from: shape.count - 2, through: 0, by: -1) { strides[i] = strides[i + 1] * shape[i + 1] }
            let a = try MLMultiArray(dataPointer: p, shape: shape.map { NSNumber(value: $0) }, dataType: type,
                                     strides: strides.map { NSNumber(value: $0) }) { $0.deallocate() }
            return (a, p)
        }
        let (f, fp) = try array([1, 1, LiveGate.bins, LiveGate.channels, 2], .float32, Float.self)
        let (c, cp) = try array([1, LiveGate.dim], .float32, Float.self)
        let (s, sp) = try array([1, LiveGate.dim], .float32, Float.self)
        let (m, mp) = try array([1, LiveGate.slots + 1], .float32, Float.self)
        let (k, kp) = try array([1], .int32, Int32.self)
        let (o, op) = try array([LiveGate.stems.count, LiveGate.channels, LiveGate.bins, 2], .float32, Float.self)
        features = fp
        cosIn = cp
        sinIn = sp
        maskIn = mp
        slotIn = kp
        masks = op
        input = try MLDictionaryFeatureProvider(dictionary: [
            "features": MLFeatureValue(multiArray: f), "cos": MLFeatureValue(multiArray: c),
            "sin": MLFeatureValue(multiArray: s), "mask": MLFeatureValue(multiArray: m),
            "slot": MLFeatureValue(multiArray: k)])
        options.outputBackings = ["masks": o]
    }

    func run(slot: Int) throws {
        slotIn[0] = Int32(slot)
        // A plain worker thread has no autorelease pool of its own: whatever Core ML autoreleases goes here.
        try autoreleasepool {
            _ = try model.prediction(from: input, using: state, options: options)
        }
    }
}

/// One session of SpectraGate live (Core ML or ONNX Runtime, `LiveGateNet`), its attention memory, and a whole
/// stream around it: samples in, every stem's mono samples out, 46 ms later. What `separate_streaming` in train/ownstems/model.py does,
/// frame by frame:
///
///  1. frame t is centred on stream sample t·512 and takes the samples [t·512 − 1024, t·512 + 1024) — zeros
///     before the stream began — so it is complete once 1024 samples past its centre are in;
///  2. scale = the standard deviation of the last 4 s received (both channels, unbiased), at least 1e-5;
///  3. features = STFT(frame) / scale: 2048-point periodic Hann, one-sided;
///  4. the network, with the rotary angles of position t and the mask of the slots filled so far;
///  5. each stem = its mask × the frame's RAW spectrum, then mixture consistency, then the two channels averaged;
///  6. the inverse STFT overlap-added with the window and normalised by the squared window overlap-added: after
///     frame t, the samples [(t − 2)·512, (t − 1)·512) are final.
///
/// Not thread safe: one worker owns it.
public final class LiveGateStream {
    private let net: any LiveGateNet
    private let features: UnsafeMutablePointer<Float>
    private let cosIn: UnsafeMutablePointer<Float>
    private let sinIn: UnsafeMutablePointer<Float>
    private let maskIn: UnsafeMutablePointer<Float>
    private let masks: UnsafeMutablePointer<Float>
    /// Which backend runs the network: "Core ML" or "ONNX Runtime".
    public let backend: String

    private let fft = Fft(size: LiveGate.nFft)
    private let window: [Float]
    private var re = [Float](repeating: 0, count: LiveGate.nFft)
    private var im = [Float](repeating: 0, count: LiveGate.nFft)
    /// The next frame's samples, per channel: [t·512 − 1024, t·512 − 1024 + `have`).
    private var frameL = [Float](repeating: 0, count: LiveGate.nFft)
    private var frameR = [Float](repeating: 0, count: LiveGate.nFft)
    private var have = LiveGate.nFft / 2 // the 1024 zeros before the stream
    /// The frame's spectrum per channel, raw (not scaled), and each stem's mono spectrum.
    private var specRe: [Float]
    private var specIm: [Float]
    private var monoRe: [Float]
    private var monoIm: [Float]
    /// Overlap-add of each stem over [t·512 − 1024, t·512 + 1024), and of the squared window.
    private var ola: [Float]
    private var wsum = [Float](repeating: 0, count: LiveGate.nFft)
    /// The samples just made final, planar: stem after stem, `LiveGate.hop` each.
    private var out: [Float]
    /// One bin's five stem values, for the routing.
    private let estRe = UnsafeMutablePointer<Float>.allocate(capacity: LiveGate.stems.count)
    private let estIm = UnsafeMutablePointer<Float>.allocate(capacity: LiveGate.stems.count)
    private var routing: StemRouting?
    /// The kind of music, for the lanes' routing (`StemRouting`), from the next frame on. Nil: the model's own
    /// split, untouched (what the tests hold to the trained model). The app always sets one.
    public var style: SongStyle? {
        get { routing?.style }
        set {
            if newValue != routing?.style {
                routing = newValue.map { StemRouting(style: $0, bins: LiveGate.bins, nFft: LiveGate.nFft, rate: LiveGate.sampleRate) }
            }
        }
    }

    // The level: the last four seconds, per channel, and their running sums.
    private var levelL = [Float](repeating: 0, count: LiveGate.levelWindow)
    private var levelR = [Float](repeating: 0, count: LiveGate.levelWindow)
    private var levelPos = 0
    private var received: Int64 = 0
    private var sum = 0.0
    private var sumSq = 0.0

    /// Frames done: the next frame's position.
    public private(set) var frame: Int64 = 0
    /// The slot the next frame's key and value go in, and how many slots hold a frame.
    private var slot = 0
    private var filled = 0
    /// Network time of the frames so far, for the separator's load figure.
    public private(set) var networkNanos: Int64 = 0

    deinit {
        estRe.deallocate()
        estIm.deallocate()
    }

    private init(net: any LiveGateNet, backend: String) {
        self.net = net
        self.backend = backend
        features = net.features
        cosIn = net.cosIn
        sinIn = net.sinIn
        maskIn = net.maskIn
        masks = net.masks
        let n = LiveGate.nFft
        // torch.hann_window(n): periodic.
        window = (0..<n).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(n))) }
        specRe = [Float](repeating: 0, count: LiveGate.channels * LiveGate.bins)
        specIm = [Float](repeating: 0, count: LiveGate.channels * LiveGate.bins)
        monoRe = [Float](repeating: 0, count: LiveGate.stems.count * LiveGate.bins)
        monoIm = [Float](repeating: 0, count: LiveGate.stems.count * LiveGate.bins)
        ola = [Float](repeating: 0, count: LiveGate.stems.count * n)
        out = [Float](repeating: 0, count: LiveGate.stems.count * LiveGate.hop)
        // Every slot hidden until a frame fills it; the frame itself (the last entry) always attended to.
        for i in 0..<LiveGate.slots { maskIn[i] = LiveGate.maskOff }
        maskIn[LiveGate.slots] = 0
    }

    /// Loads the model: a compiled Core ML model (`.mlmodelc`) runs on Core ML, anything else (`.onnx`) on ONNX
    /// Runtime with `threads` intra-op threads, 1 to 4.
    public static func open(env: ORTEnv, modelFile: URL, threads: Int) throws -> LiveGateStream {
        if modelFile.pathExtension == "mlmodelc" {
            return LiveGateStream(net: try CoreMLLiveNet(modelFile: modelFile), backend: "Core ML")
        }
        return LiveGateStream(net: try OrtLiveNet(env: env, modelFile: modelFile, threads: threads), backend: "ONNX Runtime")
    }

    /// Takes `count` more stereo samples of the stream. For every frame they complete, `emit` receives the
    /// samples just made final, planar (`LiveGate.stems.count` × `count` floats, stem after stem in
    /// `LiveGate.stems` order) — 512 at a time once the stream is two frames in.
    public func feed(left: UnsafePointer<Float>, right: UnsafePointer<Float>, count: Int,
                     emit: (UnsafePointer<Float>, Int) throws -> Void) throws {
        var i = 0
        while i < count {
            let take = min(count - i, LiveGate.nFft - have)
            for j in 0..<take {
                let l = left[i + j], r = right[i + j]
                frameL[have + j] = l
                frameR[have + j] = r
                addLevel(l, r)
            }
            have += take
            i += take
            if have == LiveGate.nFft {
                try step()
                if frame >= 3 {
                    try out.withUnsafeBufferPointer { try emit($0.baseAddress!, LiveGate.hop) }
                }
            }
        }
    }

    /// Takes one sample pair into the last four seconds' running sums.
    @inline(__always)
    private func addLevel(_ l: Float, _ r: Float) {
        if received >= Int64(LiveGate.levelWindow) {
            let ol = Double(levelL[levelPos]), or = Double(levelR[levelPos])
            sum -= ol + or
            sumSq -= ol * ol + or * or
        }
        levelL[levelPos] = l
        levelR[levelPos] = r
        let dl = Double(l), dr = Double(r)
        sum += dl + dr
        sumSq += dl * dl + dr * dr
        levelPos += 1
        if levelPos == LiveGate.levelWindow { levelPos = 0 }
        received += 1
    }

    /// torch's std, unbiased, over both channels of the last four seconds; at least 1e-5.
    private func level() -> Float {
        // Every four seconds the running sums start over from the samples themselves, so rounding never builds up.
        if frame % 344 == 0 && received >= Int64(LiveGate.levelWindow) {
            var s = 0.0, q = 0.0
            for k in 0..<LiveGate.levelWindow {
                let l = Double(levelL[k]), r = Double(levelR[k])
                s += l + r
                q += l * l + r * r
            }
            sum = s
            sumSq = q
        }
        let n = 2.0 * Double(min(received, Int64(LiveGate.levelWindow)))
        if n < 2 { return 1e-5 }
        let variance = max((sumSq - sum * sum / n) / (n - 1), 0)
        return Float(max(variance.squareRoot(), 1e-5))
    }

    /// One frame: the network, the stems' spectra, the overlap-add; then the frame window moves on by a hop.
    private func step() throws {
        let nFft = LiveGate.nFft, hop = LiveGate.hop, bins = LiveGate.bins, half = nFft / 2
        let stems = LiveGate.stems.count, channels = LiveGate.channels
        let scale = level()

        // The STFT of each channel: raw for the masks, over the level for the network.
        for c in 0..<channels {
            let x = c == 0 ? frameL : frameR
            for i in 0..<nFft {
                re[i] = x[i] * window[i]
                im[i] = 0
            }
            fft.transform(&re, &im)
            for f in 0..<bins {
                specRe[c * bins + f] = re[f]
                specIm[c * bins + f] = im[f]
                let k = (f * channels + c) * 2
                features[k] = re[f] / scale
                features[k + 1] = im[f] / scale
            }
        }

        // The new frame's rotary angles, reduced modulo 2π in double precision so an hours-long stream loses
        // nothing; the graph wants them per head as c0…c7 c0…c7, for each of the six heads.
        let t = Double(frame), halfHead = LiveGate.headDim / 2
        for (i, inv) in LiveGate.rotaryInv.enumerated() {
            let a = (t * inv).truncatingRemainder(dividingBy: 2 * Double.pi)
            let c = Float(cos(a)), s = Float(sin(a))
            for h in 0..<LiveGate.heads {
                let k = h * LiveGate.headDim + i
                cosIn[k] = c
                cosIn[k + halfHead] = c
                sinIn[k] = s
                sinIn[k + halfHead] = s
            }
        }

        // The network, which keeps the new frame's key and value in the oldest slot; the mask then lets it through.
        let t0 = nanoTime()
        try net.run(slot: slot)
        networkNanos += nanoTime() - t0
        maskIn[slot] = 0
        slot = (slot + 1) % LiveGate.slots
        filled = min(filled + 1, LiveGate.slots)

        // Masks × the raw spectrum, mixture consistency, the lanes' routing, and the two channels averaged.
        for f in 0..<bins {
            for s in 0..<stems {
                monoRe[s * bins + f] = 0
                monoIm[s * bins + f] = 0
            }
            for c in 0..<channels {
                let xr = specRe[c * bins + f], xi = specIm[c * bins + f]
                var sr: Float = 0, si: Float = 0
                for s in 0..<stems {
                    let m = ((s * channels + c) * bins + f) * 2
                    let mr = masks[m], mi = masks[m + 1]
                    let er = mr * xr - mi * xi, ei = mr * xi + mi * xr
                    estRe[s] = er
                    estIm[s] = ei
                    sr += er
                    si += ei
                }
                let lr = (xr - sr) / Float(stems), li = (xi - si) / Float(stems)
                for s in 0..<stems {
                    estRe[s] += lr
                    estIm[s] += li
                }
                routing?.apply(estRe, estIm, bin: f)
                for s in 0..<stems {
                    monoRe[s * bins + f] += 0.5 * estRe[s]
                    monoIm[s * bins + f] += 0.5 * estIm[s]
                }
            }
        }

        // The inverse STFT of each stem's mono spectrum, overlap-added; and the squared window, alike.
        let invN = 1 / Float(nFft)
        for s in 0..<stems {
            let base = s * bins
            // conj(FFT(conj(X))) / N of the full (Hermitian) spectrum: only the real part is wanted, which drops
            // the imaginary parts of DC and Nyquist, as torch.istft's C2R transform does.
            for f in 0..<bins {
                re[f] = monoRe[base + f]
                im[f] = -monoIm[base + f]
            }
            for f in 1..<half {
                re[nFft - f] = monoRe[base + f]
                im[nFft - f] = monoIm[base + f]
            }
            fft.transform(&re, &im)
            let o = s * nFft
            for i in 0..<nFft { ola[o + i] += re[i] * invN * window[i] }
        }
        for i in 0..<nFft { wsum[i] += window[i] * window[i] }

        // The first hop of the span is final now: out, then everything moves on by a hop.
        for s in 0..<stems {
            let o = s * nFft
            for i in 0..<hop { out[s * hop + i] = wsum[i] > 1e-11 ? ola[o + i] / wsum[i] : 0 }
            for i in 0..<(nFft - hop) { ola[o + i] = ola[o + hop + i] }
            for i in (nFft - hop)..<nFft { ola[o + i] = 0 }
        }
        for i in 0..<(nFft - hop) { wsum[i] = wsum[hop + i] }
        for i in (nFft - hop)..<nFft { wsum[i] = 0 }
        for i in 0..<(nFft - hop) {
            frameL[i] = frameL[hop + i]
            frameR[i] = frameR[hop + i]
        }
        have = nFft - hop
        frame += 1
    }
}
