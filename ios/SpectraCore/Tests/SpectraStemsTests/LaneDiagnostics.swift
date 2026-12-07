import AVFoundation
import Foundation
import Testing
import SpectraCore
@testable import SpectraStems

/// A diagnostic, off unless asked for: a real song through the whole Stems page pipeline (48 kHz capture blocks,
/// the resampler, the live separator, the held-still locks) with each live model, every published lane written to
/// JSON for plotting. SPECTRA_DIAG_WAV = a stereo file at the capture rate, SPECTRA_DIAG_START / _SECONDS = the
/// stretch, SPECTRA_DIAG_OUT = the JSON.
enum LaneDiag {
    static let env = ProcessInfo.processInfo.environment
    static let wav = env["SPECTRA_DIAG_WAV"].map { URL(fileURLWithPath: $0) }
}

extension StemsTests {
    @Suite(.enabled(if: LaneDiag.wav != nil && LiveGateFiles.model != nil && StemsFiles.stemModel != nil))
    struct LaneDiagnostics {
        /// The same stretch through the app's resampler into the stream, and (SPECTRA_DIAG_WAV44, the song at
        /// 44.1 kHz) straight into it: each stem's level, and both written as float32 for comparing.
        @Test func resampledAgainstNative() throws {
            func read(_ url: URL, _ startS: Double, _ seconds: Double) throws -> (Int, [Float], [Float]) {
                let f = try AVAudioFile(forReading: url)
                let rate = Int(f.processingFormat.sampleRate)
                f.framePosition = AVAudioFramePosition(startS * Double(rate))
                let count = AVAudioFrameCount(seconds * Double(rate))
                let b = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: count)!
                try f.read(into: b, frameCount: count)
                let n = Int(b.frameLength)
                return (rate, Array(UnsafeBufferPointer(start: b.floatChannelData![0], count: n)),
                        Array(UnsafeBufferPointer(start: b.floatChannelData![1], count: n)))
            }
            let startS = Double(LaneDiag.env["SPECTRA_DIAG_START"] ?? "0")!
            let seconds = Double(LaneDiag.env["SPECTRA_DIAG_SECONDS"] ?? "10")!
            var inputs: [(String, [Float], [Float])] = []
            let (rate, l48, r48) = try read(LaneDiag.wav!, startS, seconds)
            let rs = Resampler(inRate: rate, outRate: 44_100)
            var ol = [Float](), or = [Float]()
            var outL = [Float](repeating: 0, count: 8192), outR = [Float](repeating: 0, count: 8192)
            var pos = 0
            while pos + 1024 <= l48.count {
                let n = l48.withUnsafeBufferPointer { lp in r48.withUnsafeBufferPointer { rp in
                    outL.withUnsafeMutableBufferPointer { a in outR.withUnsafeMutableBufferPointer { b in
                        rs.process(lp.baseAddress! + pos, rp.baseAddress! + pos, frames: 1024, outL: a.baseAddress!, outR: b.baseAddress!)
                    } }
                } }
                ol.append(contentsOf: outL[0..<n]); or.append(contentsOf: outR[0..<n])
                pos += 1024
            }
            inputs.append(("resampled", ol, or))
            if let w44 = LaneDiag.env["SPECTRA_DIAG_WAV44"] {
                let (_, l, r) = try read(URL(fileURLWithPath: w44), startS, seconds)
                inputs.append(("native", l, r))
            }
            for (name, l, r) in inputs {
                let stream = try LiveGateStream.open(env: OrtEnvironment.getEnvironment(), modelFile: LiveGateFiles.model!, threads: 1)
                var stems = [[Float]](repeating: [], count: 5)
                try l.withUnsafeBufferPointer { lp in try r.withUnsafeBufferPointer { rp in
                    try stream.feed(left: lp.baseAddress!, right: rp.baseAddress!, count: min(l.count, r.count)) { out, hop in
                        for s in 0..<5 { stems[s].append(contentsOf: UnsafeBufferPointer(start: out + s * hop, count: hop)) }
                    }
                } }
                func db(_ x: ArraySlice<Float>) -> Double { 10 * log10(x.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(max(x.count, 1)) + 1e-24) }
                let from = 5 * 44_100
                let inDb = db(l[from...])
                print("\(name): input L \(String(format: "%.1f", inDb)) dB; " + LiveGate.stems.enumerated().map { i, st in
                    "\(st.label) \(String(format: "%.1f", db(stems[i][from...])))" }.joined(separator: " "))
                let out = (LaneDiag.env["SPECTRA_DIAG_OUT"] ?? "/tmp/x") + ".\(name).f32"
                let flat = [l, r].flatMap { $0 } + stems.flatMap { $0 }
                try flat.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: out))
            }
        }

        @Test func dumpTheLanesOfASong() throws {
            let file = try AVAudioFile(forReading: LaneDiag.wav!)
            let rate = Int(file.processingFormat.sampleRate)
            let start = AVAudioFramePosition(Double(LaneDiag.env["SPECTRA_DIAG_START"] ?? "0")! * Double(rate))
            let seconds = Double(LaneDiag.env["SPECTRA_DIAG_SECONDS"] ?? "10")!
            let count = AVAudioFrameCount(seconds * Double(rate))
            file.framePosition = start
            let buf = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: count)!
            try file.read(into: buf, frameCount: count)
            let n = Int(buf.frameLength)
            let l = Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: n))
            let r = Array(UnsafeBufferPointer(start: buf.floatChannelData![file.processingFormat.channelCount > 1 ? 1 : 0], count: n))
            var dump: [String: Any] = ["rate": rate, "start": Double(start) / Double(rate)]
            for (engine, style) in [(LiveStemEngine.gate, SongStyle.any), (.gate, .electronic), (.stemgen, .any)] {
                let model = StemsFiles.stemModel!
                let runner = ScopeRunner(rate: rate, modelURL: { model }, liveGateURL: LiveGateFiles.model!)
                var s = Settings()
                s.liveStemEngine = engine
                s.songStyle = style
                s.holdBass = true
                let block = 1024
                let blockMs = Float(block) * 1000 / Float(rate)
                var frames: [[String: Any]] = []
                var pos = 0
                var lastInfo = ""
                while pos + block <= n {
                    l.withUnsafeBufferPointer { lp in
                        r.withUnsafeBufferPointer { rp in
                            runner.process(lp.baseAddress! + pos, rp.baseAddress! + pos, frames: block,
                                           wants: .init(stems: true, hold: false, nes: false), settings: s, blockMs: blockMs)
                        }
                    }
                    pos += block
                    // Slower than real time, so the worker never has to skip on a warm Mac.
                    Thread.sleep(forTimeInterval: Double(blockMs) * 1.6 / 1000)
                    guard let f = runner.latest, Double(pos) / Double(rate) > 4 else { continue }
                    if let info = f.stemsInfo { lastInfo = "\(info.model ?? "?") load \(info.load) skips \(info.skips)" }
                    var lanes: [String: Any] = [:]
                    for lane in f.stems {
                        lanes[lane.name] = ["mode": "\(lane.trace.mode)", "hz": lane.trace.hz, "note": lane.trace.note,
                                            "level": lane.trace.levelDb, "points": lane.trace.points]
                    }
                    frames.append(["t": Double(pos) / Double(rate), "lanes": lanes])
                }
                runner.release()
                let key = engine == .gate ? "\(engine.label) \(style.label)" : engine.label
                print("\(key): \(frames.count) frames, \(lastInfo)")
                dump[key] = frames
            }
            let out = URL(fileURLWithPath: LaneDiag.env["SPECTRA_DIAG_OUT"] ?? "/tmp/lanes.json")
            try JSONSerialization.data(withJSONObject: dump).write(to: out)
        }
    }
}

/// A diagnostic, off unless asked for: a song file through the app's own file separation (`GateFileStems`,
/// SpectraGateV11 with the lanes' routing) once per Song style, each lane's level printed in dB under the mix,
/// window by window. SPECTRA_DIAG_FILE = the song, SPECTRA_DIAG_SECONDS = how much of it from the start.
extension StemsTests {
    @Suite(.enabled(if: LaneDiag.env["SPECTRA_DIAG_FILE"] != nil && GateFiles.model != nil))
    struct FileLaneDiagnostics {
        @Test func fileLanesPerSongStyle() throws {
            let url = URL(fileURLWithPath: LaneDiag.env["SPECTRA_DIAG_FILE"]!)
            let seconds = Double(LaneDiag.env["SPECTRA_DIAG_SECONDS"] ?? "24")!
            let window = Double(LaneDiag.env["SPECTRA_DIAG_WINDOW"] ?? "2")!
            let n = Int(seconds * Double(Gate.sampleRate))
            for style in SongStyle.allCases {
                let gate = GateFileStems(fileURL: url, modelFile: GateFiles.model!, threads: 4, style: style)
                gate.setActive(true)
                gate.want(0)
                gate.start()
                while !(gate.length > 0 && stride(from: 0, to: n, by: Gate.step).allSatisfy { gate.isReady(at: Int64($0)) }) {
                    if case let .failed(message) = gate.status { Issue.record("\(message)"); return }
                    Thread.sleep(forTimeInterval: 0.2)
                }
                gate.stop()
                var lanes: [[Float]] = []
                for stem in Gate.stems {
                    var x = [Float](repeating: 0, count: n)
                    _ = x.withUnsafeMutableBufferPointer { gate.read(stem, from: 0, count: n, into: $0.baseAddress!) }
                    lanes.append(x)
                }
                print("== \(style.label): dB under the mix, per \(window) s — " + Gate.stems.map(\.label).joined(separator: " / "))
                let w = Int(window * Double(Gate.sampleRate))
                for k in 0..<(n / w) {
                    let r = k * w..<(k + 1) * w
                    var mix = 0.0
                    for i in r { var m: Float = 0; for l in lanes { m += l[i] }; mix += Double(m * m) }
                    let row = lanes.map { l -> String in
                        let e = r.reduce(0.0) { $0 + Double(l[$1] * l[$1]) }
                        return String(format: "%7.1f", 10 * log10(max(e, 1e-20) / max(mix, 1e-20)))
                    }
                    print(String(format: "%5.0f s ", Double(k) * window) + row.joined(separator: " "))
                }
            }
        }
    }
}
