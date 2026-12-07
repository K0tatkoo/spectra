import CoreML
import Foundation
import Testing
import SpectraCore
@testable import SpectraStems

/// Where SpectraGate live's model and fixture live on this Mac: never in git (the repository is public).
/// train/tools/export_spectragate_live.py writes them; SPECTRAGATE_DIR overrides ~/stems-models.
enum LiveGateFiles {
    static let model: URL? = {
        let url = GateFiles.dir.appendingPathComponent("\(LiveGate.asset).onnx")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }()

    static let fixture: URL? = {
        let url = GateFiles.dir.appendingPathComponent("\(LiveGate.asset)-fixture.bin")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }()

    /// The Core ML package (train/tools/export_spectragate_coreml.py), compiled here as the app build compiles it;
    /// nil without it.
    static let coreML: URL? = {
        let url = GateFiles.dir.appendingPathComponent("\(LiveGate.asset).mlpackage")
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let out = FileManager.default.temporaryDirectory.appendingPathComponent("spectra-coreml-\(UUID().uuidString)")
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        p.arguments = ["coremlcompiler", "compile", url.path, out.path]
        p.standardOutput = FileHandle.nullDevice
        guard (try? p.run()) != nil else { return nil }
        p.waitUntilExit()
        let compiled = out.appendingPathComponent("\(LiveGate.asset).mlmodelc")
        return p.terminationStatus == 0 && FileManager.default.fileExists(atPath: compiled.path) ? compiled : nil
    }()

    /// The two ways the app can run the model, and how close each is held to the trained model: ONNX Runtime in
    /// fp32 to float rounding, Core ML in fp16 to fp16's (the export measured 62.7 dB under the mix).
    enum Backend: String, CaseIterable, CustomStringConvertible {
        case onnx = "ONNX Runtime", coreML = "Core ML"
        var description: String { rawValue }
        var model: URL? { self == .onnx ? LiveGateFiles.model : LiveGateFiles.coreML }
        var floorDb: Double { self == .onnx ? 70 : 58 }
    }

    static let missing = "SpectraGate live's model or fixture is not in ~/stems-models (train/tools/export_spectragate_live.py writes them)"

    /// The fixture's mix (2 × n: left, then right) and the model's own mono stems for it (5 × n).
    static func load() throws -> (n: Int, mix: [Float], stems: [Float]) {
        let raw = try Data(contentsOf: fixture!)
        let floats: [Float] = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let n = floats.count / (2 + LiveGate.stems.count)
        return (n, Array(floats[0..<(2 * n)]), Array(floats[(2 * n)...]))
    }
}

extension StemsTests {
    @Suite(.enabled(if: LiveGateFiles.model != nil && LiveGateFiles.fixture != nil, Comment(rawValue: LiveGateFiles.missing)))
    struct LiveGateTests {
        /// The whole Swift stream — level, STFT, the step with its memory of keys and values (ONNX Runtime's ring
        /// or Core ML's state), mixture consistency, the overlap-added inverse STFT — against the trained model
        /// streaming the same made-up hardstyle stretch itself (PyTorch, `separate_streaming` one frame at a time).
        /// The audio goes in in uneven pieces, as a capture delivers it; 8 s is past 255 frames, so the ring wraps.
        @Test(arguments: LiveGateFiles.Backend.allCases)
        func aStreamMatchesTheTrainedModel(_ backend: LiveGateFiles.Backend) throws {
            let model = try #require(backend.model, "no \(backend) model in ~/stems-models")
            let (n, mix, stems) = try LiveGateFiles.load()
            let stream = try LiveGateStream.open(env: OrtEnvironment.getEnvironment(), modelFile: model, threads: 1)
            #expect(stream.backend == backend.rawValue)
            let count = LiveGate.stems.count
            var got = [[Float]](repeating: [], count: count)
            var pos = 0
            var piece = 0
            let t0 = Date()
            try mix.withUnsafeBufferPointer { m in
                let left = m.baseAddress!, right = m.baseAddress! + n
                while pos < n {
                    let take = min(n - pos, [1, 257, 1024, 941, 4096, 512][piece % 6])
                    piece += 1
                    try stream.feed(left: left + pos, right: right + pos, count: take) { out, hop in
                        for s in 0..<count { got[s].append(contentsOf: UnsafeBufferPointer(start: out + s * hop, count: hop)) }
                    }
                    pos += take
                }
            }
            let seconds = Date().timeIntervalSince(t0)
            let frames = Int(stream.frame)
            print(String(format: "SpectraGate live on %@: %d frames in %.2f s on this Mac: %.2f ms a frame, network %.2f ms (a frame is 11.6 ms)",
                         backend.rawValue, frames, seconds, seconds * 1000 / Double(frames), Double(stream.networkNanos) / 1e6 / Double(frames)))
            let final = (frames - 2) * LiveGate.hop
            #expect(got[0].count == final, "the stream made \(got[0].count) final samples, not \(final)")
            // Against the level of the mix: the fixture's vocals and instruments are nearly silent, and an SDR of a
            // near-silent stem only measures float rounding.
            var mixEnergy = 0.0
            for i in 0..<final {
                let m = 0.5 * (Double(mix[i]) + Double(mix[n + i]))
                mixEnergy += m * m
            }
            for (s, stem) in LiveGate.stems.enumerated() {
                var err = 0.0, ref = 0.0
                for i in 0..<min(final, got[s].count) {
                    let want = Double(stems[s * n + i])
                    let d = Double(got[s][i]) - want
                    err += d * d
                    ref += want * want
                }
                let vsMix = 10 * log10(mixEnergy / max(err, 1e-30))
                let sdr = 10 * log10(max(ref, 1e-30) / max(err, 1e-30))
                print(String(format: "  %@: error %.1f dB under the mix (SDR %.1f dB)", stem.label, vsMix, sdr))
                #expect(vsMix > backend.floorDb, "\(stem.label) on \(backend) does not match the trained model (\(vsMix) dB under the mix)")
            }
        }

        /// The separator's worker, fed real stereo the way the app feeds it — capture-sized blocks, the worker
        /// reading whatever has come in — makes the same five stems as the stream the model was checked against.
        /// (The first version read the right channel from the wrong place whenever it read less than 4096
        /// samples at once, which live is nearly always: the model heard the mix hard-panned left.)
        @Test(arguments: LiveGateFiles.Backend.allCases)
        func theWorkerFedStereoInBlocksMatchesTheTrainedModel(_ backend: LiveGateFiles.Backend) throws {
            let model = try #require(backend.model, "no \(backend) model in ~/stems-models")
            let (n, mix, stems) = try LiveGateFiles.load()
            let sep = LiveGateSeparator(modelFile: model, maxBacklog: 120_000)
            // The rings hold 1.5 s: collect every stem as the worker writes it.
            let collected = Collected()
            let rings = sep.stems
            sep.onHop = { written in collected.take(rings, upTo: written) }
            sep.start()
            defer { sep.stop() }
            while case .loading = sep.status { Thread.sleep(forTimeInterval: 0.01) }
            var pos = 0
            var block = 0
            mix.withUnsafeBufferPointer { m in
                while pos < n {
                    let take = min(n - pos, [940, 941, 1024, 300][block % 4])
                    block += 1
                    sep.push(left: m.baseAddress! + pos, right: m.baseAddress! + n + pos, frames: take)
                    pos += take
                    // As live: the worker keeps up, so it reads each block as it comes, never a full 4096. Its output
                    // trails the input by 1536 samples, a part frame and a part hop at most.
                    while sep.input.written - sep.stems[0].written > 2560 { Thread.sleep(forTimeInterval: 0.0005) }
                }
            }
            // The worker waits for a whole hop, so the stream's last part of one stays unread.
            let whole = ((n - 1024) / LiveGate.hop - 1) * LiveGate.hop
            let deadline = Date().addingTimeInterval(20)
            while sep.stems[0].written < Int64(whole - LiveGate.hop) && Date() < deadline { Thread.sleep(forTimeInterval: 0.01) }
            Thread.sleep(forTimeInterval: 0.1)
            let final = Int(sep.stems[0].written)
            #expect(final >= whole - LiveGate.hop, "the worker made \(final) samples of \(whole)")
            if case let .running(_, skips, _) = sep.status { #expect(skips == 0) }
            var mixEnergy = 0.0
            for i in 0..<final {
                let m = 0.5 * (Double(mix[i]) + Double(mix[n + i]))
                mixEnergy += m * m
            }
            let all = collected.all
            for (s, stem) in LiveGate.stems.enumerated() {
                let got = all[stem.ordinal]
                try #require(got.count >= final)
                var err = 0.0
                for i in 0..<final {
                    let d = Double(got[i]) - Double(stems[s * n + i])
                    err += d * d
                }
                let vsMix = 10 * log10(mixEnergy / max(err, 1e-30))
                print(String(format: "  worker on %@, %@: error %.1f dB under the mix", backend.rawValue, stem.label, vsMix))
                #expect(vsMix > backend.floorDb, "\(stem.label) from the worker on \(backend) does not match the trained model (\(vsMix) dB)")
            }
        }

        /// The lanes' routing (`StemRouting`) on the fixture, per song style: the lanes still add up to the mix,
        /// the Bass/808 lane holds nothing above 1.4 kHz, and Electronic / Band & acoustic move most of one lane
        /// into the other.
        @Test(arguments: [SongStyle?.none, .any, .electronic, .band])
        func theRoutingKeepsTheSumAndMovesWhatItShould(_ style: SongStyle?) throws {
            let (n, mix, _) = try LiveGateFiles.load()
            let stream = try LiveGateStream.open(env: OrtEnvironment.getEnvironment(), modelFile: LiveGateFiles.model!, threads: 1)
            stream.style = style
            var lanes = [[Float]](repeating: [], count: 5)
            let count = min(n, 5 * LiveGate.sampleRate)
            try mix.withUnsafeBufferPointer { m in
                try stream.feed(left: m.baseAddress!, right: m.baseAddress! + n, count: count) { out, hop in
                    for s in 0..<5 { lanes[s].append(contentsOf: UnsafeBufferPointer(start: out + s * hop, count: hop)) }
                }
            }
            var worst: Float = 0
            for i in 0..<lanes[0].count {
                let sum = (0..<5).reduce(Float(0)) { $0 + lanes[$1][i] }
                worst = max(worst, abs(sum - 0.5 * (mix[i] + mix[n + i])))
            }
            #expect(worst < 1e-4, "\(String(describing: style)): the lanes do not add up to the mix (off by \(worst))")
            // Energy per lane, and the bass lane's above 1.6 kHz against its own.
            func energy(_ x: [Float]) -> Double { x.reduce(0.0) { $0 + Double($1) * Double($1) } }
            let e = lanes.map(energy)
            let fft = Fft(size: 4096)
            var hi = 0.0, all = 0.0
            var re = [Float](repeating: 0, count: 4096), im = [Float](repeating: 0, count: 4096)
            for start in stride(from: 0, to: lanes[3].count - 4096, by: 2048) {
                for i in 0..<4096 {
                    re[i] = lanes[3][start + i] * Float(0.5 - 0.5 * cos(2 * Double.pi * Double(i) / 4096))
                    im[i] = 0
                }
                fft.transform(&re, &im)
                for f in 0..<2049 {
                    let p = Double(re[f] * re[f] + im[f] * im[f])
                    all += p
                    if Double(f) * 44_100 / 4096 > 1600 { hi += p }
                }
            }
            let bassHigh = 10 * log10(hi / max(all, 1e-30))
            print(String(format: "  %@: vocals %.2e synth %.2e instruments %.2e bass %.2e drums %.2e · bass above 1.6 kHz %.1f dB",
                         style?.label ?? "the model's own", e[0], e[1], e[2], e[3], e[4], bassHigh))
            if style != nil { #expect(bassHigh < -60, "the Bass/808 lane still holds \(bassHigh) dB above 1.6 kHz") }
            if style == .electronic { #expect(e[2] < e[1] * 0.2, "Electronic left Instruments at \(e[2]) against Synth \(e[1])") }
            if style == .band { #expect(e[1] < e[2] * 0.2, "Band & acoustic left Synth at \(e[1]) against Instruments \(e[2])") }
        }

        /// How long a frame takes on this machine with 1, 2 and 4 threads (printed; a phone is measured in the app).
        @Test func speedByThreads() throws {
            let (n, mix, _) = try LiveGateFiles.load()
            for threads in [1, 2, 4] {
                let stream = try LiveGateStream.open(env: OrtEnvironment.getEnvironment(), modelFile: LiveGateFiles.model!, threads: threads)
                let count = min(n, 3 * LiveGate.sampleRate)
                let t0 = Date()
                try mix.withUnsafeBufferPointer { m in
                    try stream.feed(left: m.baseAddress!, right: m.baseAddress! + n, count: count) { _, _ in }
                }
                let ms = Date().timeIntervalSince(t0) * 1000 / Double(stream.frame)
                print(String(format: "SpectraGate live, %d thread(s): %.2f ms a frame (network %.2f), load %.2f",
                             threads, ms, Double(stream.networkNanos) / 1e6 / Double(stream.frame), ms / 11.61))
            }
        }

        /// The stems add back up to the mix, 46 ms late: mixture consistency, through the overlap-add.
        @Test(arguments: LiveGateFiles.Backend.allCases)
        func theStemsSumToTheMixDelayedByTheLatency(_ backend: LiveGateFiles.Backend) throws {
            let model = try #require(backend.model, "no \(backend) model in ~/stems-models")
            let (n, mix, _) = try LiveGateFiles.load()
            let stream = try LiveGateStream.open(env: OrtEnvironment.getEnvironment(), modelFile: model, threads: 1)
            var sum = [Float]()
            try mix.withUnsafeBufferPointer { m in
                try stream.feed(left: m.baseAddress!, right: m.baseAddress! + n, count: min(n, 3 * LiveGate.sampleRate)) { out, hop in
                    for i in 0..<hop {
                        var v: Float = 0
                        for s in 0..<LiveGate.stems.count { v += out[s * hop + i] }
                        sum.append(v)
                    }
                }
            }
            var worst: Float = 0
            for i in 0..<sum.count { worst = max(worst, abs(sum[i] - 0.5 * (mix[i] + mix[n + i]))) }
            #expect(worst < 1e-4, "the stems do not sum to the mix (off by \(worst))")
        }

        /// The Stems page as the engine drives it with SpectraGate live chosen: 48 kHz capture blocks in, at the
        /// pace of real audio, resampled, separated on the worker, five lanes out with the synth lane the model's
        /// own, the bass held on its note. Then StemgenRT chosen in Settings takes over without a restart. On the
        /// model the app runs: Core ML when it is here.
        @Test func theStemsPageRunsOnSpectraGateLive() throws {
            let stemgen = StemsFiles.stemModel
            let runner = ScopeRunner(rate: 48_000, modelURL: {
                guard let stemgen else { throw StemsError("no StemgenRT model here") }
                return stemgen
            }, liveGateURL: LiveGateFiles.coreML ?? LiveGateFiles.model!)
            var s = Settings()
            s.holdBass = true
            let rate = 48_000, block = 1024
            let blockMs = Float(block) * 1000 / Float(rate)
            var t = 0
            var buf = [Float](repeating: 0, count: block)
            func play(_ seconds: Double) -> [ScopeFrame] {
                var frames: [ScopeFrame] = []
                let until = t + Int(seconds * Double(rate))
                while t < until {
                    for i in 0..<block {
                        let x = Double(t + i) / Double(rate)
                        buf[i] = Float(0.3 * TestSignals.nesTriangle(55.0, x) + 0.2 * TestSignals.vibrato(330.0, x) + 0.4 * TestSignals.kick(x))
                    }
                    runner.process(buf, buf, frames: block, wants: .init(stems: true, hold: false, nes: false), settings: s, blockMs: blockMs)
                    t += block
                    if let f = runner.latest { frames.append(f) }
                    // Half real time: a debug build runs the stream around the model 2–3× slower than real time,
                    // and with every other test running beside it the worker skipped and the lock missed (30/40,
                    // on either backend). This checks the page's wiring; the speed is measured on the phone.
                    Thread.sleep(forTimeInterval: 2 * Double(blockMs) / 1000)
                }
                return frames
            }
            let frames = play(4.0)
            let info = try #require(frames.last?.stemsInfo, "the runner published nothing")
            print(String(format: "SpectraGate live in the runner: %@ load %.2f · %.1f ms per %.1f ms frame · skips %d · %.0f ms behind",
                         info.model ?? "?", info.load, info.msPerHop, info.hopMs, info.skips, info.latencyMs))
            #expect(info.state == .running)
            #expect(info.model == LiveGate.name)
            let names = frames.last!.stems.map(\.name)
            #expect(names == ["Vocals", "Synth", "Instruments", "Bass/808", "Drums"], "lanes: \(names)")
            let settled = frames.suffix(40).map { f in f.stems.first { $0.name == "Bass/808" }!.trace }
            let locked = settled.filter { $0.mode == .pitch && $0.note == "A1" }.count
            print("bass: \(locked)/\(settled.count) frames locked to A1")
            #expect(Double(locked) > Double(settled.count) * 0.8)

            if stemgen != nil {
                s.liveStemEngine = .stemgen
                let after = play(1.5)
                let now = try #require(after.last?.stemsInfo)
                print("then: \(now.model ?? "?") \(now.state), lanes \(after.last!.stems.map(\.name))")
                #expect(now.model == "StemgenRT")
            }
            runner.release()
        }
    }
}

/// Every stem a separator writes, gathered on its worker thread as it goes.
private final class Collected: @unchecked Sendable {
    private let lock = NSLock()
    private var stems = [[Float]](repeating: [], count: Stem.allCases.count)
    private var done: Int64 = 0
    private var scratch = [Float](repeating: 0, count: 8192)

    func take(_ rings: [HistoryRing], upTo written: Int64) {
        lock.lock()
        defer { lock.unlock() }
        let count = Int(written - done)
        if count <= 0 { return }
        if scratch.count < count { scratch = [Float](repeating: 0, count: count) }
        for (o, ring) in rings.enumerated() {
            ring.read(end: written, into: &scratch, count: count)
            stems[o].append(contentsOf: scratch[0..<count])
        }
        done = written
    }

    var all: [[Float]] {
        lock.lock()
        defer { lock.unlock() }
        return stems
    }
}

