import AVFoundation
import Foundation
import Testing
@testable import SpectraStems

/// Where SpectraGate's model and fixture live on this Mac: never in git (the repository is public).
/// train/tools/export_spectragate.py writes them; SPECTRAGATE_DIR overrides ~/stems-models.
enum GateFiles {
    static let dir: URL = {
        if let env = ProcessInfo.processInfo.environment["SPECTRAGATE_DIR"] { return URL(fileURLWithPath: env) }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("stems-models")
    }()

    static let model: URL? = {
        let url = dir.appendingPathComponent("\(Gate.asset).onnx")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }()

    static let fixture: URL? = {
        let url = dir.appendingPathComponent("\(Gate.asset)-fixture.bin")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }()

    static let missing = "SpectraGate's model or fixture is not in ~/stems-models (train/tools/export_spectragate.py writes them)"
}

extension StemsTests {
    @Suite(.enabled(if: GateFiles.model != nil && GateFiles.fixture != nil, Comment(rawValue: GateFiles.missing)))
    struct GateTests {
        /// The whole Swift pipeline — level, STFT, the ONNX network, mixture consistency, inverse STFT — against
        /// the trained model itself (PyTorch, run by the export on the same made-up hardstyle chunk).
        @Test func oneChunkMatchesTheTrainedModel() throws {
            let n = Gate.chunk
            let raw = try Data(contentsOf: GateFiles.fixture!)
            let floats: [Float] = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            #expect(floats.count == 2 * n + Gate.stems.count * 2 * n, "the fixture has the wrong size")
            let left = Array(floats[0..<n]), right = Array(floats[n..<2 * n])
            let session = try GateSession.open(env: OrtEnvironment.getEnvironment(), modelFile: GateFiles.model!, threads: 4)
            let out = Gate.stems.map { _ in UnsafeMutablePointer<Float>.allocate(capacity: n) }
            defer { out.forEach { $0.deallocate() } }
            let t0 = Date()
            try left.withUnsafeBufferPointer { l in
                try right.withUnsafeBufferPointer { r in try session.separate(left: l.baseAddress!, right: r.baseAddress!, into: out) }
            }
            let seconds = Date().timeIntervalSince(t0)
            print("SpectraGate: one 4 s chunk in \(String(format: "%.2f", seconds)) s on this Mac (4 threads)")
            for (s, stem) in Gate.stems.enumerated() {
                let base = 2 * n + s * 2 * n
                var err = 0.0, ref = 0.0
                for i in 0..<n {
                    let want = 0.5 * (Double(floats[base + i]) + Double(floats[base + n + i]))
                    let d = Double(out[s][i]) - want
                    err += d * d
                    ref += want * want
                }
                let sdr = 10 * log10(ref / max(err, 1e-30))
                print("  \(stem.label): \(String(format: "%.1f", sdr)) dB against the model")
                #expect(sdr > 60, "\(stem.label) does not match the trained model (\(sdr) dB)")
            }
        }

        /// The stereo stems the player plays, channel by channel, against the trained model's own.
        @Test func oneChunkInStereoMatchesTheTrainedModel() throws {
            let n = Gate.chunk
            let raw = try Data(contentsOf: GateFiles.fixture!)
            let floats: [Float] = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            let left = Array(floats[0..<n]), right = Array(floats[n..<2 * n])
            let session = try GateSession.open(env: OrtEnvironment.getEnvironment(), modelFile: GateFiles.model!, threads: 4)
            let outL = Gate.stems.map { _ in UnsafeMutablePointer<Float>.allocate(capacity: n) }
            let outR = Gate.stems.map { _ in UnsafeMutablePointer<Float>.allocate(capacity: n) }
            defer { (outL + outR).forEach { $0.deallocate() } }
            try left.withUnsafeBufferPointer { l in
                try right.withUnsafeBufferPointer { r in
                    try session.separate(left: l.baseAddress!, right: r.baseAddress!, intoLeft: outL, intoRight: outR)
                }
            }
            for (s, stem) in Gate.stems.enumerated() {
                for (c, out) in [outL[s], outR[s]].enumerated() {
                    let base = 2 * n + s * 2 * n + c * n
                    var err = 0.0, ref = 0.0
                    for i in 0..<n {
                        let want = Double(floats[base + i])
                        err += (Double(out[i]) - want) * (Double(out[i]) - want)
                        ref += want * want
                    }
                    let sdr = 10 * log10(ref / max(err, 1e-30))
                    #expect(sdr > 60, "\(stem.label) \(c == 0 ? "left" : "right") does not match the trained model (\(sdr) dB)")
                }
            }
        }

        /// A whole file, ahead of the playhead: every chunk gets done, and the five stems add back up to the mix
        /// across the crossfades (to Float16's precision).
        @Test func aFileIsSeparatedEndToEndAndTheStemsSumToTheMix() throws {
            let seconds = 11.0
            let rate = Double(Gate.sampleRate)
            let frames = Int(seconds * rate)
            var l = [Float](repeating: 0, count: frames), r = [Float](repeating: 0, count: frames)
            var seed: UInt64 = 7
            for i in 0..<frames {
                seed = seed &* 6364136223846793005 &+ 1442695040888963407
                let noise = Float(Int64(bitPattern: seed >> 11) % 1000) / 20000
                let t = Double(i) / rate
                let kick = Float(sin(2 * .pi * 55 * t) * exp(-(t.truncatingRemainder(dividingBy: 0.5)) * 12))
                l[i] = 0.4 * kick + 0.2 * Float(sin(2 * .pi * 440 * t)) + noise
                r[i] = 0.4 * kick + 0.2 * Float(sin(2 * .pi * 660 * t)) - noise
            }
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("gate-test-\(UUID().uuidString).wav")
            defer { try? FileManager.default.removeItem(at: url) }
            let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)!
            do {
                let file = try AVAudioFile(forWriting: url, settings: format.settings)
                let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames))!
                buf.frameLength = AVAudioFrameCount(frames)
                buf.floatChannelData![0].update(from: l, count: frames)
                buf.floatChannelData![1].update(from: r, count: frames)
                try file.write(from: buf)
            }

            let gate = GateFileStems(fileURL: url, modelFile: GateFiles.model!, threads: 4)
            gate.setActive(true)
            gate.want(Int64(5 * rate)) // start in the middle, as after a seek: the rest must still get done
            gate.start()
            let deadline = Date().addingTimeInterval(180)
            while Date() < deadline {
                if case let .running(done, _, _) = gate.status, done >= 1 { break }
                if case let .failed(message) = gate.status { Issue.record("failed: \(message)"); return }
                Thread.sleep(forTimeInterval: 0.2)
            }
            if case let .running(done, speed, _) = gate.status {
                print("SpectraGate: \(seconds) s file done (\(Int(done * 100)) %), \(String(format: "%.1f", speed))× real time")
            }
            gate.stop()
            #expect(gate.length == Int64(frames))

            var sum = [Float](repeating: 0, count: frames)
            var lane = [Float](repeating: 0, count: frames)
            for stem in Gate.stems {
                let ok = lane.withUnsafeMutableBufferPointer { gate.read(stem, from: 0, count: frames, into: $0.baseAddress!) }
                #expect(ok, "\(stem.label) is not ready")
                for i in 0..<frames { sum[i] += lane[i] }
            }
            var worst: Float = 0, peak: Float = 0
            for i in 0..<frames {
                let mix = 0.5 * (l[i] + r[i])
                worst = max(worst, abs(sum[i] - mix))
                peak = max(peak, abs(mix))
            }
            print("stems summed vs the mix: worst \(worst), peak \(peak)")
            #expect(worst < 0.01 * peak, "the stems do not add back up to the mix")

            // In stereo too, channel by channel: what the player plays.
            let tracks = try #require(gate.feed.tracks)
            for (c, want) in [l, r].enumerated() {
                var worstC: Float = 0
                for i in 0..<frames {
                    var sumC: Float = 0
                    for s in 0..<Gate.stems.count { sumC += Float(tracks.channel(s, c)[i]) }
                    worstC = max(worstC, abs(sumC - want[i]))
                }
                #expect(worstC < 0.01 * peak, "channel \(c)'s stems do not add back up to it (\(worstC))")
            }
        }
    }
}
