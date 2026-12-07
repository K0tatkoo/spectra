import Foundation
import OnnxRuntimeBindings
import SpectraCore
import SpectraStems

/// The stems and the held-still scopes, as the engine drives them: the ported
/// ScopeRunner, with its models from the app bundle. The StemgenRT model is
/// put there by the build (tools/stem-model.sh), and so are SpectraGate and
/// SpectraGate live (tools/spectragate-model.sh); the synth model and the
/// licences are the Android app's own files.
enum StemModels {
    struct Missing: Error, CustomStringConvertible {
        let description: String
    }

    /// The synth splitter's model, or nil in a build without one.
    static let synthURL = Bundle.main.url(forResource: "synth-split", withExtension: "onnx")

    static var hasSynth: Bool { synthURL != nil }

    /// SpectraGate, Spectra's own model, or nil in a build without it (ios/tools/spectragate-model.sh copies it
    /// from ~/stems-models at build time: it is not in git).
    static let gateURL = Bundle.main.url(forResource: Gate.asset, withExtension: "onnx")

    static var hasGate: Bool { gateURL != nil }

    /// SpectraGate live, Spectra's own live model for the mic and other apps, or nil in a build without it
    /// (copied like SpectraGate: not in git): the Core ML model, run on the CPU in half the time, else the ONNX one.
    static let liveGateURL = Bundle.main.url(forResource: LiveGate.asset, withExtension: "mlmodelc")
        ?? Bundle.main.url(forResource: LiveGate.asset, withExtension: "onnx")

    static var hasLiveGate: Bool { liveGateURL != nil }

    /// Whether the live input is separated by SpectraGate live: chosen in Settings, and in this build.
    static func liveGate(_ s: Settings) -> Bool { s.liveStemEngine == .gate && hasLiveGate }

    static func makeRunner(rate: Int) -> HeldScopes {
        let modelURL: () throws -> URL = {
            guard let url = Bundle.main.url(forResource: "stemgen-rt-hop128", withExtension: "onnx") else {
                throw Missing(description: "The stem model is missing from this build.")
            }
            return url
        }
        var synthModel: (@Sendable () throws -> SplitModel)? = nil
        if let url = synthURL {
            synthModel = { @Sendable () throws -> SplitModel in
                let env: ORTEnv = try OrtEnvironment.getEnvironment()
                return try OnnxMaskNet.open(env: env, modelFile: url)
            }
        }
        return ScopeRunner(rate: rate, modelURL: modelURL, synthModel: synthModel, liveGateURL: liveGateURL)
    }
}

extension ScopeRunner: HeldScopes {
    func process(_ left: UnsafePointer<Float>, _ right: UnsafePointer<Float>?, frames: Int,
                 wants: ScopeWants, settings: Settings, blockMs: Float) {
        process(left, right, frames: frames, wants: Wants(stems: wants.stems, hold: wants.hold, nes: wants.nes),
                settings: settings, blockMs: blockMs)
    }

    /// A file is picked: SpectraGate separates it ahead of the playhead, when this build has the model — from
    /// the moment it is picked when `separateNow`, playing or paused. Four threads: it is background work,
    /// and the more of the song is ready, the further a seek can land.
    func attachFile(_ url: URL?, separateNow: Bool, style: SongStyle, player: StemPlayer?,
                    playhead: @escaping @Sendable () -> Int64) {
        stemPlayer = player
        guard let url, let model = StemModels.gateURL else {
            attachFile(nil as GateFileStems?, playhead: playhead)
            return
        }
        attachFile(GateFileStems(fileURL: url, modelFile: model, threads: 4, playhead: playhead, style: style),
                   separateNow: separateNow, playhead: playhead)
    }
}
