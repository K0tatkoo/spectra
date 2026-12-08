import Foundation
import Testing
import SpectraFixtures
@testable import SpectraCore

/// The tempo tracker against the reference it was ported from,
/// tools/tempo/tempo.py (`tools/tempo/fixtures.py` writes Fixtures/tempo.*):
/// a synthetic drum track, 12 s of house at 128 BPM then 12 s of drum & bass
/// at 174, at 22.05 kHz, pushed in blocks of 1000 samples.
@Suite struct TempoTests {

    private func input(_ f: Fixture) -> [Float] { f.f32("input") }

    @Test func onsetsMatchReference() throws {
        let f = try Fixture.load("tempo")
        let x = input(f)
        let o = TempoOnsets(sampleRate: f.int("sampleRate"))
        #expect(o.hop == f.int("hop"))
        #expect(o.fftSize == f.int("fftSize"))
        #expect(o.bandCentres.count == f.int("bandCount"))
        #expect(mismatch(o.bandCentres, f.f64("bandCentres"), abs: 1e-9) == nil)
        var rows: [Float] = []
        let block = f.int("block")
        x.withUnsafeBufferPointer { all in
            var i = 0
            while i < all.count {
                let n = min(block, all.count - i)
                o.push(UnsafeBufferPointer(rebasing: all[i..<(i + n)])) { rows.append(contentsOf: $0) }
                i += n
            }
        }
        // vDSP's single-precision FFT and summation order against numpy's:
        // the log-band rises agree to a few 1e-4.
        #expect(mismatch(rows, f.f32("onsets"), abs: 2e-3, rel: 1e-3) == nil)
    }

    @Test func liveTrackerMatchesReference() throws {
        let f = try Fixture.load("tempo")
        let x = input(f)
        let t = TempoTracker(sampleRate: f.int("sampleRate"))
        t.recordBeats = true
        let block = f.int("block")
        x.withUnsafeBufferPointer { all in
            var i = 0
            while i < all.count {
                let n = min(block, all.count - i)
                t.push(UnsafeBufferPointer(rebasing: all[i..<(i + n)]))
                i += n
            }
        }
        let h = t.history
        #expect(mismatch(h.map(\.seconds), f.f64("liveSeconds"), abs: 1e-9) == nil)
        #expect(mismatch(h.map(\.estimate.bpm), f.f64("liveBpm"), abs: 0.01) == nil)
        #expect(mismatch(h.map(\.estimate.other), f.f64("liveOther"), abs: 0.01) == nil)
        #expect(mismatch(h.map(\.estimate.confidence), f.f64("liveConfidence"), abs: 1e-3) == nil)
        #expect(mismatch(h.map(\.estimate.activity), f.f64("liveActivity"), abs: 0, rel: 1e-3) == nil)
        #expect(h.map { Int32($0.estimate.steady ? 1 : 0) } == f.i32("liveSteady"))
        // the beat clock: the same ticks, to a hundredth of a frame
        #expect(mismatch(t.beats, f.f64("liveBeats"), abs: 0.05) == nil)
        // and the music: 128 for the first half, 174 by the end
        #expect(Swift.abs(h[10].estimate.bpm - 128) < 0.3)
        #expect(Swift.abs(h.last!.estimate.bpm - 174) < 0.5)
    }

    @Test func songMatchesReference() throws {
        let f = try Fixture.load("tempo")
        let env = f.f32("onsets")           // the reference's own onsets, so this checks steps 2-4 alone
        let fps = Double(f.int("sampleRate")) / Double(f.int("hop"))
        let s = env.withUnsafeBufferPointer { SongTempo.analyse(onsets: $0, fps: fps) }
        #expect(Swift.abs(s.tempo.bpm - f.double("songBpm")) < 1e-6)
        #expect(Swift.abs(s.tempo.other - f.double("songOther")) < 1e-6)
        #expect(Swift.abs(s.tempo.confidence - f.double("songConfidence")) < 1e-6)
        #expect(Swift.abs(s.tempo.activity - f.double("songActivity")) < 1e-5)
        #expect(mismatch(s.curveSeconds, f.f64("curveSeconds"), abs: 1e-9) == nil)
        #expect(mismatch(s.curveBpm, f.f64("curveBpm"), abs: 1e-6) == nil)
        #expect(mismatch(s.curveConfidence, f.f64("curveConfidence"), abs: 1e-6) == nil)
        #expect(mismatch(s.beatSeconds, f.f64("songBeats"), abs: 1e-9) == nil)
    }

    @Test func noBeatInAHeldChord() {
        let sr = 22050
        let x = (0..<(sr * 12)).map { i -> Float in
            let t = Double(i) / Double(sr)
            let chord = sin(2 * .pi * 220 * t) + sin(2 * .pi * 277.2 * t) + sin(2 * .pi * 329.6 * t)
            return Float(0.1 * chord * (0.6 + 0.4 * sin(2 * .pi * 0.07 * t)))
        }
        let s = x.withUnsafeBufferPointer { SongTempo.analyse($0, sampleRate: sr) }
        #expect(!s.tempo.steady)
    }

    @Test func clicksAreExact() {
        let sr = 44100
        for bpm in [90.0, 128.0, 174.0] {
            var x = [Float](repeating: 0, count: sr * 20)
            var t = 0.0
            while t < 20 { x[Int(t * Double(sr))] = 1; t += 60 / bpm }
            let s = x.withUnsafeBufferPointer { SongTempo.analyse($0, sampleRate: sr) }
            #expect(Swift.abs(s.tempo.bpm - bpm) < 0.05, "clicks at \(bpm) read \(s.tempo.bpm)")
            #expect(s.tempo.confident)
        }
    }

    /// Prints what live mode costs per pushed second (run with `swift test -c release`).
    @Test func liveCost() throws {
        let f = try Fixture.load("tempo")
        let x = input(f)
        let t = TempoTracker(sampleRate: f.int("sampleRate"))
        let start = Date()
        x.withUnsafeBufferPointer { all in
            var i = 0
            while i < all.count {
                let n = min(512, all.count - i)
                t.push(UnsafeBufferPointer(rebasing: all[i..<(i + n)]))
                i += n
            }
        }
        let secs = Date().timeIntervalSince(start)
        print(String(format: "tempo live: %.2f ms per second of audio", secs * 1000 / (Double(x.count) / Double(f.int("sampleRate")))))
    }
}
