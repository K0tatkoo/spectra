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

/// Beats per bar and beat 1 (Bars.swift) against tools/tempo/bars.py, on the same fixture.
@Suite struct BarsTests {

    @Test func songBarsMatchReference() throws {
        let f = try Fixture.load("tempo")
        let x = f.f32("input")
        let sr = f.int("sampleRate")
        let beats = f.f64("songBeats")
        let env = f.f32("onsets")
        let spectra = BeatSpectra(sampleRate: sr)
        let diffs = zip(beats.dropFirst(), beats).map { $0 - $1 }.sorted()
        let period = diffs.count % 2 == 1 ? diffs[diffs.count / 2] : 0.5 * (diffs[diffs.count / 2 - 1] + diffs[diffs.count / 2])
        var got: [BeatSpectrum] = []
        x.withUnsafeBufferPointer { all in
            for i in beats.indices {
                let a = beats[i], b = i + 1 < beats.count ? beats[i + 1] : a + period
                let i0 = Int(a * Double(sr)), i1 = min(all.count, Int(b * Double(sr)))
                got.append(spectra.analyse(UnsafeBufferPointer(rebasing: all[i0..<max(i0, i1)])))
            }
        }
        #expect(f.int("specBands") == Bars.specBands)
        // both in double precision, both through an FFT of the same size
        #expect(mismatch(got.flatMap(\.spec), f.f64("beatSpec"), abs: 1e-9, rel: 1e-9) == nil)
        #expect(mismatch(got.flatMap(\.chroma), f.f64("beatChroma"), abs: 1e-9, rel: 1e-9) == nil)
        #expect(mismatch(got.flatMap(\.bass), f.f64("beatBass"), abs: 1e-9, rel: 1e-9) == nil)
        let frames = f.i32("songBeatFrames").map(Int.init)
        let ks = env.withUnsafeBufferPointer { e in frames.map { Bars.onsetAt(e, frame: $0) } }
        #expect(ks.map(\.kick) == f.f64("beatKick"))
        #expect(ks.map(\.snare) == f.f64("beatSnare"))
        let r = BarFinder.find(got, kick: ks.map(\.kick), snare: ks.map(\.snare))
        #expect(r.perBar == f.int("barsPerBar"))
        #expect(r.first == f.int("barsFirst"))
        #expect(Swift.abs(r.sim3 - f.double("barsSim3")) < 1e-9)
        #expect(Swift.abs(r.sim4 - f.double("barsSim4")) < 1e-9)
        #expect(Swift.abs(r.strength - f.double("barsStrength")) < 1e-9)
    }

    @Test func liveBarsMatchReference() throws {
        let f = try Fixture.load("tempo")
        let x = f.f32("input")
        let sr = f.int("sampleRate")
        let block = f.int("block")
        let t = TempoTracker(sampleRate: sr)
        t.recordBeats = true
        let bars = LiveBars(sampleRate: sr)
        let hop = Double(t.onsets.hop)
        var counts: [Int32] = [], perBar: [Int32] = [], phase: [Int32] = []
        x.withUnsafeBufferPointer { all in
            var i = 0
            while i < all.count {
                let n = min(block, all.count - i)
                t.push(UnsafeBufferPointer(rebasing: all[i..<(i + n)]))
                i += n
                for b in t.drainBeats() {
                    bars.tick(frame: b, period: t.clock.period!, audio: { a, c in
                        let lo = min(all.count, Int(a * hop)), hi = min(all.count, Int(c * hop))
                        return Array(all[lo..<max(lo, hi)])
                    }, onsetAt: { t.onsetAt($0) })
                    counts.append(Int32(bars.count))
                    perBar.append(Int32(bars.shown?.perBar ?? 0))
                    phase.append(Int32(bars.shown?.phase ?? -1))
                }
            }
        }
        #expect(counts == f.i32("liveBarCount"))
        #expect(perBar == f.i32("liveBarPerBar"))
        #expect(phase == f.i32("liveBarPhase"))
    }
}
