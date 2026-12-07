import Foundation
import Testing
@testable import SpectraStems

extension StemsTests {
    /// The player that swaps a song for its stems inside the render callback, on made-up stems: each stem's
    /// channels are sines of their own, so what comes out says which stem it is and from where.
    struct StemPlayerTests {
        static let rate = Double(Gate.sampleRate)

        static func value(_ s: Int, _ c: Int, _ frame: Double) -> Float {
            Float(0.1 * sin(2 * .pi * (200 + 100 * Double(s) + 7 * Double(c)) * frame / rate))
        }

        /// Five stems of `length` frames, every span final unless `done` is false.
        static func tracks(_ length: Int = 10 * Gate.sampleRate, done: Bool = true) -> StemTracks {
            let t = StemTracks(stems: Gate.stems, length: length, span: Gate.step)
            for s in 0..<Gate.stems.count {
                for c in 0..<2 {
                    let ch = t.channel(s, c)
                    for i in 0..<length { ch[i] = Float16(value(s, c, Double(i))) }
                }
            }
            if done { for k in 0..<t.spans { t.markDone(k) } }
            return t
        }

        /// Stem `s`, channel `c`, as stored (Float16).
        static func stored(_ t: StemTracks, _ s: Int, _ c: Int, _ i: Int) -> Float {
            i >= 0 && i < t.length ? Float(t.channel(s, c)[i]) : 0
        }

        /// The song: all five stems added up.
        static func song(_ t: StemTracks, from: Int, count: Int) -> ([Float], [Float]) {
            var l = [Float](repeating: 0, count: count), r = l
            for i in 0..<count {
                for s in 0..<Gate.stems.count {
                    l[i] += stored(t, s, 0, from + i)
                    r[i] += stored(t, s, 1, from + i)
                }
            }
            return (l, r)
        }

        /// Plays `blocks` callbacks of `frames` from file frame `from` and returns what came out.
        static func play(_ player: StemPlayer, _ t: StemTracks, from: Int, blocks: Int, frames: Int = 256,
                         fileFrame: ((Int) -> Double?)? = nil, loops: Bool = false) -> ([Float], [Float]) {
            var outL: [Float] = [], outR: [Float] = []
            for b in 0..<blocks {
                let at = from + b * frames
                var (l, r) = song(t, from: at, count: frames)
                l.withUnsafeMutableBufferPointer { lp in
                    r.withUnsafeMutableBufferPointer { rp in
                        player.render(left: lp.baseAddress!, right: rp.baseAddress!, frames: frames,
                                      fileFrame: fileFrame.map { $0(at) } ?? Double(at), fileRate: rate,
                                      fileLength: Int64(t.length), loops: loops)
                    }
                }
                outL += l
                outR += r
            }
            return (outL, outR)
        }

        static func player(_ t: StemTracks?) -> StemPlayer {
            let p = StemPlayer()
            p.setSource(t.map { StemFeed($0) })
            return p
        }

        /// Ten milliseconds of glide at 44.1 kHz, and a little more.
        static let settled = 512

        @Test func theSongPlaysUntouchedUntilAStemIsPicked() {
            let t = Self.tracks()
            let (l, r) = Self.play(Self.player(t), t, from: 1000, blocks: 4)
            let (wl, wr) = Self.song(t, from: 1000, count: 1024)
            #expect(l == wl && r == wr)
        }

        @Test func aPickedStemReplacesTheSongExactly() {
            let t = Self.tracks()
            let p = Self.player(t)
            p.solo = [.vocals]
            let v = Gate.stems.firstIndex(of: .vocals)!
            let from = 1000
            let (l, r) = Self.play(p, t, from: from, blocks: 8)
            var worst: Float = 0, jump: Float = 0
            for i in Self.settled..<l.count {
                worst = max(worst, abs(l[i] - Self.stored(t, v, 0, from + i)), abs(r[i] - Self.stored(t, v, 1, from + i)))
            }
            // The glide from the song to the stem: no step bigger than the signals' own.
            for i in 1..<l.count { jump = max(jump, abs(l[i] - l[i - 1])) }
            #expect(worst < 1e-6, "the vocals are not what plays (\(worst))")
            #expect(jump < 0.06, "switching clicks (\(jump))")
        }

        @Test func twoPickedStemsAreHeardTogether() {
            let t = Self.tracks()
            let p = Self.player(t)
            p.solo = [.vocals, .drums]
            let v = Gate.stems.firstIndex(of: .vocals)!, d = Gate.stems.firstIndex(of: .drums)!
            let (l, _) = Self.play(p, t, from: 0, blocks: 6)
            var worst: Float = 0
            for i in Self.settled..<l.count {
                worst = max(worst, abs(l[i] - Self.stored(t, v, 0, i) - Self.stored(t, d, 0, i)))
            }
            #expect(worst < 1e-6)
        }

        @Test func everyStemPickedIsTheSongItself() {
            let p = StemPlayer()
            p.solo = Set(Gate.stems)
            #expect(p.solo.isEmpty)
            let t = Self.tracks()
            p.setSource(StemFeed(t))
            let (l, _) = Self.play(p, t, from: 0, blocks: 2)
            #expect(l == Self.song(t, from: 0, count: 512).0)
        }

        /// A 48 kHz file: the stems (44.1 kHz) are read between their samples, as the sines they are — through
        /// the windowed sinc once prepared, and still close without it (Catmull-Rom).
        @Test(arguments: [true, false]) func anotherRateIsReadBetweenTheSamples(prepared: Bool) {
            let t = Self.tracks()
            let p = Self.player(t)
            let fileRate = 48_000.0
            if prepared { p.prepare(fileRate: fileRate) }
            p.solo = [.bass]
            let b = Gate.stems.firstIndex(of: .bass)!
            let frames = 256, from = 4800
            var worst = 0.0, ref = 0.0
            for block in 0..<12 {
                var l = [Float](repeating: 0, count: frames), r = l
                let at = from + block * frames
                l.withUnsafeMutableBufferPointer { lp in
                    r.withUnsafeMutableBufferPointer { rp in
                        p.render(left: lp.baseAddress!, right: rp.baseAddress!, frames: frames, fileFrame: Double(at),
                                 fileRate: fileRate, fileLength: Int64(Double(t.length) * fileRate / Self.rate), loops: false)
                    }
                }
                if block < 3 { continue }
                for i in 0..<frames {
                    let want = Double(Self.value(b, 0, Double(at + i) * Self.rate / fileRate))
                    worst += (Double(l[i]) - want) * (Double(l[i]) - want)
                    ref += want * want
                }
            }
            let db = 10 * log10(ref / max(worst, 1e-30))
            print("bass at 48 kHz from 44.1 kHz stems, \(prepared ? "sinc" : "Catmull-Rom"): \(String(format: "%.1f", db)) dB")
            #expect(db > (prepared ? 65 : 50), "reading between the samples is off (\(db) dB)")
        }

        /// Through the sinc, a sine near the top of the band (15 kHz) is still read as itself, at 48 kHz and
        /// at 32 kHz (a lower rate: cut at its own Nyquist, so nothing folds down).
        @Test(arguments: [48_000.0, 32_000.0]) func theTopOfTheBandSurvivesTheSinc(fileRate: Double) {
            let length = 2 * Gate.sampleRate
            let t = StemTracks(stems: Gate.stems, length: length, span: Gate.step)
            let freq = fileRate > Self.rate ? 15_000.0 : 9_000.0
            for c in 0..<2 {
                let ch = t.channel(0, c)
                for i in 0..<length { ch[i] = Float16(0.25 * sin(2 * .pi * freq * Double(i) / Self.rate)) }
            }
            for k in 0..<t.spans { t.markDone(k) }
            let p = Self.player(t)
            p.prepare(fileRate: fileRate)
            p.solo = [Gate.stems[0]]
            let frames = 256
            var err = 0.0, ref = 0.0
            for block in 0..<40 {
                let at = 1000 + block * frames
                var l = [Float](repeating: 0, count: frames), r = l
                l.withUnsafeMutableBufferPointer { lp in
                    r.withUnsafeMutableBufferPointer { rp in
                        p.render(left: lp.baseAddress!, right: rp.baseAddress!, frames: frames, fileFrame: Double(at),
                                 fileRate: fileRate, fileLength: Int64(Double(length) * fileRate / Self.rate), loops: false)
                    }
                }
                if block < 4 { continue }
                for i in 0..<frames {
                    let want = 0.25 * sin(2 * .pi * freq * Double(at + i) / fileRate)
                    err += (Double(l[i]) - want) * (Double(l[i]) - want)
                    ref += want * want
                }
            }
            let db = 10 * log10(ref / max(err, 1e-30))
            print("\(Int(freq)) Hz at \(Int(fileRate)) Hz through the sinc: \(String(format: "%.1f", db)) dB")
            #expect(db > 30, "the top of the band is lost (\(db) dB)")
        }

        @Test func notSeparatedYetIsSilenceNotTheSong() {
            let t = Self.tracks(done: false)
            let p = Self.player(t)
            p.solo = [.vocals]
            let (l, r) = Self.play(p, t, from: 0, blocks: 4)
            #expect(l[Self.settled...].allSatisfy { $0 == 0 } && r[Self.settled...].allSatisfy { $0 == 0 })
            // Separated now: the stem fades in.
            t.markDone(0)
            let (later, _) = Self.play(p, t, from: 1024, blocks: 4)
            let v = Gate.stems.firstIndex(of: .vocals)!
            #expect(abs(later[1023] - Self.stored(t, v, 0, 2047)) < 1e-6)
        }

        @Test func anUnknownPlaceIsSilent() {
            let t = Self.tracks()
            let p = Self.player(t)
            p.solo = [.vocals]
            let (l, _) = Self.play(p, t, from: 0, blocks: 4, fileFrame: { _ in nil })
            #expect(l[Self.settled...].allSatisfy { $0 == 0 })
        }

        @Test func aLoopCarriesOnFromTheStart() {
            let t = Self.tracks(4 * Gate.sampleRate)
            let p = Self.player(t)
            p.solo = [.drums]
            let d = Gate.stems.firstIndex(of: .drums)!
            let end = t.length
            // Settled, then one callback across the seam: 100 frames before the end, the rest from the top.
            _ = Self.play(p, t, from: end - 100 - 1024, blocks: 4, loops: true)
            var l = [Float](repeating: 0, count: 512), r = l
            l.withUnsafeMutableBufferPointer { lp in
                r.withUnsafeMutableBufferPointer { rp in
                    p.render(left: lp.baseAddress!, right: rp.baseAddress!, frames: 512, fileFrame: Double(end - 100),
                             fileRate: Self.rate, fileLength: Int64(end), loops: true)
                }
            }
            var worst: Float = 0
            for i in 0..<512 {
                let want = i < 100 ? Self.stored(t, d, 0, end - 100 + i) : Self.stored(t, d, 0, i - 100)
                worst = max(worst, abs(l[i] - want))
            }
            #expect(worst < 1e-6, "the loop's seam is off (\(worst))")
        }

        @Test func aMonoFileHearsBothChannels() {
            let t = Self.tracks()
            let p = Self.player(t)
            p.solo = [.synth]
            let s = Gate.stems.firstIndex(of: .synth)!
            var out = [Float](repeating: 0, count: 0)
            for b in 0..<4 {
                var l = [Float](repeating: 0.3, count: 256)
                l.withUnsafeMutableBufferPointer { lp in
                    p.render(left: lp.baseAddress!, right: nil, frames: 256, fileFrame: Double(b * 256),
                             fileRate: Self.rate, fileLength: Int64(t.length), loops: false)
                }
                out += l
            }
            var worst: Float = 0
            for i in Self.settled..<out.count {
                worst = max(worst, abs(out[i] - 0.5 * (Self.stored(t, s, 0, i) + Self.stored(t, s, 1, i))))
            }
            #expect(worst < 1e-6)
        }

        @Test func withNoStemsAPickIsSilent() {
            let t = Self.tracks()
            let p = Self.player(nil)
            p.solo = [.vocals]
            let (l, _) = Self.play(p, t, from: 0, blocks: 4)
            #expect(l[Self.settled...].allSatisfy { $0 == 0 })
            // Back to the song: it glides back in, then plays untouched.
            p.solo = []
            let (back, _) = Self.play(p, t, from: 1024, blocks: 4)
            #expect(back[Self.settled...] == Self.song(t, from: 1024, count: 1024).0[Self.settled...])
        }
    }
}
