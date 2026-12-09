import Testing
import Foundation
@testable import SpectraCore

/// Simple settings' choices: each sets the numbers it stands for and is found again from them, the defaults
/// read as the middle choice, and a number Simple doesn't offer reads as Custom (nil).
@Suite struct SettingsModeTests {
    @Test func defaultsAreTheNormalChoices() {
        let s = Settings()
        #expect(s.settingsMode == .advanced)
        #expect(SimpleDetail.matching(s) == .normal)
        #expect(SimpleMovement.matching(s) == .normal)
        #expect(SimpleSmoothness.matching(s) == .normal)
        #expect(LoudnessReference.matching(s) == .streaming)
    }

    @Test func everyChoiceIsFoundAgain() {
        for choice in SimpleDetail.allCases {
            var s = Settings()
            choice.apply(to: &s)
            #expect(SimpleDetail.matching(s) == choice)
        }
        for choice in SimpleMovement.allCases {
            var s = Settings()
            choice.apply(to: &s)
            #expect(SimpleMovement.matching(s) == choice)
        }
        for choice in SimpleSmoothness.allCases {
            var s = Settings()
            s.uiFps = choice.fps
            #expect(SimpleSmoothness.matching(s) == choice)
        }
        for choice in LoudnessReference.allCases {
            var s = Settings()
            s.loudnessTargetLufs = choice.lufs
            #expect(LoudnessReference.matching(s) == choice)
        }
    }

    @Test func handTunedNumbersReadAsCustom() {
        var s = Settings()
        s.fftSize = 1024
        s.releaseMs = 450
        s.uiFps = 45
        s.loudnessTargetLufs = -9
        #expect(SimpleDetail.matching(s) == nil)
        #expect(SimpleMovement.matching(s) == nil)
        #expect(SimpleSmoothness.matching(s) == nil)
        #expect(LoudnessReference.matching(s) == nil)
    }

    /// Movement sets the spectrum's and the band meters' speeds and nothing else, and stays inside the
    /// ranges Advanced's sliders allow.
    @Test func movementStaysInAdvancedRanges() {
        for choice in SimpleMovement.allCases {
            var s = Settings()
            choice.apply(to: &s)
            #expect((0...200).contains(s.attackMs) && (20...2000).contains(s.releaseMs))
            #expect((0...100).contains(s.bandAttackMs) && (20...1500).contains(s.bandReleaseMs))
            var expected = Settings()
            expected.attackMs = s.attackMs
            expected.releaseMs = s.releaseMs
            expected.bandAttackMs = s.bandAttackMs
            expected.bandReleaseMs = s.bandReleaseMs
            #expect(s == expected)
        }
    }

    @Test func modeSurvivesEncoding() throws {
        var s = Settings()
        s.settingsMode = .simple
        let back = try JSONDecoder().decode(Settings.self, from: JSONEncoder().encode(s))
        #expect(back.settingsMode == .simple)
    }
}
