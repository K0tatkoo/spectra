import SwiftUI
import SpectraCore

/// Everything the user can change, in two modes switched at the top. Advanced is
/// SettingsScreen.kt's sections with the same ranges, as an iOS form. Simple is a few
/// choices in everyday words for people who don't make music; each one sets the
/// numbers underneath it. Both edit the same settings.
struct SettingsView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @State private var confirmReset = false
    @State private var showTour = false

    var body: some View {
        @Bindable var model = model
        let s = model.settings
        NavigationStack {
            Form {
                if s.settingsMode == .simple {
                    simpleSections
                } else {
                    advancedSections
                }
                aboutSection
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .principal) {
                    Picker("Settings", selection: $model.settings.settingsMode) {
                        ForEach(SettingsMode.allCases, id: \.self) { Text($0.label).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .fixedSize()
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done", systemImage: "checkmark") { dismiss() }
                }
            }
            .fullScreenCover(isPresented: $showTour) {
                WelcomeView { showTour = false }
            }
            .confirmationDialog("Reset every setting to its default?", isPresented: $confirmReset, titleVisibility: .visible) {
                Button("Reset", role: .destructive) {
                    var fresh = Settings()
                    fresh.source = model.settings.source
                    fresh.page = model.settings.page
                    fresh.settingsMode = model.settings.settingsMode
                    model.settings = fresh
                }
            }
        }
    }

    // MARK: - Simple: a few choices in everyday words

    /// Each choice sets the numbers underneath it (SpectraCore's `SimpleDetail`, `SimpleMovement`,
    /// `SimpleSmoothness`, `LoudnessReference`). A number changed in Advanced still applies here, and the
    /// choice it belongs to reads "Custom" until one is picked again.
    @ViewBuilder private var simpleSections: some View {
        @Bindable var model = model
        let s = model.settings
        Section {
            Picker("Style", selection: $model.settings.spectrumStyle) {
                ForEach(SpectrumStyle.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            ChoicePicker("Detail", choices: SimpleDetail.allCases, current: SimpleDetail.matching(s), label: \.label) {
                $0.apply(to: &model.settings)
            }
            SegmentedChoice("Movement", choices: SimpleMovement.allCases, current: SimpleMovement.matching(s), label: \.label) {
                $0.apply(to: &model.settings)
            }
            Toggle("Show recent peaks", isOn: $model.settings.peakHold)
            Toggle("Grid and numbers", isOn: Binding(
                get: { s.showGrid && s.showLabels },
                set: {
                    model.settings.showGrid = $0
                    model.settings.showLabels = $0
                }
            ))
        } header: {
            Text("How it looks")
        } footer: {
            Text("More detail tells notes that are close together apart, but shows a change a moment later. "
                + "Movement is how quickly the picture follows the sound: Fast for drums, Smooth for an overall shape.")
        }

        Section("Colours") {
            Picker("Appearance", selection: $model.settings.theme) {
                ForEach(ThemeMode.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            Picker("Spectrogram", selection: $model.settings.colorMap) {
                ForEach(ColorMap.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            Picker("Stems", selection: $model.settings.stemColors) {
                ForEach(StemColors.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            Picker("Oscilloscope", selection: $model.settings.oscPhosphor) {
                ForEach(Phosphor.allCases, id: \.self) { Text($0.label).tag($0) }
            }
        }

        Section {
            Picker("What you listen to", selection: $model.settings.songStyle) {
                ForEach(SongStyle.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            Picker("Quiet parts", selection: $model.settings.laneHeights) {
                ForEach(LaneHeights.allCases, id: \.self) { Text($0.simpleLabel).tag($0) }
            }
        } header: {
            Text("Stems")
        } footer: {
            Text("Spectra can't tell what kind of music is playing, so telling it helps it put synths, guitars "
                + "and keys in the right lane. Easier to see draws a quiet part taller than it really is, so it "
                + "still shows next to a loud bass; True to life draws every part as loud as it is.")
        }

        Section {
            ChoicePicker("Compare with", choices: LoudnessReference.allCases, current: LoudnessReference.matching(s),
                         label: \.label) { model.settings.loudnessTargetLufs = $0.lufs }
        } header: {
            Text("Loudness")
        } footer: {
            Text("The Loudness page shows how far the sound is from the level where it will be played: "
                + "Spotify, YouTube and Tidal turn every song to \(lufs(.streaming)) LUFS, Apple Music \(lufs(.apple)).")
        }

        Section {
            SegmentedChoice("Animation", choices: SimpleSmoothness.allCases, current: SimpleSmoothness.matching(s),
                            label: \.label) { model.settings.uiFps = $0.fps }
        } header: {
            Text("Battery")
        } footer: {
            Text("Battery saver redraws half as often; what is measured stays the same. Every number Spectra "
                + "uses, from the transform to the meters, is under Advanced at the top, and what you change "
                + "there still applies here.")
        }
    }

    // MARK: - Advanced: every number

    @ViewBuilder private var advancedSections: some View {
        @Bindable var model = model
        let s = model.settings
        Section {
            Picker("Sample rate", selection: $model.settings.sampleRate) {
                ForEach(Settings.sampleRates, id: \.self) { Text("\(Double($0) / 1000, specifier: "%g") kHz").tag($0) }
            }
            LabeledSlider("Input trim", value: $model.settings.inputGainDb, in: -24...24, default: 0) {
                String(format: "%+.1f dB", $0)
            }
            Toggle("Show dB SPL", isOn: $model.settings.showSpl)
            if s.showSpl {
                LabeledSlider("dBFS → dB SPL offset", value: $model.settings.splOffsetDb, in: 0...140, default: 0) {
                    String(format: "%.1f dB", $0)
                }
            }
        } header: {
            Text("Input")
        } footer: {
            Text("Trim matches a known reference level. The microphone's mode and stereo are on the input sheet.")
        }

        Section {
            Picker("FFT size", selection: $model.settings.fftSize) {
                ForEach(Settings.fftSizes, id: \.self) { Text(verbatim: String($0)).tag($0) }
            }
            Picker("Window", selection: $model.settings.window) {
                ForEach(WindowFunction.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            Picker("Overlap", selection: $model.settings.overlap) {
                ForEach(Settings.overlaps, id: \.self) { Text(overlapLabel($0)).tag($0) }
            }
        } header: {
            Text("Transform")
        } footer: {
            Text(s.window.blurb + " Bin spacing \(fmt(Float(s.sampleRate) / Float(s.fftSize), 2)) Hz · window "
                + "\(fmt(Float(s.fftSize) * 1000 / Float(s.sampleRate), 1)) ms · refresh \(fmt(Float(s.sampleRate) / Float(s.hopSize), 0)) Hz")
        }

        Section("Spectrum") {
            Picker("View preset", selection: Binding(
                get: { SpectrumPreset.matching(s) },
                set: { $0?.apply(to: &model.settings) }
            )) {
                Text("Custom").tag(SpectrumPreset?.none)
                ForEach(SpectrumPreset.allCases, id: \.self) { Text($0.label).tag(Optional($0)) }
            }
            Picker("Frequency scale", selection: $model.settings.freqScale) {
                ForEach(FreqScale.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            FrequencySlider("Lowest frequency", hz: $model.settings.minHz, default: 20)
            FrequencySlider("Highest frequency", hz: $model.settings.maxHz, default: 20000)
            LabeledSlider("Display floor", value: $model.settings.floorDb, in: -140 ... -40, default: -100) { "\(Int($0)) dB" }
            LabeledSlider("Display ceiling", value: $model.settings.ceilingDb, in: -40...20, default: 0) { "\(Int($0)) dB" }
            LabeledSlider("Slope tilt", value: $model.settings.tiltDbPerOct, in: -6...9, default: 0) {
                String(format: "%+.1f dB/oct", $0)
            }
            Picker("Weighting", selection: $model.settings.weighting) {
                ForEach(Weighting.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            Picker("Style", selection: $model.settings.spectrumStyle) {
                ForEach(SpectrumStyle.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            LabeledSlider("Attack", value: $model.settings.attackMs, in: 0...200, default: 20) { "\(Int($0)) ms" }
            LabeledSlider("Release", value: $model.settings.releaseMs, in: 20...2000, default: 300) { "\(Int($0)) ms" }
            Toggle("Peak hold", isOn: $model.settings.peakHold)
            if s.peakHold {
                LabeledSlider("Hold time", value: $model.settings.peakHoldMs, in: 100...5000, default: 900) { "\(Int($0)) ms" }
                LabeledSlider("Fall rate", value: $model.settings.peakFallDbPerSec, in: 2...120, default: 24) { "\(Int($0)) dB/s" }
            }
            Toggle("Grid", isOn: $model.settings.showGrid)
            Toggle("Labels", isOn: $model.settings.showLabels)
        }

        Section {
            Picker("Slope", selection: $model.settings.bandSlope) {
                ForEach(BandSlope.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            LabeledSlider("Band attack", value: $model.settings.bandAttackMs, in: 0...100, default: 8) { "\(Int($0)) ms" }
            LabeledSlider("Band release", value: $model.settings.bandReleaseMs, in: 20...1500, default: 220) { "\(Int($0)) ms" }
            ForEach(s.bands.indices, id: \.self) { i in
                NavigationLink(s.bands[i].name) { BandEditor(index: i) }
            }
            Button("Restore default bands") { model.settings.bands = Settings.defaultBands }
        } header: {
            Text("Bands")
        } footer: {
            Text("Real Butterworth band-passes in time, not summed FFT bins, so an 808's attack is legible.")
        }

        Section {
            Picker("Colour map", selection: $model.settings.colorMap) {
                ForEach(ColorMap.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            LabeledSlider("Floor", value: $model.settings.spectrogramFloorDb, in: -140 ... -30, default: -90) { "\(Int($0)) dB" }
            LabeledSlider("Ceiling", value: $model.settings.spectrogramCeilingDb, in: -60...6, default: -6) { "\(Int($0)) dB" }
        } header: {
            Text("Spectrogram")
        } footer: {
            Text("Changing either clears the history — the columns are stored already mapped into this range.")
        }

        Section {
            Toggle("Loudness", isOn: $model.settings.loudnessEnabled)
            Toggle("True peak", isOn: $model.settings.truePeakEnabled)
            if s.truePeakEnabled {
                Picker("Oversampling", selection: $model.settings.truePeakOversample) {
                    ForEach([2, 4, 8], id: \.self) { Text("\($0)×").tag($0) }
                }
                .pickerStyle(.segmented)
            }
            LabeledSlider("Target", value: $model.settings.loudnessTargetLufs, in: -30 ... -5, default: -14) { "\(Int($0)) LUFS" }
        } header: {
            Text("Loudness (BS.1770-4)")
        } footer: {
            Text("K-weighted momentary, short-term, integrated and LRA. 4× is the BS.1770 minimum for true peak; 8× is closer above 10 kHz.")
        }

        Section("Stereo") {
            LabeledSlider("Goniometer persistence", value: $model.settings.goniometerPersistence, in: 0...0.95, default: 0.55) {
                String(format: "%.2f", $0)
            }
            LabeledSlider("Correlation window", value: $model.settings.correlationWindowMs, in: 20...2000, default: 300) { "\(Int($0)) ms" }
        }

        Section {
            LabeledSlider("Time window", value: $model.settings.scopeWindowMs, in: 10...100, default: 35) { "\(Int($0)) ms" }
            Picker("Clean-up", selection: Binding(
                get: { Settings.scopeCleans.min { abs($0 - s.scopeCleanMs) < abs($1 - s.scopeCleanMs) } ?? 60 },
                set: { model.settings.scopeCleanMs = $0 }
            )) {
                ForEach(Settings.scopeCleans, id: \.self) { Text(cleanLabel($0)).tag($0) }
            }
            .pickerStyle(.segmented)
            Picker("2A03 region", selection: $model.settings.nesRegion) {
                ForEach(Nes2A03.Region.allCases, id: \.self) { Text($0.label).tag($0) }
            }
        } header: {
            Text("Held-still scopes")
        } footer: {
            Text("The picture is a fixed stretch of time, so a higher note shows more, narrower cycles. Clean-up "
                + "stacks the last few cycles of a held note: what belongs to the note stays sharp, leftovers of "
                + "other instruments fade. PAL runs the 2A03 slower, so the same register plays about 7.6 % flat.")
        }

        Section {
            Picker("Model for files", selection: $model.settings.stemEngine) {
                ForEach(StemEngine.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            if StemModels.hasLiveGate {
                Picker("Model for mic and other apps", selection: $model.settings.liveStemEngine) {
                    ForEach(LiveStemEngine.allCases, id: \.self) { Text($0.label).tag($0) }
                }
            }
            Picker("Song style", selection: $model.settings.songStyle) {
                ForEach(SongStyle.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            Picker("Lane heights", selection: $model.settings.laneHeights) {
                ForEach(LaneHeights.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            Picker("Lane colours", selection: $model.settings.stemColors) {
                ForEach(StemColors.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            Toggle("Synth lane", isOn: $model.settings.stemSynth)
            Picker("Stem model threads", selection: $model.settings.stemThreads) {
                Text("1 core").tag(1)
                Text("2 cores").tag(2)
            }
            .pickerStyle(.segmented)
        } header: {
            Text("Stems")
        } footer: {
            Text("A file is separated by SpectraGateV11, Spectra's own model, into vocals, synth, instruments, "
                + "bass/808 and drums: it listens to seconds on both sides of every moment, so it works ahead of the "
                + "playhead, and a seek waits a moment for it. It starts the moment a song is picked, playing or "
                + "paused, on any page, and goes through the whole song once. The mic and other apps are separated "
                + "live, only while the Stems page is on screen, on this \(UIDevice.current.model) — nothing is "
                + "uploaded. SpectraGateLive2a is Spectra's own live model: the same five lanes, from the last three "
                + "seconds of music, 46 ms behind the sound. StemgenRT is 2.9 ms behind but splits only vocals, "
                + "instruments, bass/808 and drums; with it, the synth lane takes synth leads and pads out of the "
                + "vocals and instruments stems, tuned for electronic music, hardstyle above all. Song style tells "
                + "Spectra's own models what kind of music is playing, since they cannot tell: Electronic moves most "
                + "of Instruments into Synth, Band & acoustic most of Synth into Instruments, and with either model "
                + "the Bass/808 lane keeps only the bass itself, below about a kilohertz. Changing it separates a "
                + "file again. Lane heights: Gentle draws a lane 20 dB under the loudest a third as tall, so a "
                + "quieter part under a loud bass still shows; Real loudness a tenth; Full height draws every lane "
                + "as tall as it goes, faint leftovers included.")
        }

        Section {
            Picker("Phosphor", selection: $model.settings.oscPhosphor) {
                ForEach(Phosphor.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            LogSlider("Intensity", value: $model.settings.oscIntensity, exponent: -3...3, default: 1) {
                "×" + String(format: "%.2f", $0)
            }
            PersistenceSlider(ms: $model.settings.oscPersistenceMs)
            LabeledSlider("Glow", value: $model.settings.oscGlow, in: 0...1, default: 0.5) { String(format: "%.2f", $0) }
            LogSlider("Zoom", value: $model.settings.oscZoom, exponent: -1...2, default: 1) {
                "×" + String(format: "%.2f", $0)
            }
        } header: {
            Text("Oscilloscope")
        } footer: {
            Text("A simulated tube: brightness is where the beam lingers, so slow strokes are bright, fast jumps "
                + "are faint threads and a resting beam burns a dot in the middle. The audio is drawn at four times "
                + "its sample rate, band-limited — the smooth path a real beam takes behind a converter.")
        }

        Section {
            Picker("Appearance", selection: $model.settings.theme) {
                ForEach(ThemeMode.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            Picker("Frame rate", selection: $model.settings.uiFps) {
                ForEach([30, 60, 120], id: \.self) { Text("\($0) fps").tag($0) }
            }
        } header: {
            Text("Display")
        } footer: {
            Text("A redraw cap. The analysis itself always runs at the transform's own rate.")
        }
    }

    // MARK: - About, in both modes

    @ViewBuilder private var aboutSection: some View {
        Section {
            LabeledContent("Version") {
                let version = VersionLabel.current
                HStack(spacing: 6) {
                    Text(verbatim: version.number.isEmpty ? "—" : version.number)
                    // A pre-release says so: the flat violet badge the
                    // Android header and the Windows top bar carry too.
                    if let stage = version.stage {
                        Text(verbatim: stage)
                            .font(.caption2.weight(.bold))
                            .tracking(0.6)
                            .foregroundStyle(.white)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.accentColor, in: .rect(cornerRadius: 5))
                    }
                }
            }
            Button("Welcome tour") { showTour = true }
            NavigationLink("Credits and licences") { CreditsView() }
            // Apple asks for the privacy policy to be reachable inside the app.
            Link("Privacy policy", destination: Legal.privacyPolicy)
            Link("Support", destination: Legal.support)
            Button("Reset everything to defaults", role: .destructive) { confirmReset = true }
        } header: {
            Text("About")
        } footer: {
            Text("Spectra never sends audio or measurements anywhere. Everything is analysed on this \(UIDevice.current.model).")
        }
    }

    private func overlapLabel(_ n: Int) -> String {
        switch n {
        case 2: "50 %"
        case 4: "75 %"
        default: "87.5 %"
        }
    }

    private func cleanLabel(_ ms: Float) -> String {
        switch ms {
        case 0: "Off"
        case 30: "Light"
        case 60: "Medium"
        default: "Strong"
        }
    }

    private func fmt(_ v: Float, _ decimals: Int) -> String { String(format: "%.\(decimals)f", v) }

    /// A target written with a real minus sign: −14.
    private func lufs(_ r: LoudnessReference) -> String { "\u{2212}" + fmt(abs(r.lufs), 0) }
}

/// A picker over Simple's choices. It reads "Custom" when the numbers underneath match none of them, as
/// after a change in Advanced; picking a choice sets them again.
private struct ChoicePicker<Choice: Hashable>: View {
    let title: String
    let choices: [Choice]
    let current: Choice?
    let label: (Choice) -> String
    let pick: (Choice) -> Void

    init(_ title: String, choices: [Choice], current: Choice?, label: @escaping (Choice) -> String,
         pick: @escaping (Choice) -> Void) {
        self.title = title
        self.choices = choices
        self.current = current
        self.label = label
        self.pick = pick
    }

    var body: some View {
        Picker(title, selection: Binding(get: { current }, set: { if let c = $0 { pick(c) } })) {
            if current == nil { Text("Custom").tag(Choice?.none) }
            ForEach(choices, id: \.self) { Text(label($0)).tag(Optional($0)) }
        }
    }
}

/// The same, as a segmented control under its name, for three short choices. "Custom" sits beside the name,
/// with no segment lit.
private struct SegmentedChoice<Choice: Hashable>: View {
    let title: String
    let choices: [Choice]
    let current: Choice?
    let label: (Choice) -> String
    let pick: (Choice) -> Void

    init(_ title: String, choices: [Choice], current: Choice?, label: @escaping (Choice) -> String,
         pick: @escaping (Choice) -> Void) {
        self.title = title
        self.choices = choices
        self.current = current
        self.label = label
        self.pick = pick
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(title)
                Spacer()
                if current == nil { Text("Custom").foregroundStyle(.secondary) }
            }
            Picker(title, selection: Binding(get: { current }, set: { if let c = $0 { pick(c) } })) {
                ForEach(choices, id: \.self) { Text(label($0)).tag(Optional($0)) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
        }
        .accessibilityElement(children: .contain)
    }
}

/// One band's name, corners and whether it shows.
private struct BandEditor: View {
    let index: Int
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        let fallback = index < Settings.defaultBands.count ? Settings.defaultBands[index] : nil
        Form {
            Toggle("Show", isOn: $model.settings.bands[index].enabled)
            TextField("Name", text: $model.settings.bands[index].name)
            FrequencySlider("Low corner", hz: $model.settings.bands[index].lowHz, default: fallback?.lowHz ?? 20)
            FrequencySlider("High corner", hz: $model.settings.bands[index].highHz, default: fallback?.highHz ?? 20000)
        }
        .navigationTitle(model.settings.bands[index].name)
    }
}

/// A slider with its label and value above it. A double tap on the label puts
/// it back to its default — the same reset the Android slider has.
struct LabeledSlider: View {
    let title: String
    @Binding var value: Float
    let range: ClosedRange<Float>
    let defaultValue: Float
    let text: (Float) -> String

    init(_ title: String, value: Binding<Float>, in range: ClosedRange<Float>, default defaultValue: Float, text: @escaping (Float) -> String) {
        self.title = title
        _value = value
        self.range = range
        self.defaultValue = defaultValue
        self.text = text
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title)
                Spacer()
                Text(text(value)).foregroundStyle(.secondary).monospacedDigit()
            }
            .contentShape(.rect)
            .onTapGesture(count: 2) { value = defaultValue }
            Slider(value: $value, in: range)
        }
        .accessibilityElement(children: .combine)
        .accessibilityValue(text(value))
    }
}

/// Frequency sliders are logarithmic: a linear 20 Hz–20 kHz slider spends 95 %
/// of its travel above 1 kHz, which makes the two decades that matter for a
/// bass crossover unusable.
private struct FrequencySlider: View {
    let title: String
    @Binding var hz: Float
    let defaultHz: Float

    init(_ title: String, hz: Binding<Float>, default defaultHz: Float) {
        self.title = title
        _hz = hz
        self.defaultHz = defaultHz
    }

    var body: some View {
        LabeledSlider(title, value: Binding(
            get: { coerceIn(log(max(hz / 20, 1e-3)) / log(1000), 0, 1) },
            set: { hz = Float(ktRoundToInt(20 * pow(1000, coerceIn($0, 0, 1)))) }
        ), in: 0...1, default: coerceIn(log(max(defaultHz / 20, 1e-3)) / log(1000), 0, 1)) { _ in
            hz >= 1000 ? String(format: "%.1f kHz", hz / 1000) : "\(Int(hz)) Hz"
        }
    }
}

/// A slider over a power of two: intensity and zoom double and halve.
private struct LogSlider: View {
    let title: String
    @Binding var value: Float
    let exponent: ClosedRange<Float>
    let defaultValue: Float
    let text: (Float) -> String

    init(_ title: String, value: Binding<Float>, exponent: ClosedRange<Float>, default defaultValue: Float, text: @escaping (Float) -> String) {
        self.title = title
        _value = value
        self.exponent = exponent
        self.defaultValue = defaultValue
        self.text = text
    }

    var body: some View {
        LabeledSlider(title, value: Binding(
            get: { log2(max(value, 1e-3)) },
            set: { value = pow(2, (($0 * 100).rounded()) / 100) }
        ), in: exponent, default: log2(defaultValue)) { _ in text(value) }
    }
}

/// Persistence is logarithmic too: 5 ms to half a second, with room at the
/// short end where the choices differ.
private struct PersistenceSlider: View {
    @Binding var ms: Float

    var body: some View {
        LabeledSlider("Persistence", value: Binding(
            get: { coerceIn(log(max(ms / 5, 1)) / log(100), 0, 1) },
            set: { ms = Float(ktRoundToInt(5 * pow(100, coerceIn($0, 0, 1)))) }
        ), in: 0...1, default: log(25 / 5) / log(100)) { _ in "\(Int(ms)) ms" }
    }
}

/// What Spectra is built on, and the terms it ships them under.
private struct CreditsView: View {
    var body: some View {
        List {
            Section("Stem separation") {
                Text("StemgenRT v0.6.1 (HS-TasNet streaming model). Its publisher withdrew it on 27 October 2026 pending a rights review, so Spectra uses it only in free builds and is replacing it with its own.")
                Text("ONNX Runtime — MIT licence, © Microsoft Corporation.")
            }
            Section("Synth lane") {
                Text("Spectra's own synth splitter, trained on MoisesDB, Slakh2100 and MUSDB18-HQ vocals. Its weights are CC BY-NC-SA 4.0.")
            }
            Section("Spectra") {
                Text("Spectra is open source (MIT), by Danny. Source: github.com/K0tatkoo/spectra")
            }
        }
        .navigationTitle("Credits")
    }
}
