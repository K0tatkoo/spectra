import SwiftUI
import SpectraCore
import SpectraStems
import UniformTypeIdentifiers

/// Four tabs in Liquid Glass, with the input as a Music-app-style player bar
/// above them. Each tab switches its own pages from the navigation bar; the
/// graph runs edge to edge underneath the glass.
struct RootView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.scenePhase) private var phase

    var body: some View {
        @Bindable var model = model
        TabView(selection: Binding(get: { model.tab }, set: { model.select(tab: $0) })) {
            ForEach(AppTab.allCases) { tab in
                Tab(tab.title, systemImage: tab.symbol, value: tab) {
                    PageStack(tab: tab)
                }
            }
        }
        .tabViewBottomAccessory { PlayerBar() }
        .preferredColorScheme(model.colorScheme)
        .sheet(isPresented: $model.showSettings) { SettingsView() }
        .sheet(isPresented: $model.showSource) { SourceSheet() }
        .sheet(isPresented: $model.showTempo) { TempoSheet() }
        .fileImporter(isPresented: $model.showFileImporter, allowedContentTypes: [.audio]) { result in
            if case .success(let url) = result { model.importFile(url) }
        }
        .onChange(of: phase, initial: true) { _, now in model.setActive(now == .active) }
        #if DEBUG || targetEnvironment(simulator)
        // SIMCTL_CHILD_SPECTRA_PLAY=1: press play by itself, for screenshots.
        .task {
            guard ProcessInfo.processInfo.environment["SPECTRA_PLAY"] != nil else { return }
            try? await Task.sleep(for: .seconds(1))
            model.primaryAction()
        }
        #endif
        // "Open in Spectra" from Files or a share sheet.
        .onOpenURL { url in if url.isFileURL { model.importFile(url) } }
        // The first-launch tour sits over everything from the very first frame
        // (a cover would let the tabs show first and then slide it up).
        .accessibilityHidden(model.showWelcome)
        .overlay {
            if model.showWelcome {
                WelcomeView { withAnimation(.smooth) { model.finishWelcome() } }
                    .transition(.move(edge: .bottom))
            }
        }
        // Outermost, so the sheets inherit it too: every "on" switch and filled
        // control is the one flat violet, as on the sites and the Android apps.
        .tint(Color.accentColor)
    }
}

/// One tab: its navigation bar (settings, the page switcher, freeze and reset)
/// over the page itself.
private struct PageStack: View {
    let tab: AppTab
    @Environment(AppModel.self) private var model

    var body: some View {
        NavigationStack {
            PageView(page: model.page(for: tab))
                // The Stems tab writes its own title, on the left, with the model that separates behind it.
                .navigationTitle(tab == .stems ? "" : tab.title)
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .topBarLeading) {
                        Button("Settings", systemImage: "gearshape") { model.showSettings = true }
                            .keyboardShortcut(",")
                    }
                    if tab == .stems {
                        ToolbarItem(placement: .topBarLeading) { StemsTitle() }
                            .sharedBackgroundVisibility(.hidden)
                    }
                    if tab.pages.count > 1 {
                        ToolbarItem(placement: .principal) {
                            Picker("Page", selection: Binding(get: { model.page(for: tab) }, set: { model.show($0) })) {
                                ForEach(tab.pages, id: \.self) { Text($0.label).tag($0) }
                            }
                            .pickerStyle(.segmented)
                            .fixedSize()
                        }
                    }
                    ToolbarItem(placement: .topBarTrailing) {
                        Button("Reset meters", systemImage: "arrow.counterclockwise") { model.resetMeters() }
                            .keyboardShortcut("r")
                    }
                }
        }
    }
}

/// "Stems SpectraGateV11": the page's name and, behind it, the model separating what is heard — SpectraGate
/// for a file (when chosen in Settings and in this build); live, SpectraGate live or StemgenRT, as Settings choose.
private struct StemsTitle: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let gate = model.settings.source == .file && model.settings.stemEngine == .gate && StemModels.hasGate
        let live = StemModels.liveGate(model.settings) ? LiveStemEngine.gate.label : LiveStemEngine.stemgen.label
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            Text("Stems").font(.headline)
            Text(gate ? StemEngine.gate.label : "\(live) · live")
                .font(.footnote.weight(.semibold))
                .foregroundStyle(.tint)
        }
        .lineLimit(1)
        .fixedSize()
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(.isHeader)
    }
}

/// A page: the graph, drawn every display frame from the engine's newest
/// analysis, plus the page's own controls floating over it in glass.
struct PageView: View {
    let page: VizPage
    @Environment(AppModel.self) private var model
    @Environment(\.colorScheme) private var scheme
    @State private var painter = VizPainter()

    var body: some View {
        let palette = Palette.of(dark: scheme == .dark)
        // The reader keeps to the safe area, so its insets are the bars' — the
        // navigation bar, the player bar and the tab bar. Only the canvas runs
        // under the glass; the graph's own plot stays inside the insets.
        GeometryReader { geo in
            let insets = geo.safeAreaInsets
            TimelineView(.animation(minimumInterval: 1.0 / Double(max(model.settings.uiFps, 1)))) { timeline in
                Canvas { ctx, size in
                    // Reading the timeline's date is what makes SwiftUI redraw the
                    // canvas on every tick; without it the first picture stays.
                    _ = timeline.date
                    painter.palette = palette
                    painter.fileStems = page == .stems ? model.engine.fileStemsInfo : nil
                    let reserved = PageControls.height(for: page, settings: model.settings) + 36
                    let area = CGRect(
                        x: insets.leading + 16, y: insets.top + 10,
                        width: size.width - insets.leading - insets.trailing - 32,
                        height: size.height - insets.top - insets.bottom - 20 - reserved
                    )
                    let frame = model.engine.frame
                    painter.draw(ctx, area: area, page: page, frame: frame, settings: model.settings)
                    painter.drawReadouts(ctx, CGRect(x: area.minX, y: area.maxY + reserved - 30, width: area.width, height: 28), frame)
                }
            }
            .ignoresSafeArea()
        }
        .overlay(alignment: .bottom) {
            PageControls(page: page)
                .padding(.bottom, 44)
                .padding(.horizontal, 16)
        }
        .overlay(alignment: .top) {
            Banner()
                .padding(.top, 8)
                .padding(.horizontal, 16)
        }
        .background(Color(argb: palette.bg).ignoresSafeArea())
    }
}

/// The page's own front panel, floating in glass at the foot of the graph:
/// the Waveform page's mode, the tube's X-Y/Y-T and time base, and which
/// stems stand still. Everything else is in Settings.
private struct PageControls: View {
    let page: VizPage
    @Environment(AppModel.self) private var model

    static func height(for page: VizPage, settings: Settings) -> CGFloat {
        switch page {
        case .waveform: 108
        // A second row when the song's stems can be played.
        case .stems: settings.source == .file && settings.stemEngine == .gate && StemModels.hasGate ? 100 : 56
        case .oscilloscope, .spectrum, .spectrogram: 56
        default: 0
        }
    }

    var body: some View {
        @Bindable var model = model
        switch page {
        case .spectrum:
            SpectrumPresetMenu()
        case .spectrogram:
            ColorMapMenu()
        case .waveform:
            VStack(spacing: 8) {
                WaveHeightStepper()
                Picker("Mode", selection: $model.settings.waveformMode) {
                    ForEach(WaveformMode.allCases, id: \.self) { Text($0.label).tag($0) }
                }
                .pickerStyle(.segmented)
                .padding(6)
                .glassEffect(.regular, in: .capsule)
            }
        case .oscilloscope:
            GlassEffectContainer(spacing: 10) {
                HStack(spacing: 10) {
                    Picker("Beam", selection: $model.settings.oscMode) {
                        ForEach(OscMode.allCases, id: \.self) { Text($0.label).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .frame(maxWidth: 160)
                    .padding(6)
                    .glassEffect(.regular, in: .capsule)
                    if model.settings.oscMode == .yt { TimeBaseStepper() }
                }
            }
        case .stems:
            StemHoldToggles()
        default:
            EmptyView()
        }
    }
}

/// The Spectrum page's view presets, the way an analyser plug-in has them: each sets the transform size,
/// range, slope, speed and style together. "Custom" once any of those is changed in Settings.
private struct SpectrumPresetMenu: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let current = SpectrumPreset.matching(model.settings)
        Menu {
            Section("View preset") {
                ForEach(SpectrumPreset.allCases, id: \.self) { preset in
                    Toggle(isOn: Binding(get: { current == preset }, set: { if $0 { preset.apply(to: &model.settings) } })) {
                        Text(preset.label)
                        Text(preset.blurb)
                    }
                }
            }
        } label: {
            Label {
                Text("View: ").foregroundStyle(.secondary) + Text(current?.short ?? "Custom")
            } icon: {
                Image(systemName: "slider.horizontal.3")
            }
            .font(.subheadline.weight(.semibold))
        }
        .menuOrder(.fixed)
        .buttonStyle(.glass)
        .controlSize(.large)
    }
}

/// The Spectrogram page's colour presets, each shown as its own ramp.
private struct ColorMapMenu: View {
    @Environment(AppModel.self) private var model
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let palette = Palette.of(dark: scheme == .dark)
        Menu {
            Section("Spectrogram colours") {
                ForEach(ColorMap.allCases, id: \.self) { map in
                    Toggle(isOn: Binding(get: { model.settings.colorMap == map }, set: { if $0 { model.settings.colorMap = map } })) {
                        Label {
                            Text(map.label)
                            Text(map.blurb)
                        } icon: {
                            Image(uiImage: Swatch.ramp(palette.colorMap(map)))
                        }
                    }
                }
            }
        } label: {
            HStack(spacing: 8) {
                Image(uiImage: Swatch.ramp(palette.colorMap(model.settings.colorMap)))
                Text("Colours: ").foregroundStyle(.secondary) + Text(model.settings.colorMap.label)
            }
            .font(.subheadline.weight(.semibold))
        }
        .menuOrder(.fixed)
        .buttonStyle(.glass)
        .controlSize(.large)
    }
}

/// The free-running Waveform's height: where full scale sits in each lane, 25 % to 400 %.
private struct WaveHeightStepper: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let steps = Settings.waveformHeights
        let at = steps.indices.min { abs(steps[$0] - model.settings.waveformModeHeight) < abs(steps[$1] - model.settings.waveformModeHeight) } ?? 1
        HStack(spacing: 4) {
            Button("Smaller", systemImage: "minus") {
                model.settings.waveformModeHeight = steps[max(at - 1, 0)]
            }
            .labelStyle(.iconOnly)
            .disabled(at == 0)
            Label("Height \(ktRoundToInt(steps[at] * 100)) %", systemImage: "arrow.up.and.down")
                .font(.system(.footnote, design: .monospaced).bold())
                .frame(minWidth: 120)
                .accessibilityLabel("\(model.settings.waveformMode.label) height \(ktRoundToInt(steps[at] * 100)) percent")
            Button("Larger", systemImage: "plus") {
                model.settings.waveformModeHeight = steps[min(at + 1, steps.count - 1)]
            }
            .labelStyle(.iconOnly)
            .disabled(at == steps.count - 1)
        }
        .padding(.horizontal, 12)
        .frame(height: 44)
        .glassEffect(.regular.interactive(), in: .capsule)
    }
}

/// Small colour pictures for menus: a colour map's ramp, a lane preset's five dots. Drawn in their own colours
/// (a menu would otherwise tint them like a symbol).
@MainActor
enum Swatch {
    static func ramp(_ lut: [UInt32]) -> UIImage {
        let size = CGSize(width: 32, height: 14)
        let image = UIGraphicsImageRenderer(size: size).image { ctx in
            UIBezierPath(roundedRect: CGRect(origin: .zero, size: size), cornerRadius: 4).addClip()
            let columns = Int(size.width)
            for x in 0..<columns {
                uiColor(lut[min(lut.count - 1, x * (lut.count - 1) / (columns - 1))]).setFill()
                ctx.fill(CGRect(x: CGFloat(x), y: 0, width: 1, height: size.height))
            }
        }
        return image.withRenderingMode(.alwaysOriginal)
    }

    static func dots(_ colors: [UInt32]) -> UIImage {
        let d: CGFloat = 8, gap: CGFloat = 3
        let size = CGSize(width: CGFloat(colors.count) * (d + gap) - gap, height: d)
        let image = UIGraphicsImageRenderer(size: size).image { _ in
            for (i, color) in colors.enumerated() {
                uiColor(color).setFill()
                UIBezierPath(ovalIn: CGRect(x: CGFloat(i) * (d + gap), y: 0, width: d, height: d)).fill()
            }
        }
        return image.withRenderingMode(.alwaysOriginal)
    }

    private static func uiColor(_ argb: UInt32) -> UIColor {
        UIColor(red: CGFloat(argb >> 16 & 0xFF) / 255, green: CGFloat(argb >> 8 & 0xFF) / 255,
                blue: CGFloat(argb & 0xFF) / 255, alpha: 1)
    }
}

/// Y-T time base, stepped through a bench scope's 1-2-5 sequence.
private struct TimeBaseStepper: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let steps = Settings.oscTimeDivs
        let at = steps.indices.min { abs(steps[$0] - model.settings.oscTimeDivMs) < abs(steps[$1] - model.settings.oscTimeDivMs) } ?? 3
        HStack(spacing: 4) {
            Button("Less time per division", systemImage: "minus") {
                model.settings.oscTimeDivMs = steps[max(at - 1, 0)]
            }
            .labelStyle(.iconOnly)
            .disabled(at == 0)
            Text(oscTimeLabel(steps[at]))
                .font(.system(.footnote, design: .monospaced).bold())
                .frame(minWidth: 56)
            Button("More time per division", systemImage: "plus") {
                model.settings.oscTimeDivMs = steps[min(at + 1, steps.count - 1)]
            }
            .labelStyle(.iconOnly)
            .disabled(at == steps.count - 1)
        }
        .padding(.horizontal, 12)
        .frame(height: 44)
        .glassEffect(.regular.interactive(), in: .capsule)
    }
}

/// The Stems page's front panel: for a song SpectraGate separates, which stems are heard (all of them, the
/// song itself, until one is picked); then the lanes' colour preset and which lanes stand still — a lit
/// button is held still, a plain one scrolls. Each button carries its lane's colour.
private struct StemHoldToggles: View {
    @Environment(AppModel.self) private var model
    @Environment(\.colorScheme) private var scheme

    /// SpectraGate separates what is playing: a file, with the model in this build and chosen in Settings.
    private var gate: Bool {
        model.settings.source == .file && model.settings.stemEngine == .gate && StemModels.hasGate
    }

    /// SpectraGate live separates the mic or other apps, synth included.
    private var liveGate: Bool { !gate && StemModels.liveGate(model.settings) }

    var body: some View {
        @Bindable var model = model
        let palette = Palette.of(dark: scheme == .dark)
        ScrollView(.horizontal, showsIndicators: false) {
            GlassEffectContainer(spacing: 8) {
                VStack(alignment: .leading, spacing: 8) {
                    if model.stemsPlayable { hearRow(palette) }
                    holdRow(palette)
                }
                .padding(.horizontal, 4)
            }
        }
        .controlSize(.small)
        .scrollClipDisabled()
    }

    /// Play the song, or only the stems picked: a lit stem is heard, and picking more adds them, as solo
    /// buttons do. All of them is the song again.
    private func hearRow(_ palette: Palette) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "speaker.wave.2.fill")
                .font(.caption)
                .foregroundStyle(.secondary)
                .frame(width: 34)
                .accessibilityHidden(true)
            Text("Hear").font(.caption).foregroundStyle(.secondary)
            if model.heard.isEmpty {
                Button("All") { model.heard = [] }.buttonStyle(.glassProminent)
                    .accessibilityLabel("Hearing the whole song")
            } else {
                Button("All") { model.heard = [] }.buttonStyle(.glass)
                    .accessibilityLabel("Hear the whole song")
            }
            hear(.vocals, 2, palette)
            hear(.synth, 4, palette)
            hear(.other, 3, palette)
            hear(.bass, 1, palette)
            hear(.drums, 0, palette)
        }
    }

    /// `slot`: the lane's colour slot, as for `hold`.
    @ViewBuilder
    private func hear(_ stem: Stem, _ slot: Int, _ palette: Palette) -> some View {
        let on = model.heard.contains(stem)
        let label = HStack(spacing: 5) {
            Circle()
                .fill(Color(argb: palette.stemColor(slot, model.settings.stemColors)))
                .frame(width: 7, height: 7)
                .overlay(Circle().stroke(.white.opacity(on ? 0.6 : 0), lineWidth: 1))
            Text(stem.label)
        }
        if on {
            Button { model.toggleHeard(stem) } label: { label }.buttonStyle(.glassProminent)
                .accessibilityLabel("\(stem.label), heard")
        } else {
            Button { model.toggleHeard(stem) } label: { label }.buttonStyle(.glass)
                .accessibilityLabel("Hear \(stem.label)")
        }
    }

    private func holdRow(_ palette: Palette) -> some View {
        @Bindable var model = model
        return HStack(spacing: 8) {
            Menu {
                if gate || liveGate {
                    Section("Song style") {
                        ForEach(SongStyle.allCases, id: \.self) { style in
                            Toggle(style.label, isOn: Binding(get: { model.settings.songStyle == style },
                                                              set: { if $0 { model.settings.songStyle = style } }))
                        }
                    }
                }
                Section("Lane heights") {
                    ForEach(LaneHeights.allCases, id: \.self) { h in
                        Toggle(h.label, isOn: Binding(get: { model.settings.laneHeights == h },
                                                      set: { if $0 { model.settings.laneHeights = h } }))
                    }
                }
                Section("Lane colours") {
                    ForEach(StemColors.allCases, id: \.self) { preset in
                        Toggle(isOn: Binding(get: { model.settings.stemColors == preset },
                                             set: { if $0 { model.settings.stemColors = preset } })) {
                            Label {
                                Text(preset.label)
                            } icon: {
                                Image(uiImage: Swatch.dots([2, 4, 3, 1, 0].map { palette.stemColor($0, preset) }))
                            }
                        }
                    }
                }
            } label: {
                Label("Lane colours", systemImage: "paintpalette")
                    .labelStyle(.iconOnly)
            }
            .menuOrder(.fixed)
            .buttonStyle(.glass)
            Text("Hold still").font(.caption).foregroundStyle(.secondary)
            hold("Vocals", 2, $model.settings.holdVocals, palette)
            if gate || liveGate || (model.settings.stemSynth && StemModels.hasSynth) {
                hold("Synth", 4, $model.settings.holdSynth, palette)
            }
            hold("Instruments", 3, $model.settings.holdOther, palette)
            hold("Bass/808", 1, $model.settings.holdBass, palette)
            hold("Drums", 0, $model.settings.holdDrums, palette)
        }
    }

    /// `slot`: the lane's colour slot (Stem.kt's order: drums, bass, vocals, other, synth).
    @ViewBuilder
    private func hold(_ name: String, _ slot: Int, _ on: Binding<Bool>, _ palette: Palette) -> some View {
        let label = HStack(spacing: 5) {
            Circle()
                .fill(Color(argb: palette.stemColor(slot, model.settings.stemColors)))
                .frame(width: 7, height: 7)
                .overlay(Circle().stroke(.white.opacity(on.wrappedValue ? 0.6 : 0), lineWidth: 1))
            Text(name)
        }
        if on.wrappedValue {
            Button { on.wrappedValue.toggle() } label: { label }.buttonStyle(.glassProminent)
                .accessibilityLabel("\(name), held still")
        } else {
            Button { on.wrappedValue.toggle() } label: { label }.buttonStyle(.glass)
                .accessibilityLabel("\(name), scrolling")
        }
    }
}

/// A failure or a warning, on tinted glass under the navigation bar.
private struct Banner: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        if case .failed(let kind, let message) = model.engineState {
            content(message, tint: .red) {
                if kind == .permission {
                    Button("Open Settings") {
                        if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                    }
                } else {
                    Button("Try again") { model.restart() }
                }
            }
        } else if let warning = model.warning {
            content(warning, tint: .orange) {
                Button("Dismiss", systemImage: "xmark") { model.dismissWarning() }.labelStyle(.iconOnly)
            }
        }
    }

    private func content(_ text: String, tint: Color, @ViewBuilder action: () -> some View) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Text(text).font(.footnote).frame(maxWidth: .infinity, alignment: .leading)
            action().font(.footnote.bold())
        }
        .padding(12)
        .glassEffect(.regular.tint(tint.opacity(0.25)), in: .rect(cornerRadius: 18))
    }
}
