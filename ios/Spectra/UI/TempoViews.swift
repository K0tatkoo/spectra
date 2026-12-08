import AVFoundation
import SwiftUI
import SpectraCore

/// The tempo as the UI shows it at one moment: the number in the DJ count (or
/// the other one, if swapped), the other count, how sure, and how bright the
/// beat light is right now.
struct TempoNow {
    enum Status { case stopped, listening, noBeat, weak, steady }

    var status: Status = .stopped
    var bpm: Double = 0
    var other: Double = 0
    /// 1 on a beat, fading to 0 over the next tenth of a second.
    var flash: Double = 0
    /// The whole song has been read (a file).
    var fromSong = false
    /// What a swap to the other count is kept against: the song's tempo, or the live reading's.
    var swapKey: Double = 0
    /// Beats per bar, and where the beat heard now falls in it (0 = beat 1); nil until known.
    var perBar: Int?
    var barPos: Int?
    /// A file: the time into it heard now, for setting the 1.
    var songTime: Double?

    @MainActor static func read(_ model: AppModel) -> TempoNow {
        var t = TempoNow()
        guard model.isRunning else { return t }
        let r = model.engine.tempo.reading()
        t.status = .listening
        if model.settings.source == .file, let song = r.song, let file = model.fileCapture {
            // the beat heard now: the player's clock less what the speaker still has to play
            let s = AVAudioSession.sharedInstance()
            let heard = file.currentTime - s.outputLatency - s.ioBufferDuration
            let e = song.tempo
            t.fromSong = true
            t.status = !e.steady ? .noBeat : e.confident ? .steady : .weak
            let bpm = song.bpm(at: heard)
            t.bpm = bpm
            t.other = e.other * bpm / e.bpm
            t.swapKey = e.bpm
            if e.steady, file.isPlaying, !model.frozen, let last = song.beats(around: heard).last {
                t.flash = exp(-(heard - last) / 0.1)
            }
            if e.steady, let bars = r.songBars, let i = song.beatIndex(atOrBefore: heard) {
                t.perBar = bars.perBar
                t.barPos = bars.position(i)
                t.songTime = heard
            }
        } else if let e = r.estimate {
            t.status = !e.steady ? .noBeat : e.confident ? .steady : .weak
            t.bpm = e.bpm
            t.other = e.other
            t.swapKey = e.bpm
            if e.steady, !model.frozen, let at = r.beatAt, let p = r.period, p > 0 {
                let now = ProcessInfo.processInfo.systemUptime
                let last = at + floor((now - at) / p) * p
                t.flash = exp(-(now - last) / 0.1)
                if let m = r.barPerBar, let ref = r.barRefUptime, let pos = r.barRefPos {
                    let k = Int(floor((now - ref) / p + 1e-6))
                    t.perBar = m
                    t.barPos = ((pos + k) % m + m) % m
                }
            }
        }
        if model.tempoSwapped(for: t.swapKey), t.status == .steady || t.status == .weak {
            swap(&t.bpm, &t.other)
        }
        return t
    }
}

/// The player bar's tempo: a light that flashes on the beat and the BPM, with
/// the other count small beside it. Tapping it opens the tempo sheet.
struct TempoBadge: View {
    @Environment(AppModel.self) private var model
    var compact = false

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 60)) { _ in
            let t = TempoNow.read(model)
            if t.status != .stopped {
                Button { model.showTempo = true } label: { label(t) }
                    .buttonStyle(.plain)
                    .accessibilityLabel(accessibility(t))
                    .accessibilityHint("Shows the tempo over time")
            }
        }
    }

    private func label(_ t: TempoNow) -> some View {
        HStack(spacing: 6) {
            Circle()
                .fill(Color.accentColor.opacity(t.status == .steady || t.status == .weak ? 0.25 + 0.75 * t.flash : 0.15))
                .frame(width: 8, height: 8)
                .scaleEffect(1 + 0.35 * t.flash)
            switch t.status {
            case .steady, .weak:
                VStack(alignment: .trailing, spacing: -1) {
                    HStack(alignment: .firstTextBaseline, spacing: 2) {
                        Text(String(format: "%.1f", t.bpm)).font(.subheadline.weight(.semibold)).monospacedDigit()
                        Text("BPM").font(.caption2.weight(.semibold)).foregroundStyle(.secondary)
                    }
                    if !compact, Swift.abs(t.other - t.bpm) > 1 {
                        Text(String(format: "%.0f", t.other)).font(.caption2).foregroundStyle(.tertiary).monospacedDigit()
                    }
                }
                .opacity(t.status == .weak ? 0.6 : 1)
            case .noBeat:
                Text("no beat").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            case .listening, .stopped:
                Text("– BPM").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            }
        }
        .fixedSize()
        .contentShape(.rect)
    }

    private func accessibility(_ t: TempoNow) -> String {
        switch t.status {
        case .steady: String(format: "Tempo %.1f BPM", t.bpm)
        case .weak: String(format: "Tempo about %.0f BPM, weak beat", t.bpm)
        case .noBeat: "No steady beat"
        case .listening, .stopped: "Finding the tempo"
        }
    }
}

/// The tempo sheet: the number, the other count (and a button to show that one
/// instead), how sure, and the tempo over time — the whole song for a file,
/// the last five minutes live.
struct TempoSheet: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            TimelineView(.animation(minimumInterval: 1.0 / 30)) { _ in
                let t = TempoNow.read(model)
                List {
                    Section {
                        header(t)
                    }
                    Section {
                        TempoGraph()
                            .frame(height: 220)
                            .listRowInsets(EdgeInsets(top: 12, leading: 12, bottom: 12, trailing: 12))
                    } header: {
                        Text(model.settings.source == .file ? "Tempo over the song" : "Tempo, last five minutes")
                    } footer: {
                        Text(footer(t))
                    }
                }
            }
            .navigationTitle("Tempo")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
            }
        }
        .presentationDetents([.medium, .large])
    }

    @ViewBuilder private func header(_ t: TempoNow) -> some View {
        HStack(alignment: .center, spacing: 16) {
            Circle()
                .fill(Color.accentColor.opacity(t.status == .steady || t.status == .weak ? 0.25 + 0.75 * t.flash : 0.15))
                .frame(width: 18, height: 18)
                .scaleEffect(1 + 0.3 * t.flash)
            VStack(alignment: .leading, spacing: 2) {
                switch t.status {
                case .steady, .weak:
                    HStack(alignment: .firstTextBaseline, spacing: 4) {
                        Text(String(format: "%.1f", t.bpm)).font(.system(size: 44, weight: .semibold)).monospacedDigit()
                        Text("BPM").font(.headline).foregroundStyle(.secondary)
                    }
                    Text(t.status == .steady ? "Steady beat" : "Weak beat: a rough reading")
                        .font(.subheadline).foregroundStyle(.secondary)
                    BarRow(t: t)
                        .padding(.top, 6)
                case .noBeat:
                    Text("No steady beat").font(.title2.weight(.semibold))
                    Text("Speech, free tempo or a held sound").font(.subheadline).foregroundStyle(.secondary)
                case .listening, .stopped:
                    Text("Listening…").font(.title2.weight(.semibold))
                    Text("The tempo shows after about four seconds of music").font(.subheadline).foregroundStyle(.secondary)
                }
            }
            Spacer(minLength: 0)
        }
        if t.status == .steady || t.status == .weak, Swift.abs(t.other - t.bpm) > 1 {
            Button {
                model.swapTempoCount(key: t.swapKey)
            } label: {
                HStack {
                    Text("Counted the other way")
                    Spacer()
                    Text(String(format: "%.1f BPM", t.other)).monospacedDigit().foregroundStyle(.secondary)
                    Image(systemName: "arrow.left.arrow.right").foregroundStyle(.tint)
                }
            }
            .accessibilityHint("Shows this count instead")
        }
    }

    private func footer(_ t: TempoNow) -> String {
        let count = "Spectra counts the way DJs do: drum & bass 174, dubstep 140, hip-hop 90."
        if model.settings.source == .file {
            return t.fromSong ? count + " The whole song has been read, so the beat light is exact."
                              : count + " Reading the whole song; until then this is the live reading."
        }
        return count + " A new song's tempo takes over within about eight seconds."
    }
}

/// Tempo over time: the song's curve with the playhead, or the live history.
struct TempoGraph: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Canvas { ctx, size in
            let r = model.engine.tempo.reading()
            var xs: [Double] = [], ys: [Double] = [], gaps: [Bool] = []
            var xMax = 0.0, playhead: Double? = nil
            var flip = 1.0
            let reading = model.settings.source == .file && r.song == nil
            if reading {
                ctx.draw(Text("Reading the whole song…").font(.footnote).foregroundStyle(.secondary),
                         at: CGPoint(x: size.width / 2, y: size.height / 2))
                return
            }
            if model.settings.source == .file, let song = r.song, let file = model.fileCapture {
                xs = song.curveSeconds
                ys = song.curveBpm
                gaps = song.curveConfidence.map { $0 < Tempo.noBeatConfidence }
                xMax = max(file.duration, xs.last ?? 1)
                playhead = file.currentTime
                if model.tempoSwapped(for: song.tempo.bpm) { flip = song.tempo.other / song.tempo.bpm }
            } else if !r.history.isEmpty {
                let end = r.history.last!.seconds
                xs = r.history.map { $0.seconds - (end - TempoHub.historySeconds) }
                ys = r.history.map(\.bpm)
                gaps = r.history.map { !$0.steady }
                xMax = TempoHub.historySeconds
                playhead = nil
                if let e = r.estimate, model.tempoSwapped(for: e.bpm) { flip = e.other / e.bpm }
            }
            ys = ys.map { $0 * flip }
            let good = zip(ys, gaps).filter { !$0.1 }.map(\.0)
            guard !xs.isEmpty, let lo0 = good.min(), let hi0 = good.max() else {
                ctx.draw(Text("The tempo will draw here").font(.footnote).foregroundStyle(.secondary),
                         at: CGPoint(x: size.width / 2, y: size.height / 2))
                return
            }
            // a range at least ±4 BPM around what was heard, on whole numbers
            let mid = (lo0 + hi0) / 2
            let half = max(4, (hi0 - lo0) / 2 * 1.2)
            let lo = floor(mid - half), hi = ceil(mid + half)
            let left = 36.0, plot = CGRect(x: left, y: 6, width: size.width - left - 4, height: size.height - 24)
            func px(_ x: Double) -> CGFloat { plot.minX + CGFloat(x / max(xMax, 1)) * plot.width }
            func py(_ y: Double) -> CGFloat { plot.maxY - CGFloat((y - lo) / max(hi - lo, 1e-9)) * plot.height }

            // grid: three BPM lines, labelled
            for k in 0...2 {
                let v = lo + (hi - lo) * Double(k) / 2
                var p = Path()
                p.move(to: CGPoint(x: plot.minX, y: py(v)))
                p.addLine(to: CGPoint(x: plot.maxX, y: py(v)))
                ctx.stroke(p, with: .color(.secondary.opacity(0.25)), lineWidth: 0.5)
                ctx.draw(Text(String(format: "%.0f", v)).font(.caption2).monospacedDigit().foregroundStyle(.secondary),
                         at: CGPoint(x: left - 6, y: py(v)), anchor: .trailing)
            }
            // time labels
            let endLabel = model.settings.source == .file ? clock(xMax) : "now"
            let startLabel = model.settings.source == .file ? "0:00" : "−5 min"
            ctx.draw(Text(startLabel).font(.caption2).foregroundStyle(.secondary), at: CGPoint(x: plot.minX, y: size.height - 2), anchor: .bottomLeading)
            ctx.draw(Text(endLabel).font(.caption2).foregroundStyle(.secondary), at: CGPoint(x: plot.maxX, y: size.height - 2), anchor: .bottomTrailing)

            // the curve, broken where there was no steady beat
            var path = Path()
            var pen = false
            for i in xs.indices {
                if gaps[i] { pen = false; continue }
                let p = CGPoint(x: px(xs[i]), y: py(min(max(ys[i], lo), hi)))
                if pen { path.addLine(to: p) } else { path.move(to: p) }
                pen = true
            }
            ctx.stroke(path, with: .color(.accentColor), style: StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))

            if let ph = playhead {
                var p = Path()
                p.move(to: CGPoint(x: px(ph), y: plot.minY))
                p.addLine(to: CGPoint(x: px(ph), y: plot.maxY))
                ctx.stroke(p, with: .color(.primary.opacity(0.6)), lineWidth: 1)
            }
        }
        .accessibilityLabel("Tempo over time")
    }

    private func clock(_ s: Double) -> String {
        let v = Int(s.isFinite ? s : 0)
        return String(format: "%d:%02d", v / 60, v % 60)
    }
}


/// The beats of the bar under the tempo: a box per beat (3 or 4), the beat
/// heard now lit. Tapping it on the 1 sets the 1 there.
struct BarRow: View {
    let t: TempoNow
    @Environment(AppModel.self) private var model

    var body: some View {
        if let m = t.perBar {
            Button { model.setBarOne(t) } label: {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 6) {
                        ForEach(0..<m, id: \.self) { k in
                            let on = t.barPos == k
                            RoundedRectangle(cornerRadius: 4)
                                .fill(Color.accentColor.opacity(on ? 0.35 + 0.65 * max(t.flash, 0.4) : 0.15))
                                .overlay(alignment: .bottomLeading) {
                                    Text("\(k + 1)").font(.caption2.weight(.semibold)).monospacedDigit()
                                        .foregroundStyle(on ? Color.white : Color.secondary)
                                        .padding(.leading, 5).padding(.bottom, 2)
                                }
                                .frame(width: 44, height: 22)
                        }
                    }
                    Text("\(m) beats a bar · tap on the 1 to set it").font(.caption).foregroundStyle(.secondary)
                }
            }
            .buttonStyle(.plain)
            .accessibilityLabel(t.barPos.map { "Beat \($0 + 1) of \(m)" } ?? "\(m) beats a bar")
            .accessibilityHint("Tap on the first beat of the bar to set it")
        } else if t.status == .steady || t.status == .weak {
            Text("Finding the bars…").font(.caption).foregroundStyle(.secondary)
        }
    }
}
