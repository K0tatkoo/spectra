package com.n3d.spectra.ui.screens

import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.layout
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.LifecycleResumeEffect
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.n3d.spectra.audio.AudioEngine
import com.n3d.spectra.audio.FilePlayer
import com.n3d.spectra.dsp.AnalysisFrame
import com.n3d.spectra.dsp.PeakHold
import com.n3d.spectra.settings.ColorMap
import com.n3d.spectra.settings.LaneHeights
import com.n3d.spectra.settings.StemColors
import com.n3d.spectra.settings.OscMode
import com.n3d.spectra.settings.Settings
import com.n3d.spectra.settings.SourceKind
import com.n3d.spectra.settings.SpectrumPreset
import com.n3d.spectra.settings.VersionLabel
import com.n3d.spectra.settings.VizPage
import com.n3d.spectra.settings.WaveformMode
import com.n3d.spectra.settings.oscTimeLabel
import com.n3d.spectra.stems.ScopeRunner
import com.n3d.spectra.stems.Stem
import com.n3d.spectra.stems.holdingStill
import com.n3d.spectra.stems.holdsStill
import com.n3d.spectra.ui.MainViewModel
import com.n3d.spectra.ui.VizSurface
import com.n3d.spectra.ui.neu.NeuButton
import com.n3d.spectra.ui.neu.NeuChip
import com.n3d.spectra.ui.neu.NeuIconAction
import com.n3d.spectra.ui.neu.NeuIconButton
import com.n3d.spectra.ui.neu.NeuIcons
import com.n3d.spectra.ui.neu.NeuPicker
import com.n3d.spectra.ui.neu.NeuSegmented
import com.n3d.spectra.ui.neu.NeuSlider
import com.n3d.spectra.ui.neu.NeuWell
import com.n3d.spectra.ui.theme.LocalPalette
import com.n3d.spectra.ui.theme.Neumorph
import com.n3d.spectra.ui.theme.toComposeColor
import java.util.Locale
import kotlinx.coroutines.delay

@Composable
fun HomeScreen(
    viewModel: MainViewModel,
    onOpenSettings: () -> Unit,
    onStart: () -> Unit,
    onStop: () -> Unit,
    onPickFile: () -> Unit,
    onOpenTempo: () -> Unit,
) {
    val palette = LocalPalette.current
    val settings by viewModel.settings.collectAsStateWithLifecycle()
    val frame by viewModel.frame.collectAsStateWithLifecycle()
    val state by viewModel.engineState.collectAsStateWithLifecycle()
    val warning by viewModel.warning.collectAsStateWithLifecycle()
    val paused by viewModel.paused.collectAsStateWithLifecycle()

    val running = state is AudioEngine.State.Running || state is AudioEngine.State.Starting

    // Tell the engine which page is actually on screen. The stem model and the
    // held-still scopes cost real battery, and only run for a page someone can
    // see — so this has to go back to null the moment the app is not visible.
    LifecycleResumeEffect(settings.page) {
        AudioEngine.inAppPage = settings.page
        onPauseOrDispose { AudioEngine.inAppPage = null }
    }

    Column(
        Modifier
            .fillMaxSize()
            .background(palette.bg.toComposeColor())
            .systemBarsPadding()
            .padding(horizontal = GUTTER, vertical = 10.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Row {
                    Text(
                        "Spectra",
                        color = palette.text.toComposeColor(),
                        fontSize = 22.sp,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.alignByBaseline(),
                    )
                    // The installed version, read off the package: what a bug
                    // report or "is the update on?" needs, without opening Settings.
                    val version = VersionLabel.of(viewModel.updates.installedVersionName)
                    if (version.number.isNotEmpty()) {
                        Spacer(Modifier.width(6.dp))
                        Text(
                            version.number,
                            color = palette.textFaint.toComposeColor(),
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Medium,
                            modifier = Modifier.alignByBaseline(),
                        )
                    }
                    // A pre-release says so: a flat violet badge, like every
                    // other filled control on the sites and in the apps.
                    version.stage?.let { stage ->
                        Spacer(Modifier.width(6.dp))
                        Text(
                            stage,
                            color = Color.White,
                            fontSize = 9.sp,
                            fontWeight = FontWeight.Bold,
                            letterSpacing = 0.6.sp,
                            modifier = Modifier
                                .alignByBaseline()
                                .background(palette.accentFill.toComposeColor(), RoundedCornerShape(4.dp))
                                .padding(horizontal = 5.dp, vertical = 1.dp),
                        )
                    }
                }
                Text(
                    statusText(state, paused),
                    color = palette.textFaint.toComposeColor(),
                    fontSize = 11.sp,
                )
            }
            // The tempo, on every page: the BPM with a light on the beat. Tapping it opens the tempo panel.
            TempoBadge(
                running = state is AudioEngine.State.Running,
                source = settings.source,
                frozen = paused,
                swapped = viewModel::tempoSwapped,
                onOpen = onOpenTempo,
            )
            Spacer(Modifier.width(10.dp))
            NeuIconButton(onClick = onOpenSettings, icon = NeuIcons.Tune, contentDescription = "Settings")
        }

        Spacer(Modifier.height(12.dp))

        val failure = state as? AudioEngine.State.Failed
        if (failure != null) {
            Banner(text = failure.message, tone = palette.bad, onDismiss = null)
            Spacer(Modifier.height(10.dp))
        } else if (warning != null) {
            Banner(text = warning!!, tone = palette.warn, onDismiss = viewModel::dismissWarning)
            Spacer(Modifier.height(10.dp))
        }

        NeuWell(
            Modifier
                .fillMaxWidth()
                .weight(1f),
            radius = Neumorph.RadiusLg,
        ) {
            VizSurface(
                page = settings.page,
                frame = frame,
                settings = settings,
                modifier = Modifier.fillMaxSize().padding(10.dp),
            )
        }

        Spacer(Modifier.height(12.dp))
        PageChips(
            selected = settings.page,
            onSelect = { page -> viewModel.update { it.copy(page = page) } },
        )

        if (settings.page == VizPage.SPECTRUM) {
            Spacer(Modifier.height(12.dp))
            // A professional starting point for the page; "Custom" once one of its numbers is changed.
            NeuPicker(
                options = listOf<SpectrumPreset?>(null) + SpectrumPreset.entries,
                selected = SpectrumPreset.matching(settings),
                onSelect = { v -> if (v != null) viewModel.update { v.apply(it) } },
                labelOf = { it?.let { p -> "${p.short} · ${p.blurb}" } ?: "Custom view" },
                modifier = Modifier.fillMaxWidth(),
            )
        }

        if (settings.page == VizPage.SPECTROGRAM) {
            Spacer(Modifier.height(12.dp))
            NeuPicker(
                options = ColorMap.entries.toList(),
                selected = settings.colorMap,
                onSelect = { v -> viewModel.update { it.copy(colorMap = v) } },
                labelOf = { "${it.label} · ${it.blurb}" },
                modifier = Modifier.fillMaxWidth(),
            )
        }

        if (settings.page == VizPage.WAVEFORM) {
            Spacer(Modifier.height(12.dp))
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                NeuSegmented(
                    options = WaveformMode.entries.toList(),
                    selected = settings.waveformMode,
                    onSelect = { mode -> viewModel.update { it.copy(waveformMode = mode) } },
                    modifier = Modifier.weight(1f),
                    labelOf = { it.label },
                )
                Spacer(Modifier.width(10.dp))
                HeightStepper(
                    height = settings.waveformModeHeight,
                    onHeight = { h -> viewModel.update { it.withWaveformModeHeight(h) } },
                )
            }
        }

        if (settings.page == VizPage.OSCILLOSCOPE) {
            Spacer(Modifier.height(12.dp))
            ScopeControls(
                mode = settings.oscMode,
                timeDivMs = settings.oscTimeDivMs,
                onMode = { mode -> viewModel.update { it.copy(oscMode = mode) } },
                onTimeDiv = { ms -> viewModel.update { it.copy(oscTimeDivMs = ms) } },
            )
        }

        if (settings.page == VizPage.STEMS) {
            Spacer(Modifier.height(12.dp))
            StemHoldChips(
                lanes = ScopeRunner.lanesFor(settings.stemSynth && AudioEngine.synthModel != null),
                isHeld = { stem -> settings.holdsStill(stem) },
                onToggle = { stem -> viewModel.update { it.holdingStill(stem, !it.holdsStill(stem)) } },
                colorOf = { stem -> palette.stemColor(stem.ordinal, settings.stemColors).toComposeColor() },
            )
            Spacer(Modifier.height(10.dp))
            // How the lanes look, on the page: their colours, and how tall a quiet lane is drawn.
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                NeuPicker(
                    options = StemColors.entries.toList(),
                    selected = settings.stemColors,
                    onSelect = { v -> viewModel.update { it.copy(stemColors = v) } },
                    labelOf = { "Colours: ${it.label}" },
                    modifier = Modifier.weight(1f),
                )
                NeuPicker(
                    options = LaneHeights.entries.toList(),
                    selected = settings.laneHeights,
                    onSelect = { v -> viewModel.update { it.copy(laneHeights = v) } },
                    labelOf = { it.label },
                    modifier = Modifier.weight(1f),
                )
            }
        }

        Spacer(Modifier.height(12.dp))
        Readouts(frame)

        if (settings.source == SourceKind.FILE) {
            Spacer(Modifier.height(12.dp))
            FilePlayerRow(running = running, onStart = onStart, onPickFile = onPickFile)
        }

        Spacer(Modifier.height(12.dp))
        NeuSegmented(
            options = SourceKind.entries.toList(),
            selected = settings.source,
            onSelect = { source ->
                viewModel.update { it.copy(source = source) }
                // Changing source means a different capture object entirely, so
                // an already-running analyser has to be restarted by hand.
                if (running) {
                    onStop()
                }
            },
            modifier = Modifier.fillMaxWidth(),
            labelOf = { it.label },
        )

        Spacer(Modifier.height(10.dp))
        Row(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            NeuButton(
                onClick = { if (running) onStop() else onStart() },
                label = if (running) "Stop" else "Start",
                primary = !running,
                modifier = Modifier.weight(1f),
            )
            if (settings.source != SourceKind.FILE) {
                NeuIconButton(
                    onClick = { AudioEngine.setPaused(!paused) },
                    icon = if (paused) NeuIcons.Play else NeuIcons.Pause,
                    contentDescription = if (paused) "Resume" else "Pause",
                    active = paused,
                )
            }
            NeuIconButton(onClick = viewModel::resetMeters, icon = NeuIcons.Reset, contentDescription = "Reset meters")
        }
    }
}

@Composable
private fun Banner(text: String, tone: Int, onDismiss: (() -> Unit)?) {
    val palette = LocalPalette.current
    Row(
        Modifier
            .fillMaxWidth()
            .background(
                androidx.compose.ui.graphics.Color(tone).copy(alpha = 0.12f),
                androidx.compose.foundation.shape.RoundedCornerShape(Neumorph.RadiusMd),
            )
            .padding(12.dp),
        verticalAlignment = Alignment.Top,
    ) {
        Text(
            text,
            color = palette.text.toComposeColor(),
            fontSize = 12.sp,
            lineHeight = 17.sp,
            modifier = Modifier.weight(1f),
        )
        if (onDismiss != null) {
            Spacer(Modifier.width(8.dp))
            NeuIconAction(NeuIcons.Close, "Dismiss", onDismiss)
        }
    }
}

/** The page's side margin. Everything lines up on it; only the chip rows run past it. */
private val GUTTER = 16.dp

/**
 * A row of chips wider than the screen, scrolled sideways.
 *
 * It spans the whole screen and pads its content by the [GUTTER] instead of
 * sitting inside it. At rest the first chip still lines up with everything
 * above it, but a chip scrolling away now runs on to the edge of the glass,
 * and the chips at either end keep the whole of their shadow. Inside the
 * gutter, a scroll row clips at the gutter: chips were sliced off 16 dp short
 * of both screen edges, and the end chips' shadows were cut flat.
 */
@Composable
private fun ChipRow(content: @Composable RowScope.() -> Unit) {
    Row(
        Modifier
            .fillMaxWidth()
            .bleed(GUTTER)
            .horizontalScroll(rememberScrollState())
            .padding(horizontal = GUTTER),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.CenterVertically,
        content = content,
    )
}

/** Lays this out [by] wider on each side than its parent allows, overhanging both edges equally. */
private fun Modifier.bleed(by: Dp): Modifier = layout { measurable, constraints ->
    val extra = if (constraints.hasBoundedWidth) by.roundToPx() * 2 else 0
    val placeable = measurable.measure(
        constraints.copy(minWidth = constraints.minWidth + extra, maxWidth = constraints.maxWidth + extra),
    )
    layout((placeable.width - extra).coerceAtLeast(constraints.minWidth), placeable.height) {
        placeable.place(-extra / 2, 0)
    }
}

@Composable
private fun PageChips(selected: VizPage, onSelect: (VizPage) -> Unit) {
    ChipRow {
        VizPage.entries.forEach { page ->
            NeuChip(
                label = page.label,
                selected = page == selected,
                onClick = { onSelect(page) },
                modifier = if (page == selected) Modifier.scrolledIntoView() else Modifier,
            )
        }
    }
}

/**
 * Scrolls the row this sits in until all of it shows, a [GUTTER] clear of the
 * screen edge, whenever it starts being drawn. The app reopens on the last
 * page used, and Waveform, Oscilloscope and Stems sit past the right edge:
 * without this the row opened with no chip lit at all. A chip tapped while
 * half off the edge slides fully in the same way.
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun Modifier.scrolledIntoView(): Modifier {
    val requester = remember { BringIntoViewRequester() }
    var size by remember { mutableStateOf(IntSize.Zero) }
    val margin = with(LocalDensity.current) { GUTTER.toPx() }
    LaunchedEffect(size) {
        if (size != IntSize.Zero) {
            requester.bringIntoView(Rect(-margin, 0f, size.width + margin, size.height.toFloat()))
        }
    }
    return onSizeChanged { size = it }.bringIntoViewRequester(requester)
}

/**
 * Which Stems lanes stand still. One chip per lane, top to bottom as drawn;
 * a pressed-in chip is held still, a raised one scrolls.
 */
@Composable
private fun StemHoldChips(
    lanes: List<Stem>,
    isHeld: (Stem) -> Boolean,
    onToggle: (Stem) -> Unit,
    colorOf: (Stem) -> Color,
) {
    val palette = LocalPalette.current
    ChipRow {
        Text("Hold still", color = palette.textFaint.toComposeColor(), fontSize = 11.sp)
        lanes.forEach { stem ->
            NeuChip(
                label = stem.label,
                selected = isHeld(stem),
                onClick = { onToggle(stem) },
                dot = colorOf(stem),
            )
        }
    }
}

/**
 * The Oscilloscope page's front panel: X-Y or Y-T, and in Y-T the time base,
 * stepped through a bench scope's 1-2-5 sequence. Everything else about the
 * tube is in Settings.
 */
@Composable
private fun ScopeControls(
    mode: OscMode,
    timeDivMs: Float,
    onMode: (OscMode) -> Unit,
    onTimeDiv: (Float) -> Unit,
) {
    val palette = LocalPalette.current
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        NeuSegmented(
            options = OscMode.entries.toList(),
            selected = mode,
            onSelect = onMode,
            modifier = Modifier.weight(1f),
            labelOf = { it.label },
        )
        if (mode == OscMode.YT) {
            val steps = Settings.OSC_TIME_DIVS
            val at = steps.indices.minBy { kotlin.math.abs(steps[it] - timeDivMs) }
            Spacer(Modifier.width(10.dp))
            NeuIconButton(
                onClick = { onTimeDiv(steps[(at - 1).coerceAtLeast(0)]) },
                icon = NeuIcons.Minus,
                contentDescription = "Less time per division",
                size = 44.dp,
            )
            Text(
                oscTimeLabel(steps[at]),
                color = palette.text.toComposeColor(),
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Bold,
                textAlign = TextAlign.Center,
                modifier = Modifier.width(62.dp),
            )
            NeuIconButton(
                onClick = { onTimeDiv(steps[(at + 1).coerceAtMost(steps.lastIndex)]) },
                icon = NeuIcons.Plus,
                contentDescription = "More time per division",
                size = 44.dp,
            )
        }
    }
}

@Composable
private fun Readouts(frame: AnalysisFrame?) {
    Row(
        Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Readout("RMS L", db(frame?.rmsDbL))
        Readout("RMS R", db(frame?.rmsDbR))
        Readout("PEAK", db(maxOf(frame?.peakDbL ?: -144f, frame?.peakDbR ?: -144f)))
        Readout("LUFS M", lufs(frame?.loudness?.momentary))
        Readout("CORR", frame?.let { String.format(Locale.US, "%+.2f", it.correlation) } ?: "—")
    }
}

@Composable
private fun Readout(label: String, value: String) {
    val palette = LocalPalette.current
    Column(horizontalAlignment = Alignment.CenterHorizontally) {
        Text(label, color = palette.textFaint.toComposeColor(), fontSize = 9.sp, letterSpacing = 0.8.sp)
        Text(
            value,
            color = palette.text.toComposeColor(),
            fontSize = 13.sp,
            fontFamily = FontFamily.Monospace,
            fontWeight = FontWeight.Bold,
        )
    }
}

private fun db(value: Float?): String = when {
    value == null -> "—"
    value <= PeakHold.FLOOR_DB + 1f -> "-inf"
    else -> String.format(Locale.US, "%.1f", value)
}

private fun lufs(value: Float?): String =
    if (value == null || value <= -70f) "—" else String.format(Locale.US, "%.1f", value)

private fun statusText(state: AudioEngine.State, paused: Boolean): String = when (state) {
    is AudioEngine.State.Running -> (if (paused) "paused · " else "") + state.describe
    is AudioEngine.State.Failed -> "stopped · error"
    AudioEngine.State.Starting -> "starting…"
    AudioEngine.State.Idle -> "idle"
}

/**
 * The Audio file source's player: the song, play and pause, where it is and how long it runs, a seek bar, and
 * a button to pick another song. Seeking waits for the finger to settle, so a drag doesn't seek on every pixel.
 */
@Composable
private fun FilePlayerRow(running: Boolean, onStart: () -> Unit, onPickFile: () -> Unit) {
    val palette = LocalPalette.current
    val player by FilePlayer.state.collectAsStateWithLifecycle()
    val song = player.song
    var scrub by remember { mutableStateOf<Float?>(null) }
    LaunchedEffect(scrub) {
        val target = scrub ?: return@LaunchedEffect
        delay(120)
        FilePlayer.seekTo(target.toLong())
        delay(250)
        scrub = null
    }
    Column(Modifier.fillMaxWidth()) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            NeuIconButton(
                onClick = {
                    when {
                        song == null -> onPickFile()
                        !running -> onStart()
                        else -> FilePlayer.toggle()
                    }
                },
                icon = if (running && player.playing) NeuIcons.Pause else NeuIcons.Play,
                contentDescription = if (running && player.playing) "Pause the song" else "Play the song",
                size = 44.dp,
            )
            Spacer(Modifier.width(10.dp))
            Column(Modifier.weight(1f)) {
                Text(
                    song?.name ?: "No song picked",
                    color = (if (song == null) palette.textFaint else palette.text).toComposeColor(),
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                val at = scrub?.toLong() ?: player.positionMs
                Text(
                    if (song == null) "Pick a song to play it through Spectra"
                    else "${clock(at)} / ${clock(song.durationMs)}" + if (player.ended) " · ended" else "",
                    color = palette.textFaint.toComposeColor(),
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                )
            }
            Spacer(Modifier.width(10.dp))
            NeuButton(onClick = onPickFile, label = if (song == null) "Pick a song" else "Change")
        }
        if (song != null && song.durationMs > 0) {
            NeuSlider(
                value = scrub ?: player.positionMs.toFloat(),
                onValueChange = { scrub = it },
                valueRange = 0f..song.durationMs.toFloat(),
                modifier = Modifier.fillMaxWidth().padding(top = 8.dp),
            )
        }
    }
}

/** 3:07, or 1:02:45 past an hour. */
private fun clock(ms: Long): String {
    val s = (ms / 1000).coerceAtLeast(0)
    return if (s >= 3600) String.format(Locale.US, "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60)
    else String.format(Locale.US, "%d:%02d", s / 60, s % 60)
}

/** The Waveform page's Height: − and + through 25–400 %, each mode keeping its own. */
@Composable
private fun HeightStepper(height: Float, onHeight: (Float) -> Unit) {
    val palette = LocalPalette.current
    val steps = Settings.WAVEFORM_HEIGHTS
    val at = steps.indices.minBy { kotlin.math.abs(steps[it] - height) }
    Row(verticalAlignment = Alignment.CenterVertically) {
        NeuIconButton(
            onClick = { onHeight(steps[(at - 1).coerceAtLeast(0)]) },
            icon = NeuIcons.Minus,
            contentDescription = "Lower",
            size = 40.dp,
        )
        Text(
            "${(steps[at] * 100).toInt()}%",
            color = palette.text.toComposeColor(),
            fontSize = 12.sp,
            fontFamily = FontFamily.Monospace,
            fontWeight = FontWeight.Bold,
            textAlign = TextAlign.Center,
            modifier = Modifier.width(46.dp),
        )
        NeuIconButton(
            onClick = { onHeight(steps[(at + 1).coerceAtMost(steps.lastIndex)]) },
            icon = NeuIcons.Plus,
            contentDescription = "Taller",
            size = 40.dp,
        )
    }
}

