package com.n3d.spectra.ui.screens

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.State
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.n3d.spectra.audio.FilePlayer
import com.n3d.spectra.audio.TempoHub
import com.n3d.spectra.audio.beatIndexAtOrBefore
import com.n3d.spectra.audio.bpmAt
import com.n3d.spectra.dsp.tempo.Tempo
import com.n3d.spectra.settings.SourceKind
import com.n3d.spectra.ui.neu.NeuCard
import com.n3d.spectra.ui.neu.NeuIconButton
import com.n3d.spectra.ui.neu.NeuIcons
import com.n3d.spectra.ui.neu.SectionTitle
import com.n3d.spectra.ui.neu.neuRaised
import com.n3d.spectra.ui.theme.LocalPalette
import com.n3d.spectra.ui.theme.Neumorph
import com.n3d.spectra.ui.theme.toComposeColor
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

enum class TempoStatus { STOPPED, LISTENING, NO_BEAT, WEAK, STEADY }

/**
 * The tempo as the UI shows it at one moment (TempoNow on the iPhone): the number in the DJ count (or the other
 * one, if swapped), the other count, how sure, how bright the beat light is right now, and where the beat
 * heard now falls in its bar.
 */
data class TempoNow(
    val status: TempoStatus = TempoStatus.STOPPED,
    val bpm: Double = 0.0,
    val other: Double = 0.0,
    /** 1 on a beat, fading to 0 over the next tenth of a second. */
    val flash: Double = 0.0,
    /** The whole song has been read (a file). */
    val fromSong: Boolean = false,
    /** What a swap to the other count is kept against: the song's tempo, or the live reading's. */
    val swapKey: Double = 0.0,
    val perBar: Int? = null,
    val barPos: Int? = null,
    /** A file: the time into it heard now, for setting the 1. */
    val songTime: Double? = null,
) {
    val hasBeat: Boolean get() = status == TempoStatus.STEADY || status == TempoStatus.WEAK

    companion object {
        fun read(running: Boolean, source: SourceKind, frozen: Boolean, swapped: (Double) -> Boolean): TempoNow {
            if (!running) return TempoNow()
            val r = TempoHub.reading()
            var t = TempoNow(status = TempoStatus.LISTENING)
            val song = r.song
            if (source == SourceKind.FILE && song != null) {
                val player = FilePlayer.state.value
                val heard = player.heardSeconds()
                val e = song.tempo
                val bpm = song.bpmAt(heard)
                var flash = 0.0
                var perBar: Int? = null
                var barPos: Int? = null
                var songTime: Double? = null
                if (e.steady && player.playing && !frozen) {
                    song.beatIndexAtOrBefore(heard)?.let { flash = exp(-(heard - song.beatSeconds[it]) / 0.1) }
                }
                val bars = r.songBars
                val index = song.beatIndexAtOrBefore(heard)
                if (e.steady && bars != null && index != null) {
                    perBar = bars.perBar
                    barPos = bars.position(index)
                    songTime = heard
                }
                t = TempoNow(
                    status = if (!e.steady) TempoStatus.NO_BEAT else if (e.confident) TempoStatus.STEADY else TempoStatus.WEAK,
                    bpm = bpm, other = e.other * bpm / e.bpm, flash = flash, fromSong = true, swapKey = e.bpm,
                    perBar = perBar, barPos = barPos, songTime = songTime,
                )
            } else {
                val e = r.estimate
                if (e != null) {
                    var flash = 0.0
                    var perBar: Int? = null
                    var barPos: Int? = null
                    val at = r.beatAt
                    val p = r.period
                    if (e.steady && !frozen && at != null && p != null && p > 0) {
                        val now = TempoHub.uptime()
                        val last = at + floor((now - at) / p) * p
                        flash = exp(-(now - last) / 0.1)
                        val m = r.barPerBar
                        val ref = r.barRefUptime
                        val pos = r.barRefPos
                        if (m != null && ref != null && pos != null) {
                            val k = floor((now - ref) / p + 1e-6).toInt()
                            perBar = m
                            barPos = ((pos + k) % m + m) % m
                        }
                    }
                    t = TempoNow(
                        status = if (!e.steady) TempoStatus.NO_BEAT else if (e.confident) TempoStatus.STEADY else TempoStatus.WEAK,
                        bpm = e.bpm, other = e.other, flash = flash, swapKey = e.bpm, perBar = perBar, barPos = barPos,
                    )
                }
            }
            if (t.hasBeat && swapped(t.swapKey)) t = t.copy(bpm = t.other, other = t.bpm)
            return t
        }
    }
}

/** A state that changes every display frame while it is composed: what the beat light animates on. */
@Composable
fun rememberFrameClock(): State<Long> = produceState(0L) {
    while (true) withFrameNanos { value = it }
}

/**
 * The header's tempo: a light that flashes on the beat and the BPM, with the other count small under it.
 * Tapping it opens the tempo panel. Nothing while nothing is playing.
 */
@Composable
fun TempoBadge(running: Boolean, source: SourceKind, frozen: Boolean, swapped: (Double) -> Boolean, onOpen: () -> Unit) {
    if (!running) return
    val palette = LocalPalette.current
    val frame by rememberFrameClock()
    @Suppress("UNUSED_EXPRESSION") frame
    val t = TempoNow.read(running, source, frozen, swapped)
    Row(
        Modifier
            .neuRaised(Neumorph.RadiusPill, 3.dp)
            .clickable(remember { MutableInteractionSource() }, null, onClick = onOpen)
            .padding(horizontal = 12.dp, vertical = 7.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        BeatLight(t, 9.dp)
        Spacer(Modifier.width(7.dp))
        when (t.status) {
            TempoStatus.STEADY, TempoStatus.WEAK -> Column(horizontalAlignment = Alignment.End) {
                Row(verticalAlignment = Alignment.Bottom) {
                    Text(
                        String.format(Locale.US, "%.1f", t.bpm),
                        color = palette.text.toComposeColor().copy(alpha = if (t.status == TempoStatus.WEAK) 0.6f else 1f),
                        fontSize = 14.sp,
                        fontWeight = FontWeight.SemiBold,
                        fontFamily = FontFamily.Monospace,
                    )
                    Spacer(Modifier.width(3.dp))
                    Text("BPM", color = palette.textDim.toComposeColor(), fontSize = 9.sp, fontWeight = FontWeight.SemiBold)
                }
                if (abs(t.other - t.bpm) > 1) {
                    Text(
                        String.format(Locale.US, "%.0f", t.other),
                        color = palette.textFaint.toComposeColor(),
                        fontSize = 9.sp,
                        fontFamily = FontFamily.Monospace,
                    )
                }
            }
            TempoStatus.NO_BEAT -> Text("no beat", color = palette.textDim.toComposeColor(), fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
            else -> Text("– BPM", color = palette.textDim.toComposeColor(), fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
        }
    }
}

@Composable
private fun BeatLight(t: TempoNow, size: androidx.compose.ui.unit.Dp) {
    val palette = LocalPalette.current
    val alpha = if (t.hasBeat) 0.25f + 0.75f * t.flash.toFloat() else 0.15f
    Box(
        Modifier
            .size(size)
            .scale(1f + 0.35f * t.flash.toFloat())
            .background(palette.accent.toComposeColor().copy(alpha = alpha), CircleShape),
    )
}

/**
 * The tempo panel: the number, how sure, the beats of the bar, the other count (and a button to show that one
 * instead), and the tempo over time — the whole song for a file, the last five minutes live.
 */
@Composable
fun TempoScreen(
    running: Boolean,
    source: SourceKind,
    frozen: Boolean,
    swapped: (Double) -> Boolean,
    onSwap: (Double) -> Unit,
    onBack: () -> Unit,
) {
    val palette = LocalPalette.current
    val frame by rememberFrameClock()
    @Suppress("UNUSED_EXPRESSION") frame
    val t = TempoNow.read(running, source, frozen, swapped)
    Column(
        Modifier
            .fillMaxSize()
            .background(palette.bg.toComposeColor())
            .systemBarsPadding(),
    ) {
        Row(
            Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            NeuIconButton(onClick = onBack, icon = NeuIcons.ArrowLeft, contentDescription = "Back", size = 42.dp)
            Text("  Tempo", color = palette.text.toComposeColor(), fontSize = 20.sp, fontWeight = FontWeight.Bold)
        }
        Column(
            Modifier
                .fillMaxWidth()
                .weight(1f)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp),
        ) {
            NeuCard {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    BeatLight(t, 18.dp)
                    Spacer(Modifier.width(16.dp))
                    Column {
                        when (t.status) {
                            TempoStatus.STEADY, TempoStatus.WEAK -> {
                                Row(verticalAlignment = Alignment.Bottom) {
                                    Text(
                                        String.format(Locale.US, "%.1f", t.bpm),
                                        color = palette.text.toComposeColor(),
                                        fontSize = 44.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        fontFamily = FontFamily.Monospace,
                                    )
                                    Spacer(Modifier.width(4.dp))
                                    Text("BPM", color = palette.textDim.toComposeColor(), fontSize = 16.sp,
                                        fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(bottom = 8.dp))
                                }
                                Text(
                                    if (t.status == TempoStatus.STEADY) "Steady beat" else "Weak beat: a rough reading",
                                    color = palette.textDim.toComposeColor(), fontSize = 13.sp,
                                )
                            }
                            TempoStatus.NO_BEAT -> {
                                Text("No steady beat", color = palette.text.toComposeColor(), fontSize = 22.sp, fontWeight = FontWeight.SemiBold)
                                Text("Speech, free tempo or a held sound", color = palette.textDim.toComposeColor(), fontSize = 13.sp)
                            }
                            else -> {
                                Text(
                                    if (running) "Listening…" else "Not listening",
                                    color = palette.text.toComposeColor(), fontSize = 22.sp, fontWeight = FontWeight.SemiBold,
                                )
                                Text(
                                    if (running) "The tempo shows after about four seconds of music" else "Press Start to find the tempo",
                                    color = palette.textDim.toComposeColor(), fontSize = 13.sp,
                                )
                            }
                        }
                    }
                }
                BarRow(t)
                if (t.hasBeat && abs(t.other - t.bpm) > 1) {
                    Spacer(Modifier.height(12.dp))
                    Row(
                        Modifier
                            .fillMaxWidth()
                            .clickable(remember { MutableInteractionSource() }, null) { onSwap(t.swapKey) }
                            .padding(vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text("Counted the other way", color = palette.accent.toComposeColor(), fontSize = 14.sp,
                            fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                        Text(String.format(Locale.US, "%.1f BPM", t.other), color = palette.textDim.toComposeColor(),
                            fontSize = 14.sp, fontFamily = FontFamily.Monospace)
                    }
                }
            }

            SectionTitle(if (source == SourceKind.FILE) "Tempo over the song" else "Tempo, last five minutes")
            NeuCard {
                TempoGraph(source, swapped, Modifier.fillMaxWidth().height(220.dp))
            }
            Spacer(Modifier.height(8.dp))
            val count = "Spectra counts the way DJs do: drum & bass 174, dubstep 140, hip-hop 90."
            Text(
                when {
                    source != SourceKind.FILE -> "$count A new song's tempo takes over within about eight seconds."
                    t.fromSong -> "$count The whole song has been read, so the beat light is exact."
                    else -> "$count Reading the whole song; until then this is the live reading."
                },
                color = palette.textFaint.toComposeColor(),
                fontSize = 11.sp,
                lineHeight = 15.sp,
                modifier = Modifier.padding(horizontal = 4.dp),
            )
            Spacer(Modifier.height(24.dp))
        }
    }
}

/** A box per beat of the bar, the beat heard now lit. Tapping it on the 1 sets the 1 there. */
@Composable
private fun BarRow(t: TempoNow) {
    val palette = LocalPalette.current
    val m = t.perBar
    if (m != null) {
        Spacer(Modifier.height(14.dp))
        Column(
            Modifier.clickable(remember { MutableInteractionSource() }, null) {
                val s = t.songTime
                if (s != null) TempoHub.setSongOne(s) else TempoHub.setLiveOne(TempoHub.uptime())
            },
        ) {
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                for (k in 0 until m) {
                    val on = t.barPos == k
                    Box(
                        Modifier
                            .width(48.dp)
                            .height(24.dp)
                            .background(
                                palette.accent.toComposeColor().copy(
                                    alpha = if (on) 0.35f + 0.65f * max(t.flash, 0.4).toFloat() else 0.15f,
                                ),
                                RoundedCornerShape(5.dp),
                            ),
                        contentAlignment = Alignment.BottomStart,
                    ) {
                        Text(
                            "${k + 1}",
                            color = if (on) Color.White else palette.textDim.toComposeColor(),
                            fontSize = 10.sp,
                            fontWeight = FontWeight.SemiBold,
                            modifier = Modifier.padding(start = 5.dp, bottom = 2.dp),
                        )
                    }
                }
            }
            Spacer(Modifier.height(4.dp))
            Text("$m beats a bar · tap on the 1 to set it", color = palette.textDim.toComposeColor(), fontSize = 12.sp)
        }
    } else if (t.hasBeat) {
        Spacer(Modifier.height(10.dp))
        Text("Finding the bars…", color = palette.textDim.toComposeColor(), fontSize = 12.sp)
    }
}

/** Tempo over time: the song's curve with the playhead, or the live history; broken where no steady beat. */
@Composable
private fun TempoGraph(source: SourceKind, swapped: (Double) -> Boolean, modifier: Modifier) {
    val palette = LocalPalette.current
    val measurer = rememberTextMeasurer()
    val frame by rememberFrameClock()
    val label = TextStyle(color = palette.textDim.toComposeColor(), fontSize = 10.sp, fontFamily = FontFamily.Monospace)
    val accent = palette.accent.toComposeColor()
    val grid = palette.textFaint.toComposeColor().copy(alpha = 0.3f)
    val head = palette.text.toComposeColor().copy(alpha = 0.6f)
    Canvas(modifier) {
        @Suppress("UNUSED_EXPRESSION") frame
        val r = TempoHub.reading()
        var xs = DoubleArray(0)
        var ys = DoubleArray(0)
        var gaps = BooleanArray(0)
        var xMax = 0.0
        var playhead: Double? = null
        var flip = 1.0
        fun centred(text: String) {
            val m = measurer.measure(text, label)
            drawText(m, topLeft = Offset((size.width - m.size.width) / 2, (size.height - m.size.height) / 2))
        }
        val song = r.song
        if (source == SourceKind.FILE && song == null) {
            centred("Reading the whole song…")
            return@Canvas
        }
        if (source == SourceKind.FILE && song != null) {
            val player = FilePlayer.state.value
            xs = song.curveSeconds
            ys = song.curveBpm
            gaps = BooleanArray(xs.size) { song.curveConfidence[it] < Tempo.NO_BEAT_CONFIDENCE }
            xMax = max((player.song?.durationMs ?: 0L) / 1000.0, xs.lastOrNull() ?: 1.0)
            playhead = player.heardSeconds()
            if (swapped(song.tempo.bpm)) flip = song.tempo.other / song.tempo.bpm
        } else if (r.history.isNotEmpty()) {
            val end = r.history.last().seconds
            xs = DoubleArray(r.history.size) { r.history[it].seconds - (end - TempoHub.HISTORY_SECONDS) }
            ys = DoubleArray(r.history.size) { r.history[it].bpm }
            gaps = BooleanArray(r.history.size) { !r.history[it].steady }
            xMax = TempoHub.HISTORY_SECONDS
            r.estimate?.let { e -> if (swapped(e.bpm)) flip = e.other / e.bpm }
        }
        ys = DoubleArray(ys.size) { ys[it] * flip }
        val good = ys.filterIndexed { i, _ -> !gaps[i] }
        if (xs.isEmpty() || good.isEmpty()) {
            centred("The tempo will draw here")
            return@Canvas
        }
        // A range at least ±4 BPM around what was heard, on whole numbers.
        val lo0 = good.min()
        val hi0 = good.max()
        val mid = (lo0 + hi0) / 2
        val half = max(4.0, (hi0 - lo0) / 2 * 1.2)
        val lo = floor(mid - half)
        val hi = ceil(mid + half)
        val left = 40.dp.toPx()
        val plotTop = 6.dp.toPx()
        val plotBottom = size.height - 22.dp.toPx()
        val plotRight = size.width - 4.dp.toPx()
        fun px(x: Double) = (left + (x / max(xMax, 1.0)) * (plotRight - left)).toFloat()
        fun py(y: Double) = (plotBottom - (y - lo) / max(hi - lo, 1e-9) * (plotBottom - plotTop)).toFloat()
        for (k in 0..2) {
            val v = lo + (hi - lo) * k / 2
            drawLine(grid, Offset(left, py(v)), Offset(plotRight, py(v)), strokeWidth = 1f)
            val m = measurer.measure(String.format(Locale.US, "%.0f", v), label)
            drawText(m, topLeft = Offset(left - 6.dp.toPx() - m.size.width, py(v) - m.size.height / 2))
        }
        val startLabel = measurer.measure(if (source == SourceKind.FILE) "0:00" else "−5 min", label)
        drawText(startLabel, topLeft = Offset(left, size.height - startLabel.size.height))
        val endText = if (source == SourceKind.FILE) clockText(xMax) else "now"
        val endLabel = measurer.measure(endText, label)
        drawText(endLabel, topLeft = Offset(plotRight - endLabel.size.width, size.height - endLabel.size.height))
        val path = Path()
        var pen = false
        for (i in xs.indices) {
            if (gaps[i]) {
                pen = false
                continue
            }
            val x = px(xs[i])
            val y = py(min(max(ys[i], lo), hi))
            if (pen) path.lineTo(x, y) else path.moveTo(x, y)
            pen = true
        }
        drawPath(path, accent, style = Stroke(width = 2.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round))
        playhead?.let { ph -> drawLine(head, Offset(px(ph), plotTop), Offset(px(ph), plotBottom), strokeWidth = 1.dp.toPx()) }
    }
}

private fun clockText(s: Double): String {
    val v = if (s.isFinite()) s.toInt() else 0
    return String.format(Locale.US, "%d:%02d", v / 60, v % 60)
}
