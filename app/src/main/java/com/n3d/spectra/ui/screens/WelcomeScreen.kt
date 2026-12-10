package com.n3d.spectra.ui.screens

import androidx.compose.animation.animateColorAsState
import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.n3d.spectra.settings.SettingsMode
import com.n3d.spectra.ui.neu.NeuButton
import com.n3d.spectra.ui.neu.NeuIconButton
import com.n3d.spectra.ui.neu.NeuIcons
import com.n3d.spectra.ui.neu.NeuWell
import com.n3d.spectra.ui.theme.LocalPalette
import com.n3d.spectra.ui.theme.Neumorph
import com.n3d.spectra.ui.theme.toComposeColor
import kotlinx.coroutines.launch

/**
 * The tour a fresh install opens on, as on the iPhone: what Spectra is, its eight views, where the sound comes
 * from, the controls worth knowing, whether Settings should be Simple or Advanced, and what happens to the
 * audio. Swiped, or stepped through with Continue; Settings › About shows it again. It asks for nothing itself:
 * the microphone prompt is Android's own, and comes when Spectra first listens.
 */
@Composable
fun WelcomeScreen(mode: SettingsMode, onMode: (SettingsMode) -> Unit, onFinish: () -> Unit) {
    val palette = LocalPalette.current
    val pages = WelcomePage.entries
    val pager = rememberPagerState { pages.size }
    val scope = rememberCoroutineScope()
    val last = pager.currentPage == pages.lastIndex

    Column(
        Modifier
            .fillMaxSize()
            .background(palette.bg.toComposeColor())
            .systemBarsPadding(),
    ) {
        Row(
            Modifier.fillMaxWidth().height(56.dp).padding(horizontal = 16.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            if (pager.currentPage > 0) {
                NeuIconButton(
                    onClick = { scope.launch { pager.animateScrollToPage(pager.currentPage - 1) } },
                    icon = NeuIcons.ArrowLeft,
                    contentDescription = "Back",
                    size = 42.dp,
                )
            }
            Spacer(Modifier.weight(1f))
            if (!last) NeuButton(onClick = onFinish, label = "Skip")
        }

        HorizontalPager(state = pager, modifier = Modifier.weight(1f)) { index ->
            PageBody(pages[index], mode, onMode)
        }

        Column(
            Modifier.fillMaxWidth().padding(horizontal = 28.dp, vertical = 12.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            if (last) {
                Text(
                    "Android asks for the microphone when Spectra first listens. You can change that any time " +
                        "in the phone's settings.",
                    color = palette.textFaint.toComposeColor(),
                    fontSize = 12.sp,
                    lineHeight = 16.sp,
                    textAlign = TextAlign.Center,
                )
                Spacer(Modifier.height(14.dp))
            }
            Dots(count = pages.size, current = pager.currentPage)
            Spacer(Modifier.height(16.dp))
            NeuButton(
                onClick = {
                    if (last) onFinish() else scope.launch { pager.animateScrollToPage(pager.currentPage + 1) }
                },
                label = if (last) "Get started" else "Continue",
                primary = true,
                modifier = Modifier.fillMaxWidth().widthIn(max = 520.dp),
            )
        }
    }
}

private enum class WelcomePage(
    val icon: ImageVector,
    val title: String,
    val subtitle: String,
    val rows: List<Pair<String, String>>,
) {
    HELLO(
        NeuIcons.Wave,
        "Welcome to Spectra",
        "See what you hear. Spectra draws sound as it happens — its frequencies, loudness, stereo image, " +
            "waveform, tempo and the parts of a song — measured properly and live, right on your phone.",
        emptyList(),
    ),
    VIEWS(
        NeuIcons.Views,
        "Eight views, one tap apart",
        "The chips under the graph switch between them.",
        listOf(
            "Spectrum and Spectrogram" to "The live spectrum with peak hold, and the same sound scrolling as colour.",
            "Bands, Loudness, Stereo" to "Band meters, loudness in LUFS with true peak, and the stereo image.",
            "Waveform and Oscilloscope" to "The waveform held still on a note, and a simulated tube oscilloscope.",
            "Stems" to "Vocals, synth, instruments, bass/808 and drums, split by a neural network on the phone.",
        ),
    ),
    INPUT(
        NeuIcons.Mic,
        "Choose what to listen to",
        "The row above Start picks the input.",
        listOf(
            "Microphone" to "Whatever the phone hears, live — in stereo too.",
            "Device audio" to "Other apps' sound, through screen capture. Apps that block capture send silence.",
            "Audio file" to "A song played through Spectra: the clean digital signal, with its tempo read ahead.",
        ),
    ),
    TIPS(
        NeuIcons.Tune,
        "Make it yours",
        "Spectra starts out with sensible settings, and every one of them can be changed.",
        listOf(
            "Settings" to "Looks, colours and how it moves, behind the sliders button at the top right.",
            "Double-tap to reset" to "Double-tap a slider to put it back to its default.",
            "Start fresh" to "The circular arrow clears peaks, loudness and history.",
            "Lock screen and overlay" to "The graph can follow you onto the lock screen and over other apps.",
        ),
    ),
    MODE(
        NeuIcons.Question,
        "Do you make or mix music?",
        "Settings can show a few choices in everyday words, or every number Spectra uses. You can switch at the " +
            "top of Settings any time.",
        emptyList(),
    ),
    PRIVACY(
        NeuIcons.Lock,
        "Private by design",
        "Spectra analyses sound the moment it arrives, keeps none of it, and never sends it anywhere.",
        listOf(
            "Nothing is recorded" to "The microphone is listened to, never saved, and let go when you stop.",
            "No accounts, no ads" to "Spectra only goes online to check for its own updates.",
            "Stems on the device" to "The neural network runs on your phone's own chip.",
        ),
    ),
}

@Composable
private fun PageBody(page: WelcomePage, mode: SettingsMode, onMode: (SettingsMode) -> Unit) {
    val palette = LocalPalette.current
    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
        Column(
            Modifier
                .widthIn(max = 520.dp)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 28.dp, vertical = 20.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            NeuWell(Modifier.size(84.dp), radius = Neumorph.RadiusLg) {
                Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                    Icon(
                        page.icon,
                        contentDescription = null,
                        tint = palette.accent.toComposeColor(),
                        modifier = Modifier.size(40.dp),
                    )
                }
            }
            Spacer(Modifier.height(24.dp))
            Text(
                page.title,
                color = palette.text.toComposeColor(),
                fontSize = 28.sp,
                lineHeight = 33.sp,
                fontWeight = FontWeight.Bold,
                textAlign = TextAlign.Center,
            )
            Spacer(Modifier.height(10.dp))
            Text(
                page.subtitle,
                color = palette.textDim.toComposeColor(),
                fontSize = 15.sp,
                lineHeight = 21.sp,
                textAlign = TextAlign.Center,
            )
            if (page.rows.isNotEmpty()) {
                Spacer(Modifier.height(28.dp))
                Column(verticalArrangement = Arrangement.spacedBy(18.dp)) {
                    page.rows.forEach { (title, text) -> FeatureRow(title, text) }
                }
            }
            if (page == WelcomePage.MODE) {
                Spacer(Modifier.height(28.dp))
                ModeCard(
                    on = mode == SettingsMode.SIMPLE,
                    title = "No, I just listen",
                    text = "Simple settings: how it looks, its colours and how it moves, in everyday words.",
                    onClick = { onMode(SettingsMode.SIMPLE) },
                )
                Spacer(Modifier.height(12.dp))
                ModeCard(
                    on = mode == SettingsMode.ADVANCED,
                    title = "Yes, I make or mix music",
                    text = "Advanced settings: the transform, window, meter speeds, bands, true peak and every range.",
                    onClick = { onMode(SettingsMode.ADVANCED) },
                )
            }
        }
    }
}

@Composable
private fun FeatureRow(title: String, text: String) {
    val palette = LocalPalette.current
    Row(verticalAlignment = Alignment.Top) {
        Box(
            Modifier
                .padding(top = 6.dp)
                .size(10.dp)
                .background(palette.accent2.toComposeColor(), CircleShape),
        )
        Spacer(Modifier.width(16.dp))
        Column {
            Text(title, color = palette.text.toComposeColor(), fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.height(2.dp))
            Text(text, color = palette.textDim.toComposeColor(), fontSize = 13.sp, lineHeight = 18.sp)
        }
    }
}

/** One answer to "Do you make or mix music?": tapping it sets Settings' mode at once. */
@Composable
private fun ModeCard(on: Boolean, title: String, text: String, onClick: () -> Unit) {
    val palette = LocalPalette.current
    val shape = RoundedCornerShape(18.dp)
    val border by animateColorAsState(if (on) palette.accent.toComposeColor() else Color.Transparent, label = "modeBorder")
    Row(
        Modifier
            .fillMaxWidth()
            .background(palette.surfaceHigh.toComposeColor(), shape)
            .border(2.dp, border, shape)
            .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null, onClick = onClick)
            .padding(16.dp),
        verticalAlignment = Alignment.Top,
    ) {
        Column(Modifier.weight(1f)) {
            Text(title, color = palette.text.toComposeColor(), fontSize = 16.sp, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.height(3.dp))
            Text(text, color = palette.textDim.toComposeColor(), fontSize = 13.sp, lineHeight = 18.sp)
        }
        Spacer(Modifier.width(12.dp))
        Box(
            Modifier
                .size(22.dp)
                .border(2.dp, (if (on) palette.accent else palette.textFaint).toComposeColor(), CircleShape)
                .padding(5.dp)
                .background(if (on) palette.accent.toComposeColor() else Color.Transparent, CircleShape),
        )
    }
}

@Composable
private fun Dots(count: Int, current: Int) {
    val palette = LocalPalette.current
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        repeat(count) { i ->
            Box(
                Modifier
                    .size(if (i == current) 9.dp else 7.dp)
                    .background(
                        (if (i == current) palette.accent else palette.textFaint).toComposeColor()
                            .copy(alpha = if (i == current) 1f else 0.5f),
                        CircleShape,
                    ),
            )
        }
    }
}
