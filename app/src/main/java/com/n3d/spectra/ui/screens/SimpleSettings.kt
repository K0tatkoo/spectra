package com.n3d.spectra.ui.screens

import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.n3d.spectra.settings.ColorMap
import com.n3d.spectra.settings.LaneHeights
import com.n3d.spectra.settings.LoudnessReference
import com.n3d.spectra.settings.Phosphor
import com.n3d.spectra.settings.Settings
import com.n3d.spectra.settings.SimpleDetail
import com.n3d.spectra.settings.SimpleMovement
import com.n3d.spectra.settings.SimpleSmoothness
import com.n3d.spectra.settings.SongStyle
import com.n3d.spectra.settings.SpectrumStyle
import com.n3d.spectra.settings.StemColors
import com.n3d.spectra.settings.ThemeMode
import com.n3d.spectra.ui.neu.NeuCard
import com.n3d.spectra.ui.neu.NeuPicker
import com.n3d.spectra.ui.neu.NeuSegmented
import com.n3d.spectra.ui.neu.NeuSwitch
import com.n3d.spectra.ui.neu.SectionTitle
import com.n3d.spectra.ui.neu.SettingRow
import com.n3d.spectra.ui.theme.LocalPalette
import com.n3d.spectra.ui.theme.toComposeColor
import kotlin.math.abs

/**
 * Settings in everyday words, for people who don't make music: the iPhone's Simple sections. Each choice sets
 * the numbers it stands for; when those were changed in Advanced and match none of the choices, the row reads
 * "Custom" until a choice is picked again.
 *
 * [songStyleShown]: the song style only matters to Spectra's own stem models, so it shows where they are.
 */
@Composable
internal fun SimpleSettings(s: Settings, edit: ((Settings) -> Settings) -> Unit, songStyleShown: Boolean) {
    SectionTitle("How it looks")
    NeuCard {
        Label("Style")
        NeuSegmented(
            options = SpectrumStyle.entries.toList(),
            selected = s.spectrumStyle,
            onSelect = { v -> edit { it.copy(spectrumStyle = v) } },
            modifier = Modifier.fillMaxWidth(),
            labelOf = { it.label },
        )
        Spacer(Modifier.height(12.dp))
        Label("Detail")
        ChoiceSegmented(SimpleDetail.entries, SimpleDetail.matching(s), { it.label }) { c -> edit { c.apply(it) } }
        Spacer(Modifier.height(12.dp))
        Label("Movement")
        ChoiceSegmented(SimpleMovement.entries, SimpleMovement.matching(s), { it.label }) { c -> edit { c.apply(it) } }
        SettingRow("Show recent peaks") {
            NeuSwitch(s.peakHold) { v -> edit { it.copy(peakHold = v) } }
        }
        SettingRow("Grid and numbers") {
            NeuSwitch(s.showGrid && s.showLabels) { v -> edit { it.copy(showGrid = v, showLabels = v) } }
        }
        Footnote(
            "More detail tells notes that are close together apart, but shows a change a moment later. " +
                "Movement is how quickly the picture follows the sound: Fast for drums, Smooth for an overall shape.",
        )
    }

    SectionTitle("Colours")
    NeuCard {
        Label("Appearance")
        NeuSegmented(
            options = ThemeMode.entries.toList(),
            selected = s.theme,
            onSelect = { v -> edit { it.copy(theme = v) } },
            modifier = Modifier.fillMaxWidth(),
            labelOf = { it.label },
        )
        Spacer(Modifier.height(10.dp))
        NeuPicker(
            options = ColorMap.entries.toList(),
            selected = s.colorMap,
            onSelect = { v -> edit { it.copy(colorMap = v) } },
            label = "Spectrogram",
            labelOf = { it.label },
            modifier = Modifier.fillMaxWidth(),
        )
        Spacer(Modifier.height(10.dp))
        NeuPicker(
            options = StemColors.entries.toList(),
            selected = s.stemColors,
            onSelect = { v -> edit { it.copy(stemColors = v) } },
            label = "Stems",
            labelOf = { it.label },
            modifier = Modifier.fillMaxWidth(),
        )
        Spacer(Modifier.height(10.dp))
        Label("Oscilloscope")
        NeuSegmented(
            options = Phosphor.entries.toList(),
            selected = s.oscPhosphor,
            onSelect = { v -> edit { it.copy(oscPhosphor = v) } },
            modifier = Modifier.fillMaxWidth(),
            labelOf = { it.label },
        )
    }

    SectionTitle("Stems")
    NeuCard {
        if (songStyleShown) {
            Label("What you listen to")
            NeuSegmented(
                options = SongStyle.entries.toList(),
                selected = s.songStyle,
                onSelect = { v -> edit { it.copy(songStyle = v) } },
                modifier = Modifier.fillMaxWidth(),
                labelOf = { it.label },
            )
            Spacer(Modifier.height(12.dp))
        }
        Label("Quiet parts")
        NeuSegmented(
            options = LaneHeights.entries.toList(),
            selected = s.laneHeights,
            onSelect = { v -> edit { it.copy(laneHeights = v) } },
            modifier = Modifier.fillMaxWidth(),
            labelOf = { it.simpleLabel },
        )
        Footnote(
            (if (songStyleShown) {
                "Spectra can't tell what kind of music is playing, so telling it helps it put synths, guitars " +
                    "and keys in the right lane. "
            } else "") +
                "Easier to see draws a quiet part taller than it really is, so it still shows next to a loud " +
                "bass; True to life draws every part as loud as it is.",
        )
    }

    SectionTitle("Loudness")
    NeuCard {
        ChoicePicker(
            "Compare with",
            LoudnessReference.entries,
            LoudnessReference.matching(s),
            { it.label },
        ) { c -> edit { it.copy(loudnessTargetLufs = c.lufs) } }
        Footnote(
            "The Loudness page shows how far the sound is from the level where it will be played: " +
                "Spotify, YouTube and Tidal turn every song to ${lufs(LoudnessReference.STREAMING)} LUFS, " +
                "Apple Music ${lufs(LoudnessReference.APPLE)}.",
        )
    }

    SectionTitle("Battery")
    NeuCard {
        Label("Animation")
        ChoiceSegmented(SimpleSmoothness.entries, SimpleSmoothness.matching(s), { it.label }) { c ->
            edit { it.copy(uiFps = c.fps) }
        }
        Footnote(
            "Battery saver redraws half as often; what is measured stays the same. Every number Spectra uses, " +
                "from the transform to the meters, is under Advanced at the top, and what you change there still " +
                "applies here.",
        )
    }
}

/** A segmented row over Simple's choices, with a "Custom" segment only while the numbers match none of them. */
@Composable
private fun <C : Any> ChoiceSegmented(
    choices: List<C>,
    current: C?,
    labelOf: (C) -> String,
    onPick: (C) -> Unit,
) {
    val options: List<C?> = if (current == null) choices + listOf(null) else choices
    NeuSegmented(
        options = options,
        selected = current,
        onSelect = { v -> if (v != null) onPick(v) },
        modifier = Modifier.fillMaxWidth(),
        labelOf = { it?.let(labelOf) ?: "Custom" },
    )
}

/** The same as a dropdown, for choices whose names are too long to segment. */
@Composable
private fun <C : Any> ChoicePicker(
    title: String,
    choices: List<C>,
    current: C?,
    labelOf: (C) -> String,
    onPick: (C) -> Unit,
) {
    val options: List<C?> = if (current == null) listOf<C?>(null) + choices else choices
    NeuPicker(
        options = options,
        selected = current,
        onSelect = { v -> if (v != null) onPick(v) },
        label = title,
        labelOf = { it?.let(labelOf) ?: "Custom" },
        modifier = Modifier.fillMaxWidth(),
    )
}

@Composable
private fun Label(text: String) {
    val palette = LocalPalette.current
    Text(text, color = palette.textDim.toComposeColor(), fontSize = 12.sp)
    Spacer(Modifier.height(6.dp))
}

@Composable
private fun Footnote(text: String) {
    val palette = LocalPalette.current
    Spacer(Modifier.height(8.dp))
    Text(text, color = palette.textFaint.toComposeColor(), fontSize = 11.sp, lineHeight = 15.sp)
}

/** A target written with a real minus sign: −14. */
private fun lufs(r: LoudnessReference): String = "−" + abs(r.lufs).toInt()
