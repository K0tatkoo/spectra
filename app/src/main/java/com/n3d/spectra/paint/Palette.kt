package com.n3d.spectra.paint

import com.n3d.spectra.settings.ColorMap
import com.n3d.spectra.settings.StemColors

/**
 * The Nebula 3D design tokens, as plain ints.
 *
 * These are the same values as `public/css/style.css` on n3d-store.com, kept
 * here rather than read from resources because the same numbers have to be
 * available to Compose, to a software Canvas rendering a notification bitmap,
 * and to an overlay View — three places with three different ways of resolving
 * a theme. One list of numbers, three consumers.
 *
 * The rule the whole look depends on: a control is the same colour as the
 * surface behind it, and only two shadows separate them — a dark one away from
 * the light and a light one facing it, with the light fixed at the top-left.
 *
 * The channel arithmetic is written out rather than taken from
 * `android.graphics.Color` so this file compiles on a plain JVM too: Spectra for
 * Windows draws the same graphs with Java2D and has to be the same colours, and
 * a second copy of these numbers is exactly how two products stop matching.
 */
class Palette(
    val isDark: Boolean,
    val bg: Int,
    val bgDeep: Int,
    val dark: Int,
    val light: Int,
    val line: Int,
    val text: Int,
    val textDim: Int,
    val textFaint: Int,
    val accent: Int,
    val accent2: Int,
    /**
     * Every filled control — a primary button, a slider's travelled part, a
     * progress bar, and on Windows the selected tab and a switch that is on —
     * is this ONE flat violet, never a gradient. It is the sites'
     * `--accent-fill` (owner's call for the sites on 2026-09-28, for Spectra on
     * 2026-10-06): the deep end of the violet ramp the fills used to blend
     * along. White on it clears 5.4:1 dark and 7.2:1 light. The graphs keep
     * their colour fades and use it as their deepest violet.
     */
    val accentFill: Int,
    val good: Int,
    val warn: Int,
    val bad: Int,
) {
    /**
     * Top-left end of the raised-surface gradient: 88 % bg, 12 % light. This
     * one stays: it is the store's `--surface`, a sheen on the neutral
     * surface rather than a coloured fill.
     */
    val surfaceHigh: Int = mix(bg, light, 0.12f)
    /** Bottom-right end. Without this a large card reads as a flat slab. */
    val surfaceLow: Int = mix(bg, dark, 0.12f)

    fun colorMap(map: ColorMap): IntArray = when (map) {
        ColorMap.NEBULA -> nebulaLut
        ColorMap.MAGMA -> magmaLut
        ColorMap.VIRIDIS -> viridisLut
        ColorMap.ICE -> iceLut
        ColorMap.MONO -> monoLut
        ColorMap.INFERNO -> infernoLut
        ColorMap.TURBO -> turboLut
        ColorMap.HEAT -> heatLut
        ColorMap.CLASSIC -> classicLut
        ColorMap.PHOSPHOR -> phosphorLut
    }

    /**
     * A Stems lane's colour: [slot] is the Stem's position in Stem.kt (drums, bass, vocals, other, synth).
     * Spectra's own preset is the palette's tokens; the others were picked to clear 4.5:1 against [bg], as the
     * lane's name is written in it. The same numbers as Palette.swift.
     */
    fun stemColor(slot: Int, preset: StemColors): Int {
        val i = slot.coerceIn(0, 4)
        return when (preset) {
            StemColors.SPECTRA -> intArrayOf(good, warn, accent2, accent, if (isDark) 0xFFFF7AC8.toInt() else 0xFFB32A73.toInt())[i]
            StemColors.NEON -> (if (isDark) longArrayOf(0xFFB6FF3B, 0xFFFF8A3D, 0xFFFF5CD6, 0xFF7DA8FF, 0xFF3CF0FF)
                else longArrayOf(0xFF487300, 0xFFAD4500, 0xFFC20091, 0xFF0356FF, 0xFF007079))[i].toInt()
            StemColors.STUDIO -> (if (isDark) longArrayOf(0xFFFF6B5E, 0xFFB48CFF, 0xFFFFD23F, 0xFF4FC3F7, 0xFF5EEA9B)
                else longArrayOf(0xFFCE1100, 0xFF7830FF, 0xFF816300, 0xFF076E9C, 0xFF0F773C))[i].toInt()
            StemColors.OCEAN -> (if (isDark) longArrayOf(0xFF5EF2C0, 0xFF4DA3FF, 0xFFC9F6FF, 0xFF8C9EFF, 0xFFC08CFF)
                else longArrayOf(0xFF097551, 0xFF0063CC, 0xFF007087, 0xFF3051FF, 0xFF8826FF))[i].toInt()
            StemColors.MONO -> text
        }
    }

    private val nebulaLut by lazy {
        // Deliberately starts at the well colour, so quiet passages read as an
        // empty well rather than as a black rectangle pasted into the UI.
        ramp(bgDeep, 0x2A1B4D, 0x6A45FF, 0x9B7CFF, 0x34E3FF, 0xEAF6FF)
    }
    private val magmaLut by lazy { ramp(bgDeep, 0x1C1044, 0x711F81, 0xB63679, 0xF1605D, 0xFEC287, 0xFCFDBF) }
    private val viridisLut by lazy { ramp(bgDeep, 0x440154, 0x3B528B, 0x21918C, 0x5EC962, 0xFDE725) }
    private val iceLut by lazy { ramp(bgDeep, 0x06172B, 0x0B4F8A, 0x1BA9D8, 0x8BE9FD, 0xFFFFFF) }
    private val monoLut by lazy { ramp(bgDeep, if (isDark) 0xFFFFFF else 0x000000) }
    // Each also starts at the well colour (the same anchors as Palette.swift).
    private val infernoLut by lazy {
        ramp(bgDeep, 0x1B0C41, 0x4A0C6B, 0x781C6D, 0xA52C60, 0xCF4446, 0xED6925, 0xFB9B06, 0xF7D13D, 0xFCFFA4)
    }
    private val turboLut by lazy {
        ramp(bgDeep, 0x30123B, 0x4662D7, 0x36AAF9, 0x1AE4B6, 0x72FE5E, 0xC8EF34, 0xFABA39, 0xF66B19, 0xCA2A04)
    }
    private val heatLut by lazy { ramp(bgDeep, 0x3A0303, 0x8A0A00, 0xD42A00, 0xFF7A00, 0xFFC93C, 0xFFFFFF) }
    private val classicLut by lazy {
        ramp(bgDeep, 0x10104A, 0x3A0CA3, 0x9B1B8A, 0xE0293A, 0xF98E09, 0xFCE205, 0xFFFFFF)
    }
    private val phosphorLut by lazy { ramp(bgDeep, 0x062B12, 0x0E6B2E, 0x22C55E, 0x86EFAC, 0xF0FFF4) }

    companion object {
        val DARK = Palette(
            isDark = true,
            bg = 0xFF22252C.toInt(),
            bgDeep = 0xFF1B1E24.toInt(),
            dark = 0xFF171920.toInt(),
            light = 0xFF2D313A.toInt(),
            line = 0xFF33373F.toInt(),
            text = 0xFFEEF1F7.toInt(),
            textDim = 0xFFA3ABBD.toInt(),
            textFaint = 0xFF737B8C.toInt(),
            accent = 0xFF9B7CFF.toInt(),
            accent2 = 0xFF34E3FF.toInt(),
            accentFill = 0xFF6A45FF.toInt(),
            good = 0xFF4ADE80.toInt(),
            warn = 0xFFF5C451.toInt(),
            bad = 0xFFFF6B6B.toInt(),
        )

        val LIGHT = Palette(
            isDark = false,
            bg = 0xFFE7EAF1.toInt(),
            bgDeep = 0xFFDDE1EA.toInt(),
            dark = 0xFFC1C6D1.toInt(),
            light = 0xFFFFFFFF.toInt(),
            line = 0xFFD2D7E1.toInt(),
            text = 0xFF1C2029.toInt(),
            textDim = 0xFF545C6C.toInt(),
            textFaint = 0xFF7B8394.toInt(),
            accent = 0xFF5F43E8.toInt(),
            accent2 = 0xFF0A9FBD.toInt(),
            accentFill = 0xFF5734DB.toInt(),
            good = 0xFF17914D.toInt(),
            warn = 0xFFA06F04.toInt(),
            bad = 0xFFCF3535.toInt(),
        )

        fun of(dark: Boolean) = if (dark) DARK else LIGHT

        fun alpha(c: Int): Int = c ushr 24 and 0xFF
        fun red(c: Int): Int = c ushr 16 and 0xFF
        fun green(c: Int): Int = c ushr 8 and 0xFF
        fun blue(c: Int): Int = c and 0xFF

        fun argb(a: Int, r: Int, g: Int, b: Int): Int =
            (a and 0xFF shl 24) or (r and 0xFF shl 16) or (g and 0xFF shl 8) or (b and 0xFF)

        fun mix(a: Int, b: Int, t: Float): Int {
            val inv = 1f - t
            return argb(
                (alpha(a) * inv + alpha(b) * t).toInt(),
                (red(a) * inv + red(b) * t).toInt(),
                (green(a) * inv + green(b) * t).toInt(),
                (blue(a) * inv + blue(b) * t).toInt(),
            )
        }

        fun withAlpha(color: Int, alpha: Float): Int =
            argb((alpha.coerceIn(0f, 1f) * 255).toInt(), red(color), green(color), blue(color))

        /**
         * Builds a 256-entry lookup by walking evenly through the given anchor
         * colours. A LUT rather than a per-pixel interpolation because the
         * spectrogram blits 256 rows every frame on up to four surfaces.
         */
        private fun ramp(vararg anchorsRgb: Int): IntArray {
            val anchors = anchorsRgb.map { if (it ushr 24 == 0) it or 0xFF000000.toInt() else it }
            val out = IntArray(256)
            val segments = anchors.size - 1
            for (i in 0 until 256) {
                val pos = i / 255f * segments
                val seg = pos.toInt().coerceAtMost(segments - 1)
                out[i] = mix(anchors[seg], anchors[seg + 1], pos - seg)
            }
            return out
        }
    }
}
