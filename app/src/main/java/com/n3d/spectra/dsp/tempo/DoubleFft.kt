package com.n3d.spectra.dsp.tempo

import kotlin.math.cos
import kotlin.math.sin

/**
 * A double-precision in-place radix-2 complex FFT: forward (e^-j), unscaled, the
 * same convention as [com.n3d.spectra.dsp.Fft]. The tempo maths runs in double
 * like the numpy reference. One instance is bound to one size; not thread safe.
 */
internal class DoubleFft(val size: Int) {
    private val levels = Integer.numberOfTrailingZeros(size)
    private val cosTable = DoubleArray(size / 2)
    private val sinTable = DoubleArray(size / 2)
    private val reverse = IntArray(size)

    init {
        require(size >= 2 && (size and (size - 1)) == 0) { "FFT size must be a power of two, was $size" }
        for (i in 0 until size / 2) {
            val angle = 2.0 * Math.PI * i / size
            cosTable[i] = cos(angle)
            sinTable[i] = sin(angle)
        }
        for (i in 0 until size) reverse[i] = Integer.reverse(i) ushr (32 - levels)
    }

    fun transform(re: DoubleArray, im: DoubleArray) {
        for (i in 0 until size) {
            val j = reverse[i]
            if (j > i) {
                var t = re[i]; re[i] = re[j]; re[j] = t
                t = im[i]; im[i] = im[j]; im[j] = t
            }
        }
        var half = 1
        while (half < size) {
            val step = size / (half * 2)
            var i = 0
            while (i < size) {
                var j = i
                var k = 0
                while (j < i + half) {
                    val l = j + half
                    val c = cosTable[k]
                    val s = sinTable[k]
                    val tre = re[l] * c + im[l] * s
                    val tim = -re[l] * s + im[l] * c
                    re[l] = re[j] - tre
                    im[l] = im[j] - tim
                    re[j] += tre
                    im[j] += tim
                    j++
                    k += step
                }
                i += half * 2
            }
            half *= 2
        }
    }
}
