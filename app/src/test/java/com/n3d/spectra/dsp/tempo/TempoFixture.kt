package com.n3d.spectra.dsp.tempo

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

/**
 * Reads the tempo fixture the Swift tests use (ios/SpectraCore/Tests/SpectraCoreTests/Fixtures/tempo.json + .bin,
 * written by tools/tempo/fixtures.py from the numpy reference): `.json` holds the
 * metadata and an index of arrays, `.bin` the arrays little-endian, back to back.
 * The file is read from the iOS test folder, not copied.
 */
class TempoFixture private constructor(
    private val meta: Map<String, Double>,
    private val index: Map<String, Triple<String, Int, Int>>,
    private val bin: ByteBuffer,
) {
    fun int(key: String): Int = meta.getValue(key).toInt()
    fun double(key: String): Double = meta.getValue(key)

    fun f32(key: String): FloatArray = entry(key, "f32").let { (off, n) -> FloatArray(n) { bin.getFloat(off + 4 * it) } }
    fun f64(key: String): DoubleArray = entry(key, "f64").let { (off, n) -> DoubleArray(n) { bin.getDouble(off + 8 * it) } }
    fun i32(key: String): IntArray = entry(key, "i32").let { (off, n) -> IntArray(n) { bin.getInt(off + 4 * it) } }

    private fun entry(key: String, type: String): Pair<Int, Int> {
        val (t, off, n) = index[key] ?: error("tempo fixture has no array '$key'")
        check(t == type) { "$key is $t, not $type" }
        return off to n
    }

    companion object {
        private fun fixturesDir(): File {
            var d: File? = File("").absoluteFile
            while (d != null) {
                val f = File(d, "ios/SpectraCore/Tests/SpectraCoreTests/Fixtures")
                if (File(f, "tempo.json").isFile) return f
                d = d.parentFile
            }
            error("ios/SpectraCore/Tests/SpectraCoreTests/Fixtures/tempo.json not found above ${File("").absolutePath}")
        }

        fun load(): TempoFixture {
            val dir = fixturesDir()
            val json = File(dir, "tempo.json").readText()
            val bin = ByteBuffer.wrap(File(dir, "tempo.bin").readBytes()).order(ByteOrder.LITTLE_ENDIAN)
            val split = json.indexOf("\"meta\"")
            val arraysText = json.substring(0, split)
            val metaText = json.substring(split)
            val index = HashMap<String, Triple<String, Int, Int>>()
            Regex("\"(\\w+)\":\\s*\\{\\s*\"count\":\\s*(\\d+),\\s*\"offset\":\\s*(\\d+),\\s*\"type\":\\s*\"(\\w+)\"\\s*\\}")
                .findAll(arraysText).forEach { m ->
                    index[m.groupValues[1]] = Triple(m.groupValues[4], m.groupValues[3].toInt(), m.groupValues[2].toInt())
                }
            val meta = HashMap<String, Double>()
            Regex("\"(\\w+)\":\\s*(-?[0-9][0-9.eE+-]*)").findAll(metaText).forEach { m ->
                meta[m.groupValues[1]] = m.groupValues[2].toDouble()
            }
            return TempoFixture(meta, index, bin)
        }
    }
}

/** Where two arrays first disagree beyond `|a − b| ≤ abs + rel·|b|` (b is the reference), or null. */
fun mismatch(a: DoubleArray, b: DoubleArray, abs: Double, rel: Double = 0.0): String? {
    if (a.size != b.size) return "length ${a.size} vs ${b.size}"
    var worst = -1
    var worstD = 0.0
    var failures = 0
    for (i in a.indices) {
        val d = abs(a[i] - b[i])
        if (!(d <= abs + rel * abs(b[i]))) {
            failures++
            if (worst < 0 || d > worstD) { worst = i; worstD = d }
        }
    }
    return if (worst < 0) null else "$failures of ${a.size} differ; worst at [$worst]: ${a[worst]} vs ${b[worst]} (diff $worstD)"
}

fun mismatch(a: FloatArray, b: FloatArray, abs: Float, rel: Float = 0f): String? =
    mismatch(DoubleArray(a.size) { a[it].toDouble() }, DoubleArray(b.size) { b[it].toDouble() }, abs.toDouble(), rel.toDouble())
