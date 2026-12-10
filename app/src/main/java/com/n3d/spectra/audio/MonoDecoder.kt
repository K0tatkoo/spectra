package com.n3d.spectra.audio

import android.content.Context
import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.nio.ByteOrder

/** A whole song decoded to mono at its own rate. */
class MonoSong(val samples: FloatArray, val length: Int, val sampleRate: Int)

/**
 * Decodes a whole audio file to mono floats, for readings that need all of it at once (the song's tempo and
 * bars). Runs on a background thread; [cancelled] is checked between buffers. Null when the file can't be
 * decoded or the read was cancelled.
 */
object MonoDecoder {

    fun decode(context: Context, uri: Uri, cancelled: () -> Boolean = { false }): MonoSong? {
        val ex = MediaExtractor()
        var codec: MediaCodec? = null
        try {
            ex.setDataSource(context, uri, null)
            val index = (0 until ex.trackCount).firstOrNull {
                ex.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
            } ?: return null
            ex.selectTrack(index)
            val format = ex.getTrackFormat(index)
            val rate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            var channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
            val durationUs = runCatching { format.getLong(MediaFormat.KEY_DURATION) }.getOrDefault(0L)
            val dec = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!)
            codec = dec
            dec.configure(format, null, null, 0)
            dec.start()
            var outFloat = false

            var out = FloatArray((durationUs * rate / 1_000_000L).toInt().coerceIn(rate, Int.MAX_VALUE - 8) + rate)
            var n = 0
            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            while (!outputDone) {
                if (cancelled()) return null
                if (!inputDone) {
                    val i = dec.dequeueInputBuffer(10_000)
                    if (i >= 0) {
                        val buffer = dec.getInputBuffer(i)
                        val size = if (buffer != null) ex.readSampleData(buffer, 0) else -1
                        if (size < 0) {
                            dec.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            dec.queueInputBuffer(i, 0, size, ex.sampleTime, 0)
                            ex.advance()
                        }
                    }
                }
                val o = dec.dequeueOutputBuffer(info, 10_000)
                if (o == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    val f = dec.outputFormat
                    channels = runCatching { f.getInteger(MediaFormat.KEY_CHANNEL_COUNT) }.getOrDefault(channels)
                    outFloat = runCatching {
                        f.getInteger(MediaFormat.KEY_PCM_ENCODING) == AudioFormat.ENCODING_PCM_FLOAT
                    }.getOrDefault(false)
                } else if (o >= 0) {
                    val buffer = dec.getOutputBuffer(o)
                    if (buffer != null && info.size > 0) {
                        buffer.position(info.offset)
                        buffer.limit(info.offset + info.size)
                        val ordered = buffer.order(ByteOrder.nativeOrder())
                        val frames = info.size / ((if (outFloat) 4 else 2) * channels)
                        if (n + frames > out.size) out = out.copyOf(maxOf(out.size * 2, n + frames))
                        if (outFloat) {
                            val fb = ordered.asFloatBuffer()
                            for (k in 0 until frames) {
                                var v = 0f
                                for (c in 0 until channels) v += fb.get(k * channels + c)
                                out[n++] = v / channels
                            }
                        } else {
                            val sb = ordered.asShortBuffer()
                            for (k in 0 until frames) {
                                var v = 0f
                                for (c in 0 until channels) v += sb.get(k * channels + c)
                                out[n++] = v / (channels * 32768f)
                            }
                        }
                    }
                    dec.releaseOutputBuffer(o, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
                }
            }
            return MonoSong(out, n, rate)
        } catch (_: Exception) {
            return null
        } finally {
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            runCatching { ex.release() }
        }
    }
}
