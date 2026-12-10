package com.n3d.spectra.audio

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.util.Log
import androidx.core.content.ContextCompat
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * The Audio file source: decodes the picked file and plays it, handing the engine exactly what it writes to
 * the speaker, so the analysis sees the clean digital signal (no microphone, no room) at the file's own rate.
 *
 * The blocking AudioTrack write paces the engine's loop in real time, as a microphone would. Paused, [read]
 * returns nothing and the picture holds. A seek flushes what was decoded and buffered ahead and starts from
 * the exact frame, not the nearest sync point.
 *
 * Threading: [read] and everything it calls run on the engine's thread only. The UI talks to it through
 * [FilePlayer], whose commands land here as volatile requests picked up at the next read.
 */
class FileCapture(private val context: Context, private val song: FilePlayer.Song) : AudioCapture {

    override var sampleRate: Int = 44100
        private set
    override val channelCount: Int = 2
    override val describe: String
        get() = "${song.name} · " + String.format(java.util.Locale.US, "%.1f kHz", sampleRate / 1000f)

    /** What the engine analyses goes to the speaker's buffer next: it is heard about that buffer later. */
    override val latencySeconds: Double
        get() = -(track?.bufferSizeInFrames ?: 0) / sampleRate.toDouble()

    /** The file frame the next block [read] hands out starts at: where the analysis (and the stems) are. */
    @Volatile var playheadFrame: Long = 0
        private set

    /**
     * Called with each block just before it is played, to change what plays (the Stems page's Hear row swaps
     * the song for the chosen stems here). Stereo, [frames] long, starting at file frame [at].
     */
    @Volatile var renderHook: ((left: FloatArray, right: FloatArray, frames: Int, at: Long) -> Unit)? = null

    private var extractor: MediaExtractor? = null
    private var codec: MediaCodec? = null
    private var track: AudioTrack? = null
    private var fileChannels = 2
    private var outFloat = false
    private var inputDone = false
    private var outputDone = false
    private val info = MediaCodec.BufferInfo()

    /** Decoded audio not yet played, interleaved stereo, between [qStart] and [qEnd]. */
    private var queue = FloatArray(1 shl 15)
    private var qStart = 0
    private var qEnd = 0

    /** After a seek, decoded audio before this time (µs) is the sync point's lead-in and is dropped. */
    private var dropUntilUs = -1L

    /** The file frame the AudioTrack's playback head counts from: it restarts at 0 after every flush. */
    private var trackBaseFrame = 0L
    private var lastPublishNs = 0L

    private val lock = Object()
    @Volatile private var running = false
    @Volatile private var playing = false
    @Volatile private var ended = false
    @Volatile private var seekRequestMs = -1L
    @Volatile private var playRequest: Boolean? = null

    private val audioManager = context.getSystemService(AudioManager::class.java)
    private var focus: AudioFocusRequest? = null

    /** Headphones pulled out: pause rather than carry on through the speaker, as any music app does. */
    private val noisy = object : BroadcastReceiver() {
        override fun onReceive(c: Context?, intent: Intent?) {
            if (intent?.action == AudioManager.ACTION_AUDIO_BECOMING_NOISY) FilePlayer.pause()
        }
    }
    private var noisyRegistered = false

    private var left = FloatArray(0)
    private var right = FloatArray(0)

    override fun start() {
        val ex = MediaExtractor()
        try {
            ex.setDataSource(context, song.uri, null)
        } catch (e: Exception) {
            ex.release()
            throw CaptureException(CaptureException.Kind.UNAVAILABLE, "Spectra could not open that file.", e)
        }
        val index = (0 until ex.trackCount).firstOrNull {
            ex.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
        }
        if (index == null) {
            ex.release()
            throw CaptureException(CaptureException.Kind.UNAVAILABLE, "That file has no audio Spectra can play.")
        }
        ex.selectTrack(index)
        val format = ex.getTrackFormat(index)
        sampleRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        fileChannels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
        val mime = format.getString(MediaFormat.KEY_MIME)!!

        // Float output is a request; many decoders give 16-bit whatever is asked, and the output format says.
        format.setInteger(MediaFormat.KEY_PCM_ENCODING, AudioFormat.ENCODING_PCM_FLOAT)
        val dec = try {
            MediaCodec.createDecoderByType(mime).also { it.configure(format, null, null, 0) }
        } catch (_: Exception) {
            format.removeKey(MediaFormat.KEY_PCM_ENCODING)
            try {
                MediaCodec.createDecoderByType(mime).also { it.configure(format, null, null, 0) }
            } catch (e: Exception) {
                ex.release()
                throw CaptureException(CaptureException.Kind.UNAVAILABLE, "This phone cannot decode that file.", e)
            }
        }
        dec.start()
        outFloat = runCatching {
            dec.outputFormat.getInteger(MediaFormat.KEY_PCM_ENCODING) == AudioFormat.ENCODING_PCM_FLOAT
        }.getOrDefault(false)

        val minBuffer = AudioTrack.getMinBufferSize(
            sampleRate, AudioFormat.CHANNEL_OUT_STEREO, AudioFormat.ENCODING_PCM_FLOAT,
        )
        val out = try {
            AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                        .build(),
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                        .setSampleRate(sampleRate)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                        .build(),
                )
                // About 100 ms: enough to ride out a slow block, little enough that pause and seek feel instant.
                .setBufferSizeInBytes(maxOf(minBuffer, sampleRate / 10 * 2 * 4))
                .setTransferMode(AudioTrack.MODE_STREAM)
                .build()
        } catch (e: Exception) {
            dec.release()
            ex.release()
            throw CaptureException(CaptureException.Kind.UNAVAILABLE, "The speaker would not take the file's audio.", e)
        }

        extractor = ex
        codec = dec
        track = out
        TempoHub.attachFile(context, song.uri)
        runCatching {
            ContextCompat.registerReceiver(
                context, noisy, IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY), ContextCompat.RECEIVER_NOT_EXPORTED,
            )
            noisyRegistered = true
        }
        running = true
        FilePlayer.capture = this
        val pending = FilePlayer.pendingSeekMs
        FilePlayer.pendingSeekMs = -1
        if (pending > 0) doSeek(pending)
        setPlayingNow(FilePlayer.wantPlaying)
        publish(force = true)
    }

    // ---- commands from the UI (any thread) -------------------------------------------------

    fun setPlaying(on: Boolean) {
        playRequest = on
        synchronized(lock) { lock.notifyAll() }
    }

    fun seekTo(ms: Long) {
        seekRequestMs = ms
        ended = false
        synchronized(lock) { lock.notifyAll() }
    }

    // ---- the engine's thread ---------------------------------------------------------------

    override fun read(out: FloatArray): Int {
        if (!running) return -1
        val seek = seekRequestMs
        if (seek >= 0) {
            seekRequestMs = -1
            doSeek(seek)
        }
        playRequest?.let {
            playRequest = null
            setPlayingNow(it)
        }
        if (!playing) {
            synchronized(lock) { if (running && playRequest == null && seekRequestMs < 0) lock.wait(40) }
            publish()
            return 0
        }

        val want = out.size / 2
        var have = 0
        while (have < want && running) {
            val queued = (qEnd - qStart) / 2
            if (queued > 0) {
                val n = minOf(queued, want - have)
                System.arraycopy(queue, qStart, out, have * 2, n * 2)
                qStart += n * 2
                have += n
                continue
            }
            if (outputDone) break
            decodeSome()
        }
        if (have == 0) {
            if (outputDone) finish()
            return 0
        }

        renderHook?.let { hook ->
            if (left.size < have) {
                left = FloatArray(want)
                right = FloatArray(want)
            }
            for (i in 0 until have) {
                left[i] = out[2 * i]
                right[i] = out[2 * i + 1]
            }
            hook(left, right, have, playheadFrame)
            for (i in 0 until have) {
                out[2 * i] = left[i]
                out[2 * i + 1] = right[i]
            }
        }

        val t = track ?: return -1
        val written = t.write(out, 0, have * 2, AudioTrack.WRITE_BLOCKING)
        if (written < 0) {
            Log.w(TAG, "AudioTrack.write failed: $written")
            return -1
        }
        playheadFrame += have
        publish()
        return have * 2
    }

    /** Played to the end: stop there, so play starts the song again. */
    private fun finish() {
        if (ended) return
        ended = true
        playing = false
        FilePlayer.wantPlaying = false
        // Let the speaker play out what is buffered; the position reads the whole song.
        FilePlayer.publish(song.durationMs, playing = false, ended = true)
    }

    private fun setPlayingNow(on: Boolean) {
        val t = track ?: return
        if (on && ended) doSeek(0)
        if (on == playing) return
        playing = on
        if (on) {
            requestFocus()
            runCatching { t.play() }
        } else {
            runCatching { t.pause() }
        }
        publish(force = true)
    }

    private fun doSeek(ms: Long) {
        val ex = extractor ?: return
        val dec = codec ?: return
        val t = track ?: return
        val us = ms * 1000
        runCatching { t.pause() }
        runCatching { t.flush() }
        ex.seekTo(us, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
        runCatching { dec.flush() }
        inputDone = false
        outputDone = false
        ended = false
        qStart = 0
        qEnd = 0
        dropUntilUs = us
        playheadFrame = ms * sampleRate / 1000
        trackBaseFrame = playheadFrame
        if (playing) runCatching { t.play() }
        publish(force = true)
    }

    private fun decodeSome() {
        val dec = codec ?: return
        val ex = extractor ?: return
        if (!inputDone) {
            val inIndex = dec.dequeueInputBuffer(5_000)
            if (inIndex >= 0) {
                val buffer = dec.getInputBuffer(inIndex)
                val size = if (buffer != null) ex.readSampleData(buffer, 0) else -1
                if (size < 0) {
                    dec.queueInputBuffer(inIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                    inputDone = true
                } else {
                    dec.queueInputBuffer(inIndex, 0, size, ex.sampleTime, 0)
                    ex.advance()
                }
            }
        }
        val outIndex = dec.dequeueOutputBuffer(info, 5_000)
        when {
            outIndex >= 0 -> {
                val buffer = dec.getOutputBuffer(outIndex)
                if (buffer != null && info.size > 0) append(buffer, info.offset, info.size, info.presentationTimeUs)
                dec.releaseOutputBuffer(outIndex, false)
                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
            }
            outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                val f = dec.outputFormat
                fileChannels = runCatching { f.getInteger(MediaFormat.KEY_CHANNEL_COUNT) }.getOrDefault(fileChannels)
                outFloat = runCatching {
                    f.getInteger(MediaFormat.KEY_PCM_ENCODING) == AudioFormat.ENCODING_PCM_FLOAT
                }.getOrDefault(false)
            }
        }
    }

    /** Appends one decoder output buffer to the queue as stereo floats; mono is doubled, a third channel on is dropped. */
    private fun append(buffer: ByteBuffer, offset: Int, size: Int, timeUs: Long) {
        buffer.position(offset)
        buffer.limit(offset + size)
        val bytesPerSample = if (outFloat) 4 else 2
        val frames = size / (bytesPerSample * fileChannels)
        var skip = 0
        if (dropUntilUs >= 0) {
            val lead = ((dropUntilUs - timeUs) * sampleRate / 1_000_000L).toInt()
            if (lead >= frames) return
            skip = lead.coerceAtLeast(0)
            dropUntilUs = -1
        }
        val n = frames - skip
        ensureRoom(n * 2)
        val ordered = buffer.order(ByteOrder.nativeOrder())
        if (outFloat) {
            val fb = ordered.asFloatBuffer()
            for (i in skip until frames) {
                val l = fb.get(i * fileChannels)
                val r = if (fileChannels > 1) fb.get(i * fileChannels + 1) else l
                queue[qEnd++] = l
                queue[qEnd++] = r
            }
        } else {
            val sb = ordered.asShortBuffer()
            for (i in skip until frames) {
                val l = sb.get(i * fileChannels) / 32768f
                val r = if (fileChannels > 1) sb.get(i * fileChannels + 1) / 32768f else l
                queue[qEnd++] = l
                queue[qEnd++] = r
            }
        }
    }

    private fun ensureRoom(floats: Int) {
        if (qEnd + floats <= queue.size) return
        val live = qEnd - qStart
        if (live + floats <= queue.size && qStart > 0) {
            System.arraycopy(queue, qStart, queue, 0, live)
        } else {
            val bigger = FloatArray(maxOf(queue.size * 2, live + floats))
            System.arraycopy(queue, qStart, bigger, 0, live)
            queue = bigger
        }
        qStart = 0
        qEnd = live
    }

    /** Where the listener is, from the speaker's own head, at most a few times a second unless [force]d. */
    private fun publish(force: Boolean = false) {
        val now = System.nanoTime()
        if (!force && now - lastPublishNs < 80_000_000L) return
        lastPublishNs = now
        if (ended) return
        val head = runCatching { track?.playbackHeadPosition?.toLong() ?: 0L }.getOrDefault(0L)
        val frame = (trackBaseFrame + head).coerceAtMost(playheadFrame)
        FilePlayer.publish(frame * 1000 / sampleRate, playing, ended = false)
    }

    private fun requestFocus() {
        val am = audioManager ?: return
        if (focus != null) return
        val request = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                    .build(),
            )
            .setOnAudioFocusChangeListener { change ->
                // A call or another player takes over: pause, as any music app does. Spectra keeps its place.
                if (change == AudioManager.AUDIOFOCUS_LOSS || change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT) {
                    FilePlayer.pause()
                }
            }
            .build()
        if (am.requestAudioFocus(request) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED) focus = request
    }

    override fun stop() {
        running = false
        playing = false
        synchronized(lock) { lock.notifyAll() }
        // stop() makes a write blocked in the engine's thread return, so the engine can join it.
        runCatching { track?.stop() }
    }

    override fun release() {
        running = false
        FilePlayer.detach(this)
        if (noisyRegistered) runCatching { context.unregisterReceiver(noisy) }
        noisyRegistered = false
        focus?.let { f -> runCatching { audioManager?.abandonAudioFocusRequest(f) } }
        focus = null
        runCatching { track?.release() }
        runCatching { codec?.stop() }
        runCatching { codec?.release() }
        runCatching { extractor?.release() }
        track = null
        codec = null
        extractor = null
    }

    private companion object {
        const val TAG = "SpectraFile"
    }
}
