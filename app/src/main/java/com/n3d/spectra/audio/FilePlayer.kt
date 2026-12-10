package com.n3d.spectra.audio

import android.content.Context
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.provider.OpenableColumns
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * The audio file the Audio file source plays, and the player's state: what the UI's player row shows and
 * steers. The [FileCapture] that plays it reads the commands and publishes the position; the UI never
 * touches the decoder or the AudioTrack itself.
 *
 * One file at a time, as on the iPhone: picking another replaces it.
 */
object FilePlayer {

    data class Song(val uri: Uri, val name: String, val durationMs: Long)

    data class State(
        val song: Song? = null,
        /** Where the listener is: the frames the speaker has played, not the ones decoded ahead. */
        val positionMs: Long = 0,
        val playing: Boolean = false,
        /** Played to the very end; play starts it again from 0:00. */
        val ended: Boolean = false,
        /** [System.nanoTime] when [positionMs] was read, so the UI can run the clock on between updates. */
        val stampNanos: Long = 0,
    ) {
        /** Where the listener is right now, seconds: the last reading carried on while it plays. */
        fun heardSeconds(nowNanos: Long = System.nanoTime()): Double =
            positionMs / 1000.0 + if (playing && stampNanos > 0) (nowNanos - stampNanos).coerceAtLeast(0) / 1e9 else 0.0
    }

    private val _state = MutableStateFlow(State())
    val state: StateFlow<State> = _state.asStateFlow()

    /** The capture playing the current song, while the engine runs it. */
    @Volatile internal var capture: FileCapture? = null

    /** Wanted playing state, read by a capture as it starts: a song picked to play starts playing. */
    @Volatile internal var wantPlaying: Boolean = true

    /** A seek asked for before a capture existed (or while it starts), in ms; -1 for none. */
    @Volatile internal var pendingSeekMs: Long = -1

    val song: Song? get() = _state.value.song

    /** Reads the file's name and length and makes it the current song, from 0:00 and set to play. */
    fun load(context: Context, uri: Uri): Song {
        val name = runCatching {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        }.getOrNull() ?: uri.lastPathSegment ?: "Audio file"
        val durationMs = runCatching {
            MediaMetadataRetriever().run {
                try {
                    setDataSource(context, uri)
                    extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull()
                } finally {
                    release()
                }
            }
        }.getOrNull() ?: 0L
        val song = Song(uri, name.substringBeforeLast('.').ifBlank { name }, durationMs)
        wantPlaying = true
        pendingSeekMs = -1
        _state.value = State(song = song, positionMs = 0, playing = false, ended = false)
        return song
    }

    fun play() {
        wantPlaying = true
        val cap = capture
        if (cap == null) return
        if (_state.value.ended) seekTo(0)
        cap.setPlaying(true)
    }

    fun pause() {
        wantPlaying = false
        capture?.setPlaying(false)
    }

    fun toggle() = if (_state.value.playing) pause() else play()

    fun seekTo(ms: Long) {
        val song = _state.value.song ?: return
        val target = ms.coerceIn(0, song.durationMs.coerceAtLeast(0))
        val cap = capture
        if (cap == null) {
            pendingSeekMs = target
            _state.value = _state.value.copy(positionMs = target, ended = false)
        } else {
            cap.seekTo(target)
        }
    }

    /** Called by the capture as it plays (a few times a second) and on every change of state. */
    internal fun publish(positionMs: Long, playing: Boolean, ended: Boolean) {
        val now = _state.value
        if (now.positionMs != positionMs || now.playing != playing || now.ended != ended) {
            _state.value = now.copy(positionMs = positionMs, playing = playing, ended = ended, stampNanos = System.nanoTime())
        }
    }

    internal fun detach(cap: FileCapture) {
        if (capture === cap) {
            capture = null
            _state.value = _state.value.copy(playing = false)
        }
    }
}
