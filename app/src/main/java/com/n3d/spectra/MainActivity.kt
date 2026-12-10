package com.n3d.spectra

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings as AndroidSettings
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.result.ActivityResultLauncher
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.n3d.spectra.audio.AudioEngine
import com.n3d.spectra.audio.FilePlayer
import com.n3d.spectra.service.AnalyzerService
import com.n3d.spectra.settings.SourceKind
import com.n3d.spectra.ui.MainViewModel
import com.n3d.spectra.ui.screens.HomeScreen
import com.n3d.spectra.ui.screens.SettingsScreen
import com.n3d.spectra.ui.screens.TempoScreen
import com.n3d.spectra.ui.screens.WelcomeScreen
import com.n3d.spectra.ui.theme.SpectraTheme

/**
 * The Activity exists for three things the service cannot do: ask for
 * RECORD_AUDIO, ask for the MediaProjection consent token, and draw the full UI.
 * Everything else lives in [AnalyzerService], which is why closing the app does
 * not stop the analyser.
 */
class MainActivity : ComponentActivity() {

    private val viewModel: MainViewModel by viewModels()

    private lateinit var micPermission: ActivityResultLauncher<String>
    private lateinit var notificationPermission: ActivityResultLauncher<String>
    private lateinit var projectionRequest: ActivityResultLauncher<Intent>
    private lateinit var filePicker: ActivityResultLauncher<Array<String>>

    /** Set when a start was interrupted by a permission prompt. */
    private var pendingSource: SourceKind? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)

        micPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            val source = pendingSource
            pendingSource = null
            if (granted && source != null) {
                beginCapture(source)
            } else if (!granted) {
                toast("Spectra cannot analyse anything without the microphone permission.")
            }
        }

        notificationPermission =
            registerForActivityResult(ActivityResultContracts.RequestPermission()) { /* advisory only */ }

        projectionRequest = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            val data = result.data
            if (result.resultCode == RESULT_OK && data != null) {
                ContextCompat.startForegroundService(
                    this,
                    AnalyzerService.intent(this, AnalyzerService.ACTION_START_PLAYBACK).apply {
                        putExtra(AnalyzerService.EXTRA_RESULT_CODE, result.resultCode)
                        putExtra(AnalyzerService.EXTRA_RESULT_DATA, data)
                    },
                )
            } else {
                toast("Device audio needs the screen-capture consent. Nothing is recorded to disk.")
            }
        }

        filePicker = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) playFile(uri)
        }
        restoreLastFile()

        setContent {
            val settings by viewModel.settings.collectAsStateWithLifecycle()
            SpectraTheme(settings.theme) {
                var showSettings by remember { mutableStateOf(false) }
                var showTempo by remember { mutableStateOf(false) }
                val engineState by viewModel.engineState.collectAsStateWithLifecycle()
                val frozen by viewModel.paused.collectAsStateWithLifecycle()
                val showWelcome by viewModel.showWelcome.collectAsStateWithLifecycle()
                // Settings is a screen inside this one Activity, so without this
                // the system back gesture closed the whole app instead of it.
                BackHandler(enabled = showSettings && !showWelcome) { showSettings = false }
                BackHandler(enabled = showWelcome) { viewModel.finishWelcome() }
                BackHandler(enabled = showTempo && !showWelcome) { showTempo = false }
                if (showWelcome) {
                    WelcomeScreen(
                        mode = settings.settingsMode,
                        onMode = { mode -> viewModel.update { it.copy(settingsMode = mode) } },
                        onFinish = viewModel::finishWelcome,
                    )
                } else if (showTempo) {
                    TempoScreen(
                        running = engineState is AudioEngine.State.Running,
                        source = settings.source,
                        frozen = frozen,
                        swapped = viewModel::tempoSwapped,
                        onSwap = viewModel::swapTempoCount,
                        onBack = { showTempo = false },
                    )
                } else if (showSettings) {
                    SettingsScreen(
                        viewModel = viewModel,
                        onBack = { showSettings = false },
                        onRequestOverlayPermission = ::requestOverlayPermission,
                        canDrawOverlays = ::canDrawOverlays,
                        onOpenWelcome = viewModel::openWelcome,
                    )
                } else {
                    HomeScreen(
                        viewModel = viewModel,
                        onOpenSettings = { showSettings = true },
                        onStart = ::start,
                        onStop = ::stop,
                        onPickFile = ::pickFile,
                        onOpenTempo = { showTempo = true },
                    )
                }
            }
        }
    }

    /**
     * Asked when Spectra first starts listening, never on launch: a fresh install opens on the welcome tour,
     * and a prompt under it would come before the tour has said what the app is.
     */
    private fun askForNotifications() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            // Without it the foreground service still runs, but its notification
            // — the whole lock-screen feature — is invisible.
            notificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        // Pulling the notification shade down takes focus from the app without
        // pausing it, and that is the only way the notification can be seen
        // while the app is in front — so focus is what decides whether it is
        // worth redrawing.
        AudioEngine.appFocused = hasFocus
    }

    private fun start() {
        val source = viewModel.settings.value.source
        // A file plays through Spectra itself: no microphone, nothing to consent to.
        if (source == SourceKind.FILE) {
            beginCapture(source)
            return
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            // Playback capture needs RECORD_AUDIO too — the permission gates the
            // capture API, not the microphone hardware.
            pendingSource = source
            micPermission.launch(Manifest.permission.RECORD_AUDIO)
            return
        }
        beginCapture(source)
    }

    private fun beginCapture(source: SourceKind) {
        askForNotifications()
        when (source) {
            SourceKind.MICROPHONE -> ContextCompat.startForegroundService(
                this,
                AnalyzerService.intent(this, AnalyzerService.ACTION_START_MIC),
            )
            SourceKind.DEVICE_AUDIO -> {
                val manager = getSystemService(MediaProjectionManager::class.java)
                projectionRequest.launch(manager.createScreenCaptureIntent())
            }
            SourceKind.FILE -> if (FilePlayer.song == null) pickFile() else startFileService()
        }
    }

    /** Opens the system's file picker for a song to play through Spectra. */
    private fun pickFile() = filePicker.launch(arrayOf("audio/*"))

    private fun playFile(uri: Uri) {
        // Keep the right to read it, so the same song can be played again after the app restarts.
        runCatching { contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION) }
        val song = runCatching { FilePlayer.load(this, uri) }.getOrNull()
        if (song == null) {
            toast("Spectra could not read that file.")
            return
        }
        getSharedPreferences(FILE_PREFS, MODE_PRIVATE).edit().putString(KEY_LAST_FILE, uri.toString()).apply()
        if (viewModel.settings.value.source != SourceKind.FILE) {
            viewModel.update { it.copy(source = SourceKind.FILE) }
        }
        startFileService()
    }

    /** The song picked last time, ready to play again, while Spectra still may read it. */
    private fun restoreLastFile() {
        if (FilePlayer.song != null) return
        val stored = getSharedPreferences(FILE_PREFS, MODE_PRIVATE).getString(KEY_LAST_FILE, null) ?: return
        val uri = Uri.parse(stored)
        val allowed = contentResolver.persistedUriPermissions.any { it.uri == uri && it.isReadPermission }
        if (allowed) runCatching { FilePlayer.load(this, uri) }
    }

    private fun startFileService() {
        ContextCompat.startForegroundService(this, AnalyzerService.intent(this, AnalyzerService.ACTION_START_FILE))
    }

    /**
     * Stopping goes through the service rather than touching [AudioEngine]
     * directly: the service also owns the overlay, the widget pushes and the
     * MediaProjection token, and half-stopping would leave those running.
     */
    private fun stop() {
        ContextCompat.startForegroundService(this, AnalyzerService.intent(this, AnalyzerService.ACTION_STOP))
    }

    private fun canDrawOverlays(): Boolean = AndroidSettings.canDrawOverlays(this)

    private fun requestOverlayPermission() {
        startActivity(
            Intent(
                AndroidSettings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:$packageName"),
            ),
        )
    }

    private fun toast(message: String) {
        Toast.makeText(this, message, Toast.LENGTH_LONG).show()
    }

    private companion object {
        const val FILE_PREFS = "spectra_file"
        const val KEY_LAST_FILE = "last_file"
    }
}
