package dev.starling.mobile

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.media.MediaPlayer
import android.net.Uri
import android.os.Bundle
import android.text.Editable
import android.text.TextWatcher
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.BaseAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.ListView
import android.widget.TextView
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import dev.starling.mobile.data.Recording
import dev.starling.mobile.data.RecordingStatus
import dev.starling.mobile.engine.ModelCatalog
import dev.starling.mobile.engine.OnDeviceEngine
import java.text.DateFormat
import java.util.Date
import kotlin.concurrent.thread

/**
 * Full-screen, fast-scrolling list of all saved recordings with instant text
 * search and view recycling so hundreds of recordings scroll smoothly without
 * pushing the main screen's model/storage settings off the bottom.
 */
class RecordingsHistoryActivity : Activity() {
    private val application by lazy { starlingApplication() }
    private lateinit var titleView: TextView
    private lateinit var searchInput: EditText
    private lateinit var statusView: TextView
    private lateinit var listView: ListView
    private lateinit var emptyView: TextView

    private var allRecordings: List<Recording> = emptyList()
    private var filteredRecordings: List<Recording> = emptyList()
    private var query = ""

    private var player: MediaPlayer? = null
    private var playingId: String? = null
    private var pendingExportId: String? = null
    private var pendingExportFlac = false

    private val binder by lazy {
        RecordingRowBinder(
            activity = this,
            application = application,
            playingId = { playingId },
            onTogglePlayback = ::togglePlayback,
            onStopPlayback = ::stopPlayback,
            onExport = ::exportRecording,
            onRetry = ::chooseRetryTarget,
            onChanged = ::reloadRecordings,
            onMessage = ::showStatus,
        )
    }

    private val adapter = object : BaseAdapter() {
        override fun getCount(): Int = filteredRecordings.size
        override fun getItem(position: Int): Recording = filteredRecordings[position]
        override fun getItemId(position: Int): Long = position.toLong()
        override fun getView(position: Int, convertView: View?, parent: ViewGroup): View {
            val view = convertView ?: LayoutInflater.from(this@RecordingsHistoryActivity)
                .inflate(R.layout.recording_row, parent, false)
            binder.bind(view, filteredRecordings[position])
            return view
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_recordings_history)

        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.history_root)) { view, windowInsets ->
            val bars = windowInsets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.ime(),
            )
            val cutout = windowInsets.displayCutout
            view.setPadding(
                maxOf(bars.left, cutout?.safeInsetLeft ?: 0) + dp(16),
                maxOf(bars.top, cutout?.safeInsetTop ?: 0) + dp(12),
                maxOf(bars.right, cutout?.safeInsetRight ?: 0) + dp(16),
                maxOf(bars.bottom, cutout?.safeInsetBottom ?: 0) + dp(12),
            )
            WindowInsetsCompat.CONSUMED
        }

        titleView = findViewById(R.id.history_title)
        searchInput = findViewById(R.id.history_search)
        statusView = findViewById(R.id.history_status)
        listView = findViewById(R.id.history_list)
        emptyView = findViewById(R.id.history_empty)

        findViewById<Button>(R.id.history_back_button).setOnClickListener { finish() }
        listView.adapter = adapter
        searchInput.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: Editable?) {
                query = s?.toString().orEmpty().trim()
                applyFilter()
            }
        })

        pendingExportId = savedInstanceState?.getString(STATE_PENDING_EXPORT)
        pendingExportFlac = savedInstanceState?.getBoolean(STATE_PENDING_EXPORT_FLAC) ?: false
        reloadRecordings()
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        pendingExportId?.let { outState.putString(STATE_PENDING_EXPORT, it) }
        outState.putBoolean(STATE_PENDING_EXPORT_FLAC, pendingExportFlac)
    }

    override fun onResume() {
        super.onResume()
        reloadRecordings()
    }

    override fun onStop() {
        super.onStop()
        stopPlayback()
    }

    private fun reloadRecordings() {
        allRecordings = application.recordings.list()
        titleView.text = getString(R.string.history_title_count, allRecordings.size)
        applyFilter()
    }

    private fun applyFilter() {
        filteredRecordings = if (query.isEmpty()) {
            allRecordings
        } else {
            val needle = query.lowercase()
            val fmt = DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT)
            allRecordings.filter { rec ->
                rec.rawTranscript?.lowercase()?.contains(needle) == true ||
                    fmt.format(Date(rec.createdAtMillis)).lowercase().contains(needle) ||
                    rec.revisions.any { it.text.lowercase().contains(needle) }
            }
        }
        adapter.notifyDataSetChanged()
        if (filteredRecordings.isEmpty()) {
            emptyView.visibility = View.VISIBLE
            emptyView.setText(if (allRecordings.isEmpty()) R.string.no_recordings else R.string.history_no_matches)
            listView.visibility = View.GONE
        } else {
            emptyView.visibility = View.GONE
            listView.visibility = View.VISIBLE
        }
    }

    private fun showStatus(message: String) {
        statusView.text = message
        statusView.visibility = View.VISIBLE
    }

    private fun chooseRetryTarget(recording: Recording) {
        val options = application.onDeviceEngine.installedModels()
            .sortedByDescending { it.active }
            .map { model -> getString(R.string.retry_with_on_device, modelDisplayName(model)) to model.name }
        if (options.size <= 1) {
            retryRecording(recording, options.firstOrNull()?.second)
            return
        }
        AlertDialog.Builder(this)
            .setTitle(R.string.retry_with_title)
            .setItems(options.map { it.first }.toTypedArray()) { _, which ->
                retryRecording(recording, options[which].second)
            }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    private fun modelDisplayName(model: OnDeviceEngine.InstalledModel): String =
        ModelCatalog.ALL.firstOrNull { it.fileName == model.name }?.label ?: model.name

    private fun retryRecording(recording: Recording, model: String?) {
        val queued = application.transcription.transcribe(recording.id, model) {
            if (isDestroyed || isFinishing) return@transcribe
            val msg = if (it.status == RecordingStatus.TRANSCRIBED) {
                getString(R.string.transcription_saved)
            } else {
                val reason = it.errorMessage?.takeIf(String::isNotBlank)
                if (reason != null) getString(R.string.transcription_failed_retry_reason, reason)
                else getString(R.string.transcription_failed_retry)
            }
            showStatus(msg)
            reloadRecordings()
        }
        if (queued) showStatus(getString(R.string.sending_recording))
        reloadRecordings()
    }

    private fun togglePlayback(recording: Recording) {
        val playing = playingId == recording.id
        stopPlayback()
        if (playing) {
            adapter.notifyDataSetChanged()
            return
        }
        val mp = MediaPlayer()
        val queued = runCatching {
            application.recordings.openAudio(recording.id).stream.use { mp.setDataSource(it.fd) }
            mp.setOnPreparedListener { if (this.player === it) it.start() }
            mp.setOnCompletionListener {
                if (this.player !== it) return@setOnCompletionListener
                stopPlayback()
                adapter.notifyDataSetChanged()
            }
            mp.setOnErrorListener { failed, _, _ ->
                if (this.player === failed) {
                    stopPlayback()
                    showStatus(getString(R.string.playback_error))
                    adapter.notifyDataSetChanged()
                }
                true
            }
            mp.prepareAsync()
        }.isSuccess
        if (!queued) {
            mp.release()
            showStatus(getString(R.string.playback_error))
            return
        }
        this.player = mp
        playingId = recording.id
        adapter.notifyDataSetChanged()
    }

    private fun stopPlayback() {
        player?.let { runCatching { it.stop() }; it.release() }
        player = null
        playingId = null
    }

    private fun exportRecording(recording: Recording) {
        val audio = application.recordings.audioFile(recording)
        val stamp = java.text.SimpleDateFormat("yyyyMMdd-HHmmss", java.util.Locale.US)
            .format(Date(recording.createdAtMillis))
        pendingExportId = recording.id
        pendingExportFlac = audio.extension == "flac"
        startActivityForResult(
            Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = if (pendingExportFlac) "audio/flac" else "audio/wav"
                putExtra(Intent.EXTRA_TITLE, "starling-$stamp.${audio.extension}")
            },
            REQUEST_EXPORT_RECORDING,
        )
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQUEST_EXPORT_RECORDING) {
            val target = data?.data
            if (resultCode == RESULT_OK && target != null) finishExport(target) else pendingExportId = null
        }
    }

    private fun finishExport(uri: Uri) {
        val id = pendingExportId ?: run {
            showStatus(getString(R.string.export_error))
            return
        }
        pendingExportId = null
        val wantFlac = pendingExportFlac
        thread {
            val exported = runCatching {
                val opened = application.recordings.openAudio(id)
                opened.stream.use { input ->
                    if (wantFlac && !opened.flac) error("audio changed before export")
                    contentResolver.openOutputStream(uri)?.use { output -> input.copyTo(output) }
                        ?: error("output stream unavailable")
                }
            }.isSuccess
            runOnUiThread {
                if (!isDestroyed && !isFinishing) {
                    showStatus(getString(if (exported) R.string.export_done else R.string.export_error))
                }
            }
        }
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private companion object {
        const val REQUEST_EXPORT_RECORDING = 2001
        const val STATE_PENDING_EXPORT = "pending_export_id"
        const val STATE_PENDING_EXPORT_FLAC = "pending_export_flac"
    }
}
