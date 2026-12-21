package dev.starling.mobile

import android.app.Activity
import android.app.AlertDialog
import android.content.ClipData
import android.content.ClipboardManager
import android.view.View
import android.widget.Button
import android.widget.TextView
import dev.starling.mobile.audio.WavWriter
import dev.starling.mobile.data.Recording
import dev.starling.mobile.data.RecordingStatus
import dev.starling.mobile.data.RetentionClass
import dev.starling.mobile.data.TranscriptRevision
import dev.starling.mobile.data.TranscriptSource
import dev.starling.mobile.data.TranscriptionProvenance
import java.text.DateFormat
import java.util.Date

/**
 * Shared binder for `recording_row.xml`, used both on the main screen (most
 * recent recording) and in the fast-scrolling [RecordingsHistoryActivity].
 */
internal class RecordingRowBinder(
    private val activity: Activity,
    private val application: StarlingApplication,
    private val playingId: () -> String?,
    private val onTogglePlayback: (Recording) -> Unit,
    private val onStopPlayback: () -> Unit,
    private val onExport: (Recording) -> Unit,
    private val onRetry: (Recording) -> Unit,
    private val onChanged: () -> Unit,
    private val onMessage: (String) -> Unit,
) {
    fun bind(row: View, recording: Recording) {
        val title = row.findViewById<TextView>(R.id.recording_title)
        val status = row.findViewById<TextView>(R.id.recording_status)
        val recoveryView = row.findViewById<TextView>(R.id.recording_recovery)
        val removedView = row.findViewById<TextView>(R.id.recording_audio_removed)
        val copy = row.findViewById<Button>(R.id.copy_recording_button)
        val archive = row.findViewById<Button>(R.id.archive_recording_button)
        val transcript = row.findViewById<TextView>(R.id.recording_transcript)
        val revisionsView = row.findViewById<TextView>(R.id.recording_revisions)
        val play = row.findViewById<Button>(R.id.play_recording_button)
        val export = row.findViewById<Button>(R.id.export_recording_button)
        val retry = row.findViewById<Button>(R.id.retry_recording_button)
        val delete = row.findViewById<Button>(R.id.delete_recording_button)

        title.text = DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT)
            .format(Date(recording.createdAtMillis))
        status.text = when (recording.status) {
            RecordingStatus.RECORDING -> activity.getString(
                if (WavWriter.isOpen(application.recordings.partialFile(recording))) {
                    R.string.status_recording
                } else {
                    R.string.status_unsettled
                },
            )
            RecordingStatus.PENDING -> activity.getString(R.string.status_pending)
            RecordingStatus.TRANSCRIBING -> activity.getString(R.string.status_transcribing)
            RecordingStatus.TRANSCRIBED -> activity.getString(
                if (recording.provenance == TranscriptionProvenance.LIVE_STREAM) {
                    R.string.status_transcribed_streamed
                } else {
                    R.string.status_transcribed
                },
            )
            RecordingStatus.FAILED -> activity.getString(R.string.status_failed)
        }
        val latest = recording.revisions.lastOrNull()
        if (recording.status == RecordingStatus.TRANSCRIBED && latest != null) {
            status.append(" · ")
            status.append(revisionSource(latest))
        }
        if (recording.retentionClass == RetentionClass.ARCHIVAL) {
            status.append(" · ")
            status.append(activity.getString(R.string.archived_mark))
        }
        recording.errorMessage?.let {
            status.append(" — ")
            status.append(it)
        }
        val recovery = recording.recovery
        recoveryView.visibility = if (recovery == null) View.GONE else View.VISIBLE
        recoveryView.text = recovery?.let {
            activity.getString(R.string.recovery_note, clock(it.recoveredSeconds), clock(it.confirmedSeconds), it.reason)
        }
        val text = recording.rawTranscript
        if (text != null) {
            transcript.visibility = View.VISIBLE
            transcript.text = text
            copy.visibility = View.VISIBLE
            copy.setOnClickListener {
                val clipboard = activity.getSystemService(ClipboardManager::class.java)
                clipboard?.setPrimaryClip(ClipData.newPlainText(activity.getString(R.string.app_name), text))
                onMessage(activity.getString(R.string.recording_copied))
            }
        } else {
            transcript.visibility = View.GONE
            copy.visibility = View.GONE
        }

        val earlier = recording.revisions.dropLast(1)
        val time = DateFormat.getDateTimeInstance(DateFormat.SHORT, DateFormat.SHORT)
        val sections = listOfNotNull(
            earlier.takeIf { it.isNotEmpty() }?.reversed()?.joinToString(
                separator = "\n",
                prefix = activity.getString(R.string.revisions_heading) + "\n",
            ) { revision ->
                activity.getString(
                    R.string.revision_line,
                    time.format(Date(revision.createdAtMillis)),
                    revisionSource(revision),
                    revision.text,
                )
            },
            recording.derived.takeIf { it.isNotEmpty() }?.reversed()?.joinToString(
                separator = "\n",
                prefix = activity.getString(R.string.derived_heading) + "\n",
            ) { derived ->
                activity.getString(
                    R.string.derived_line,
                    time.format(Date(derived.createdAtMillis)),
                    derived.changes.joinToString(", ") { change ->
                        when (change) {
                            "leading_space" -> activity.getString(R.string.derived_leading_space)
                            "first_letter_case" -> activity.getString(R.string.derived_first_letter_case)
                            else -> change
                        }
                    },
                    derived.text,
                )
            },
        )
        revisionsView.visibility = if (sections.isEmpty()) View.GONE else View.VISIBLE
        revisionsView.text = sections.joinToString("\n")

        val removal = recording.audioRemoved
        removedView.visibility = if (removal == null) View.GONE else View.VISIBLE
        removedView.text = removal?.let {
            activity.getString(
                R.string.audio_removed_note,
                DateFormat.getDateInstance(DateFormat.MEDIUM).format(Date(it.atMillis)),
            )
        }
        archive.visibility = if (removal == null && recording.status != RecordingStatus.RECORDING) View.VISIBLE else View.GONE
        archive.setText(
            if (recording.retentionClass == RetentionClass.ARCHIVAL) R.string.unarchive_recording else R.string.archive_recording,
        )
        archive.setOnClickListener {
            val target = if (recording.retentionClass == RetentionClass.ARCHIVAL) RetentionClass.STANDARD else RetentionClass.ARCHIVAL
            runCatching { application.recordings.setRetentionClass(recording.id, target) }
            application.audioUpkeep.schedule()
            onChanged()
        }

        val hasAudio = recording.status != RecordingStatus.RECORDING && removal == null &&
            application.recordings.audioFile(recording).isFile
        play.visibility = if (hasAudio) View.VISIBLE else View.GONE
        play.setText(if (playingId() == recording.id) R.string.stop_playback else R.string.play_recording)
        play.setOnClickListener { onTogglePlayback(recording) }
        export.visibility = if (hasAudio) View.VISIBLE else View.GONE
        export.setOnClickListener { onExport(recording) }

        retry.visibility = if (recording.status != RecordingStatus.RECORDING &&
            hasAudio &&
            !application.transcription.isActive(recording.id)
        ) View.VISIBLE else View.GONE
        retry.setText(
            if (recording.status == RecordingStatus.TRANSCRIBED) R.string.retranscribe_recording else R.string.retry_recording,
        )
        retry.setOnClickListener { onRetry(recording) }
        delete.setOnClickListener {
            AlertDialog.Builder(activity)
                .setTitle(R.string.delete_recording_title)
                .setMessage(R.string.delete_recording_message)
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton(R.string.delete_recording) { _, _ ->
                    if (playingId() == recording.id) onStopPlayback()
                    runCatching { application.recordings.delete(recording.id) }
                        .onSuccess { onChanged() }
                        .onFailure { onMessage(activity.getString(R.string.delete_recording_error)) }
                }
                .show()
        }
    }

    private fun revisionSource(revision: TranscriptRevision): String {
        val where = when (revision.source) {
            TranscriptSource.ON_DEVICE -> activity.getString(R.string.revision_source_on_device)
            TranscriptSource.SERVER -> activity.getString(R.string.revision_source_server)
            null -> null
        }
        return listOfNotNull(where, revision.model).joinToString(": ")
            .ifEmpty { activity.getString(R.string.revision_source_unknown) }
    }

    private fun clock(seconds: Double): String {
        val total = seconds.toLong().coerceAtLeast(0L)
        return "%d:%02d".format(total / 60, total % 60)
    }
}
