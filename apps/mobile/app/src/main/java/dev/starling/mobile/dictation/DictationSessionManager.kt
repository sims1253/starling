package dev.starling.mobile.dictation

import dev.starling.mobile.audio.PcmSource
import dev.starling.mobile.data.Recording
import dev.starling.mobile.data.RecordingStatus
import dev.starling.mobile.processing.Mode
import dev.starling.mobile.processing.ModeCatalog
import dev.starling.mobile.processing.StagedTake
import dev.starling.mobile.transcription.StreamEvent
import dev.starling.mobile.transcription.TakeRecorder

/**
 * Android-free state machine for `dev.starling.dictation.v1` sessions.
 * All methods must run serialized on Starling's main thread.
 *
 * Ownership is bound to `(callerUid, sessionId)`: another caller or stale
 * session cannot stop, cancel, edit, or finish an active session.
 *
 * Stop/EOF ordering: the keyboard streams audio through a PCM pipe and sends
 * `stop(sessionId)` while closing the write end. Clean EOF may arrive before
 * or after `stop(sessionId)`. Capture finalizes once `stop` is requested and
 * the pipe settles (or immediately on clean EOF if the keyboard already closed
 * the write end after speaking).
 */
internal class DictationSessionManager(
    private val catalog: ModeCatalog,
    private val isPowerSaver: () -> Boolean = { false },
    private val checkDiskAvailable: () -> String? = { null },
    private val scheduleDrainTimeout: (delayMs: Long, action: () -> Unit) -> (() -> Unit) = { _, action ->
        action()
        val cancel: () -> Unit = {}
        cancel
    },
    private val startTake: (
        ephemeral: Boolean,
        source: PcmSource,
        onEvent: (StreamEvent) -> Unit,
        onEnded: () -> Unit,
    ) -> TakeRecorder.Start,
) {
    interface CallbackSink {
        fun ready(sessionId: Long)
        fun partial(sessionId: Long, sequence: Long, text: String, delivery: Int)
        fun result(
            sessionId: Long,
            sequence: Long,
            raw: String,
            processed: String,
            effectiveMode: String,
            flags: Int,
        )
        fun error(sessionId: Long, code: Int, message: String)
        fun unlink() = Unit
    }

    private enum class Phase { CAPTURING, FINALIZING, SETTLED }

    private class Session(
        val callerUid: Int,
        val sessionId: Long,
        val ephemeral: Boolean,
        val startMode: Mode,
        val callback: CallbackSink,
        val take: TakeRecorder.Take,
        var staged: StagedTake?,
        var phase: Phase = Phase.CAPTURING,
        var sequence: Long = 0L,
        var stopRequested: Boolean = false,
        var eofSeen: Boolean = false,
        var cancelDrainTimer: (() -> Unit)? = null,
    ) {
        fun nextSeq(): Long {
            sequence += 1L
            return sequence
        }
    }

    private var active: Session? = null

    fun start(
        callerUid: Int,
        sessionId: Long,
        source: PcmSource,
        requestedModeId: String?,
        ephemeral: Boolean,
        callback: CallbackSink,
    ) {
        val current = active
        if (current != null && current.phase != Phase.SETTLED) {
            source.release()
            deliver(callback) { it.error(sessionId, DictationContract.ERR_BUSY, "Another dictation session is active") }
            return
        }
        // Replacing a settled staged draft releases its previous callback cleanly.
        if (current != null) {
            current.callback.unlink()
            active = null
        }

        val diskError = checkDiskAvailable()
        if (diskError != null) {
            source.release()
            deliver(callback) { it.error(sessionId, DictationContract.ERR_DISK_FULL, diskError) }
            return
        }

        val resolvedMode = if (ephemeral) {
            catalog.mode("direct")
        } else {
            catalog.mode(requestedModeId?.ifBlank { null })
        }
        val initialStaged = if (!ephemeral && resolvedMode.processingDelivery == STAGED) {
            StagedTake(catalog, resolvedMode, "ipc-$sessionId", isPowerSaver()).apply { beginSegment() }
        } else {
            null
        }

        var created: Session? = null
        val started = startTake(
            ephemeral,
            source,
            { event -> created?.let { onStreamEvent(it, event) } },
            { created?.let { onSourceEnded(it) } },
        )
        when (started) {
            is TakeRecorder.Start.Failed -> {
                source.release()
                val code = if (started.storage) DictationContract.ERR_DISK_FULL else DictationContract.ERR_CAPTURE
                deliver(callback) { it.error(sessionId, code, started.message) }
            }
            is TakeRecorder.Start.Started -> {
                val session = Session(
                    callerUid = callerUid,
                    sessionId = sessionId,
                    ephemeral = ephemeral,
                    startMode = resolvedMode,
                    callback = callback,
                    take = started.take,
                    staged = initialStaged,
                )
                created = session
                active = session
                deliver(callback) { it.ready(sessionId) }
            }
        }
    }

    fun stop(callerUid: Int, sessionId: Long) {
        val session = ownedSession(callerUid, sessionId) ?: return
        if (session.phase != Phase.CAPTURING || session.stopRequested) return
        session.stopRequested = true
        if (session.eofSeen) {
            beginFinalize(session)
            return
        }
        // Let the pipe drain buffered tail PCM to clean EOF before forcing
        // capture stop, bounded by DRAIN_TIMEOUT_MS if the writer stalls.
        session.cancelDrainTimer = scheduleDrainTimeout(DRAIN_TIMEOUT_MS) {
            if (active === session && session.phase == Phase.CAPTURING) {
                beginFinalize(session)
            }
        }
    }

    fun cancel(callerUid: Int, sessionId: Long) {
        val session = ownedSession(callerUid, sessionId) ?: return
        abandon(session)
    }

    fun edit(callerUid: Int, sessionId: Long, operation: Int, offset: Int) {
        val session = ownedSession(callerUid, sessionId) ?: return
        if (session.phase != Phase.SETTLED) return
        val staged = session.staged ?: return
        when (operation) {
            DictationContract.OP_TOGGLE_RAW -> staged.toggleView()
            DictationContract.OP_SELECT_WORD -> staged.selectWordAt(offset)
            DictationContract.OP_DELETE_WORD -> staged.deleteWord()
            DictationContract.OP_UNDO_DECISION -> staged.undoDecision()
            DictationContract.OP_BACK_TO_RAW -> staged.backToRaw()
            else -> return
        }
        emitStagedResult(session, staged)
    }

    fun finish(callerUid: Int, sessionId: Long) {
        val session = ownedSession(callerUid, sessionId) ?: return
        if (session.phase == Phase.CAPTURING) {
            abandon(session)
        } else {
            session.callback.unlink()
            if (active === session) active = null
        }
    }

    fun onClientDied(callerUid: Int, sessionId: Long) {
        val session = active ?: return
        if (session.callerUid == callerUid && session.sessionId == sessionId) {
            abandon(session)
        }
    }

    fun teardown() {
        val session = active ?: return
        abandon(session)
    }

    private fun ownedSession(callerUid: Int, sessionId: Long): Session? {
        val session = active ?: return null
        return if (session.callerUid == callerUid && session.sessionId == sessionId) session else null
    }

    private fun onStreamEvent(session: Session, event: StreamEvent) {
        if (active !== session || session.phase != Phase.CAPTURING) return
        if (event !is StreamEvent.Partial) return
        val text = event.text
        if (session.ephemeral) {
            deliver(session.callback) {
                it.partial(session.sessionId, session.nextSeq(), text, DictationContract.DELIVERY_COMPOSING)
            }
            return
        }
        val staged = session.staged
        if (staged != null) {
            staged.partial(text)
            deliver(session.callback) {
                it.partial(session.sessionId, session.nextSeq(), staged.displayText(), DictationContract.DELIVERY_DRAFT)
            }
            return
        }
        val held = shouldHoldDirectPartial(text, session.startMode)
        val delivery = if (held) DictationContract.DELIVERY_HELD else DictationContract.DELIVERY_COMPOSING
        deliver(session.callback) {
            it.partial(session.sessionId, session.nextSeq(), text, delivery)
        }
    }

    private fun shouldHoldDirectPartial(partial: String, startMode: Mode): Boolean {
        if (catalog.couldBecomePhrase(partial, startMode)) return true
        val routed = catalog.route(partial, startMode, secure = false)
        if (routed.prefixSpanCodepoints != null) return true
        val split = catalog.instructions.split(partial, startMode.language)
        return split.matched
    }

    private fun onSourceEnded(session: Session) {
        if (active !== session || session.phase != Phase.CAPTURING) return
        session.eofSeen = true
        beginFinalize(session)
    }

    private fun beginFinalize(session: Session) {
        if (session.phase != Phase.CAPTURING) return
        session.cancelDrainTimer?.invoke()
        session.cancelDrainTimer = null
        session.phase = Phase.FINALIZING
        session.take.stop(
            transcribe = true,
            onStopped = { stopped ->
                if (active !== session) return@stop
                when (stopped) {
                    is TakeRecorder.Stopped.Saved -> Unit
                    is TakeRecorder.Stopped.Discarded -> clearAndError(
                        session,
                        DictationContract.ERR_CAPTURE,
                        "Capture discarded",
                    )
                    is TakeRecorder.Stopped.Failed -> {
                        val code = if (stopped.kind == TakeRecorder.Failure.TRANSCRIPTION) {
                            DictationContract.ERR_TRANSCRIPTION
                        } else {
                            DictationContract.ERR_CAPTURE
                        }
                        clearAndError(session, code, stopped.message ?: "Dictation failed")
                    }
                }
            },
            onTranscribed = { completed ->
                if (active !== session) return@stop
                deliverFinal(session, completed)
            },
        )
    }

    private fun deliverFinal(session: Session, completed: Recording) {
        val raw = completed.rawTranscript
        if (completed.status != RecordingStatus.TRANSCRIBED || raw == null) {
            clearAndError(
                session,
                DictationContract.ERR_TRANSCRIPTION,
                completed.errorMessage ?: "Transcription failed",
            )
            return
        }

        if (session.ephemeral) {
            val flags = DictationContract.FLAG_EPHEMERAL or DictationContract.FLAG_VERBATIM
            deliver(session.callback) {
                it.result(session.sessionId, session.nextSeq(), raw, raw, "direct", flags)
            }
            session.callback.unlink()
            if (active === session) active = null
            return
        }

        // Check whether a direct take was promoted to a staged mode via a spoken
        // mode phrase or trailing instruction.
        val staged = session.staged ?: maybePromoteToStaged(session, raw)
        if (staged != null) {
            session.staged = staged
            staged.final(completed.id, raw)
            session.phase = Phase.SETTLED
            emitStagedResult(session, staged)
            return
        }

        val routed = catalog.route(raw, session.startMode, secure = false)
        val effectiveMode = routed.mode?.let(catalog::mode) ?: session.startMode
        val payload = if (routed.prefixSpanCodepoints != null) routed.payload else raw
        var flags = 0
        if (effectiveMode.behavior == VERBATIM) flags = flags or DictationContract.FLAG_VERBATIM
        if (effectiveMode.delivery == INSERT_ENTER) flags = flags or DictationContract.FLAG_INSERT_ACTION
        if (routed.prefixSpanCodepoints != null) flags = flags or DictationContract.FLAG_DECISION_APPLIED
        deliver(session.callback) {
            it.result(session.sessionId, session.nextSeq(), raw, payload, effectiveMode.id, flags)
        }
        session.callback.unlink()
        if (active === session) active = null
    }

    private fun maybePromoteToStaged(session: Session, raw: String): StagedTake? {
        val routed = catalog.route(raw, session.startMode, secure = false)
        val routedMode = routed.mode?.let(catalog::mode) ?: session.startMode
        val hasTrailing = routedMode.behavior != VERBATIM &&
            catalog.instructions.split(raw, routedMode.language).matched
        if (routedMode.processingDelivery != STAGED && !hasTrailing) return null
        return StagedTake(catalog, session.startMode, "ipc-${session.sessionId}", isPowerSaver()).apply {
            beginSegment()
        }
    }

    private fun emitStagedResult(session: Session, staged: StagedTake) {
        val mode = staged.mode
        var flags = DictationContract.FLAG_STAGED
        if (mode.delivery == INSERT_ENTER) flags = flags or DictationContract.FLAG_INSERT_ACTION
        if (!staged.showingProcessed) flags = flags or DictationContract.FLAG_SHOWING_RAW
        if (staged.decision != null) flags = flags or DictationContract.FLAG_DECISION_APPLIED
        if (mode.behavior == VERBATIM) flags = flags or DictationContract.FLAG_VERBATIM
        val rawText = staged.draft.rawText()
        val display = if (staged.showingProcessed) {
            staged.proposal?.text ?: staged.draft.payloadText()
        } else {
            staged.draft.payloadText()
        }
        deliver(session.callback) {
            it.result(session.sessionId, session.nextSeq(), rawText, display, mode.id, flags)
        }
    }

    private fun abandon(session: Session) {
        session.cancelDrainTimer?.invoke()
        session.cancelDrainTimer = null
        if (active === session) active = null
        session.callback.unlink()
        if (session.phase == Phase.CAPTURING) {
            session.phase = Phase.FINALIZING
            session.take.stop(transcribe = false)
        }
    }

    private fun clearAndError(session: Session, code: Int, message: String) {
        deliver(session.callback) { it.error(session.sessionId, code, message) }
        session.callback.unlink()
        if (active === session) active = null
    }

    private fun deliver(callback: CallbackSink, action: (CallbackSink) -> Unit) {
        runCatching { action(callback) }
    }

    companion object {
        private const val STAGED = "staged"
        private const val VERBATIM = "verbatim"
        private const val INSERT_ENTER = "insert_enter"
        internal const val DRAIN_TIMEOUT_MS = 500L
    }
}
