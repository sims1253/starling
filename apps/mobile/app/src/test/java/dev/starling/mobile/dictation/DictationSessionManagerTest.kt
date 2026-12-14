package dev.starling.mobile.dictation

import android.content.Context
import dev.starling.mobile.audio.AudioChunkListener
import dev.starling.mobile.audio.CaptureResult
import dev.starling.mobile.audio.PcmSource
import dev.starling.mobile.data.Recording
import dev.starling.mobile.data.RecordingStatus
import dev.starling.mobile.processing.ModeCatalog
import dev.starling.mobile.processing.ProfilesDocument
import dev.starling.mobile.processing.SpokenCommands
import dev.starling.mobile.processing.SpokenInstructions
import dev.starling.mobile.transcription.StreamEvent
import dev.starling.mobile.transcription.StreamSession
import dev.starling.mobile.transcription.TakeRecorder
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DictationSessionManagerTest {
    private class FakePcmSource : PcmSource {
        var released = false
        override fun start() = Unit
        override fun read(buffer: ByteArray, count: Int): Int = PcmSource.EOF
        override fun stop() = Unit
        override fun release() {
            released = true
        }
    }

    private class RecordingSink : DictationSessionManager.CallbackSink {
        val events = mutableListOf<String>()
        var unlinked = false

        override fun ready(sessionId: Long) {
            events += "ready:$sessionId"
        }

        override fun partial(sessionId: Long, sequence: Long, text: String, delivery: Int) {
            events += "partial:$sessionId:$sequence:$delivery:$text"
        }

        override fun result(
            sessionId: Long,
            sequence: Long,
            raw: String,
            processed: String,
            effectiveMode: String,
            flags: Int,
        ) {
            events += "result:$sessionId:$sequence:$effectiveMode:$flags:$raw|$processed"
        }

        override fun error(sessionId: Long, code: Int, message: String) {
            events += "error:$sessionId:$code:$message"
        }

        override fun unlink() {
            unlinked = true
        }
    }

    private class Harness {
        var nextId = 1
        var deletedIds = mutableListOf<String>()
        var lastOnEvent: ((StreamEvent) -> Unit)? = null
        var lastOnEnded: (() -> Unit)? = null
        var pendingTranscribe: ((Recording) -> Unit)? = null
        var pendingRecording: Recording? = null
        var drainTimerAction: (() -> Unit)? = null
        var drainTimerCancelled = false
        var diskError: String? = null

        private val catalog = loadCatalog()

        private val recorder = TakeRecorder(
            store = object : TakeRecorder.AudioStore {
                override fun create(ephemeral: Boolean): Recording {
                    val id = "rec-${nextId++}"
                    return Recording(id, 0L, "$id.wav", RecordingStatus.RECORDING)
                }
                override fun partial(recording: Recording): File = File("/tmp/${recording.id}.wav")
                override fun commit(recording: Recording, duration: Double): Recording =
                    recording.copy(durationSeconds = duration, status = RecordingStatus.TRANSCRIBING)
                override fun salvage(recording: Recording, message: String) = Unit
                override fun delete(recording: Recording) {
                    deletedIds += recording.id
                }
            },
            transcription = object : TakeRecorder.Transcriber {
                override fun begin(audio: File, events: (StreamEvent) -> Unit): StreamSession? = null
                override fun finish(session: StreamSession, recording: Recording, done: (Recording) -> Unit): Boolean = false
                override fun transcribe(recording: Recording, done: (Recording) -> Unit): Boolean {
                    pendingRecording = recording
                    pendingTranscribe = done
                    return true
                }
            },
            capture = object : TakeRecorder.Capture {
                override fun start(
                    attributionContext: Context?,
                    output: File,
                    chunks: AudioChunkListener?,
                    ended: () -> Unit,
                    diskWarned: Boolean,
                    diskLow: (Long) -> Unit,
                    source: PcmSource?,
                ): String? = null

                override fun stop(done: (CaptureResult) -> Unit) {
                    done(CaptureResult.Completed(durationSeconds = 1.5))
                }
            },
        )

        val manager = DictationSessionManager(
            catalog = catalog,
            checkDiskAvailable = { diskError },
            scheduleDrainTimeout = { _, action ->
                drainTimerAction = action
                { drainTimerCancelled = true; drainTimerAction = null }
            },
            startTake = { ephemeral, source, onEvent, onEnded ->
                lastOnEvent = onEvent
                lastOnEnded = onEnded
                recorder.start(ephemeral = ephemeral, onEvent = onEvent, onEnded = onEnded, source = source)
            },
        )

        fun completeTranscription(text: String) {
            val rec = pendingRecording!!
            val done = pendingTranscribe!!
            pendingRecording = null
            pendingTranscribe = null
            done(rec.copy(status = RecordingStatus.TRANSCRIBED, rawTranscript = text))
        }

        private fun loadCatalog(): ModeCatalog {
            val assets = File("src/main/assets")
            val profiles = ProfilesDocument.parse(File(assets, "modes/android-profiles.json").readText())
            val contracts = File(System.getProperty("starling.contracts") ?: "../../packages/contracts")
            val commands = SpokenCommands(File(contracts, "mode-routing/spoken-commands.json").readText())
            val instructions = SpokenInstructions(
                File(contracts, "mode-routing/spoken-instructions.json").readText(),
                commands,
            )
            return ModeCatalog(profiles, commands, instructions)
        }
    }

    @Test
    fun directSessionDrainsToEofAndDeliversPartialsAndFinal() {
        val h = Harness()
        val sink = RecordingSink()
        h.manager.start(callerUid = 1001, sessionId = 10L, source = FakePcmSource(), requestedModeId = "direct", ephemeral = false, callback = sink)
        assertEquals(listOf("ready:10"), sink.events)

        h.lastOnEvent?.invoke(StreamEvent.Partial("Hallo Welt"))
        h.manager.stop(callerUid = 1001, sessionId = 10L)
        // Waiting for pipe EOF before finalizing.
        assertTrue(h.pendingTranscribe == null)
        assertTrue(h.drainTimerAction != null)

        // Pipe reaches clean EOF -> cancels drain timer and finalizes.
        h.lastOnEnded?.invoke()
        assertTrue(h.drainTimerCancelled)
        h.completeTranscription("Hallo Welt.")

        assertEquals(
            listOf(
                "ready:10",
                "partial:10:1:${DictationContract.DELIVERY_COMPOSING}:Hallo Welt",
                "result:10:2:direct:0:Hallo Welt.|Hallo Welt.",
            ),
            sink.events,
        )
        assertTrue(sink.unlinked)
    }

    @Test
    fun stopDrainTimeoutFinalizesIfWriterNeverClosesPipe() {
        val h = Harness()
        val sink = RecordingSink()
        h.manager.start(1001, 11L, FakePcmSource(), "direct", false, sink)
        h.manager.stop(1001, 11L)
        h.drainTimerAction!!.invoke()
        h.completeTranscription("Timeout final")
        assertTrue(sink.events.last().startsWith("result:11:1:direct:0:Timeout final|Timeout final"))
    }

    @Test
    fun busySessionRejectsSecondCallerAndForeignUidCannotStop() {
        val h = Harness()
        val sink1 = RecordingSink()
        val sink2 = RecordingSink()
        val src2 = FakePcmSource()

        h.manager.start(1001, 1L, FakePcmSource(), "direct", false, sink1)
        h.manager.start(1002, 2L, src2, "direct", false, sink2)

        assertTrue(src2.released)
        assertEquals(listOf("error:2:${DictationContract.ERR_BUSY}:Another dictation session is active"), sink2.events)

        // Foreign UID cannot stop or cancel session 1.
        h.manager.stop(1002, 1L)
        h.manager.cancel(1002, 1L)
        assertFalse(sink1.unlinked)

        // Client death cleans up session 1.
        h.manager.onClientDied(1001, 1L)
        assertTrue(sink1.unlinked)
    }

    @Test
    fun ephemeralSessionForcesDirectVerbatimAndDeletesRecording() {
        val h = Harness()
        val sink = RecordingSink()
        h.manager.start(1001, 20L, FakePcmSource(), "draft", ephemeral = true, callback = sink)
        h.lastOnEnded?.invoke()
        h.completeTranscription("secret comma password")

        val expectedFlags = DictationContract.FLAG_EPHEMERAL or DictationContract.FLAG_VERBATIM
        assertEquals(
            listOf(
                "ready:20",
                "result:20:1:direct:$expectedFlags:secret comma password|secret comma password",
            ),
            sink.events,
        )
        assertEquals(listOf("rec-1"), h.deletedIds)
    }

    @Test
    fun draftModeSupportsToggleRawAndWordDeletion() {
        val h = Harness()
        val sink = RecordingSink()
        h.manager.start(1001, 30L, FakePcmSource(), "draft", ephemeral = false, callback = sink)
        h.lastOnEvent?.invoke(StreamEvent.Partial("hello comma world"))
        h.lastOnEnded?.invoke()
        h.completeTranscription("hello comma world")

        assertTrue(sink.events.any { it.contains(":${DictationContract.DELIVERY_DRAFT}:") })
        val settled = sink.events.last()
        assertTrue(settled.startsWith("result:30:2:draft:"))
        assertTrue(settled.endsWith("hello comma world|hello, world"))

        h.manager.edit(1001, 30L, DictationContract.OP_TOGGLE_RAW, 0)
        assertTrue(sink.events.last().endsWith("hello comma world|hello comma world"))

        h.manager.finish(1001, 30L)
        assertTrue(sink.unlinked)
    }
}
