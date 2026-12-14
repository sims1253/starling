package dev.starling.mobile

import android.app.Service
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Binder
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.ParcelFileDescriptor
import android.os.PowerManager
import android.os.Process
import android.util.Log
import dev.starling.dictation.v1.IDictationCallback
import dev.starling.dictation.v1.IDictationService
import dev.starling.mobile.audio.StreamPcmSource
import dev.starling.mobile.dictation.DictationContract
import dev.starling.mobile.dictation.DictationSessionManager
import dev.starling.mobile.storage.DiskLevel
import dev.starling.mobile.transcription.TakeRecorder

/**
 * Signature-protected bound dictation service (`dev.starling.dictation.v1`)
 * for companion keyboards such as Starling Keyboard.
 *
 * The keyboard captures microphone/Bluetooth audio and streams 16 kHz mono
 * little-endian PCM16 through a [ParcelFileDescriptor] pipe; Starling owns
 * the ASR engine, model memory, mode routing/staging, and Saved Recordings.
 * No implicit intent filter is declared: clients bind explicitly and must
 * hold the variant's signature-level `DICTATE` permission.
 */
class DictationService : Service() {
    private val application by lazy { starlingApplication() }
    private val mainHandler = Handler(Looper.getMainLooper())
    private val recorder by lazy { TakeRecorder(this, application.recordings, application.transcription) }
    private val sessions by lazy {
        DictationSessionManager(
            catalog = application.modeCatalog,
            isPowerSaver = { getSystemService(PowerManager::class.java)?.isPowerSaveMode == true },
            checkDiskAvailable = {
                val disk = application.diskBeforeTake()
                if (disk?.level == DiskLevel.CRITICAL) {
                    getString(R.string.disk_full_refused, (disk.availableBytes / 1_000_000).toInt())
                } else {
                    null
                }
            },
            scheduleDrainTimeout = { delayMs, action ->
                val runnable = Runnable { action() }
                mainHandler.postDelayed(runnable, delayMs)
                val cancel: () -> Unit = { mainHandler.removeCallbacks(runnable) }
                cancel
            },
            startTake = { ephemeral, source, onEvent, onEnded ->
                val disk = application.diskBeforeTake()
                recorder.start(
                    ephemeral = ephemeral,
                    attributionContext = this,
                    diskWarned = application.diskWarnedAtStart(disk),
                    onEvent = onEvent,
                    onEnded = onEnded,
                    source = source,
                )
            },
        )
    }

    private fun isAuthorizedCaller(callingUid: Int): Boolean {
        if (callingUid == Process.myUid()) return true
        return packageManager.checkSignatures(Process.myUid(), callingUid) == PackageManager.SIGNATURE_MATCH
    }

    private val binder = object : IDictationService.Stub() {
        override fun getProtocolVersion(): Int = DictationContract.PROTOCOL_VERSION

        override fun getCapabilities(): Int = DictationContract.ALL_CAPABILITIES

        override fun start(
            sessionId: Long,
            pcmRead: ParcelFileDescriptor?,
            mode: String?,
            ephemeral: Boolean,
            callback: IDictationCallback?,
        ) {
            val callingUid = Binder.getCallingUid()
            if (callback == null) {
                runCatching { pcmRead?.close() }
                return
            }
            if (!isAuthorizedCaller(callingUid)) {
                runCatching { pcmRead?.close() }
                runCatching {
                    callback.error(sessionId, DictationContract.ERR_UNAUTHORIZED, "Caller signature mismatch")
                }
                return
            }
            if (pcmRead == null) {
                runCatching {
                    callback.error(sessionId, DictationContract.ERR_CAPTURE, "Missing PCM pipe")
                }
                return
            }
            val source = StreamPcmSource.fromParcelFileDescriptor(pcmRead)
            mainHandler.post {
                val sink = BinderCallbackSink(callingUid, sessionId, callback)
                sessions.start(callingUid, sessionId, source, mode, ephemeral, sink)
            }
        }

        override fun stop(sessionId: Long) {
            val callingUid = Binder.getCallingUid()
            if (!isAuthorizedCaller(callingUid)) return
            mainHandler.post { sessions.stop(callingUid, sessionId) }
        }

        override fun cancel(sessionId: Long) {
            val callingUid = Binder.getCallingUid()
            if (!isAuthorizedCaller(callingUid)) return
            mainHandler.post { sessions.cancel(callingUid, sessionId) }
        }

        override fun edit(sessionId: Long, operation: Int, offset: Int) {
            val callingUid = Binder.getCallingUid()
            if (!isAuthorizedCaller(callingUid)) return
            mainHandler.post { sessions.edit(callingUid, sessionId, operation, offset) }
        }

        override fun finish(sessionId: Long) {
            val callingUid = Binder.getCallingUid()
            if (!isAuthorizedCaller(callingUid)) return
            mainHandler.post { sessions.finish(callingUid, sessionId) }
        }
    }

    override fun onBind(intent: Intent?): IBinder {
        // Warm the active on-device model as soon as a companion keyboard binds,
        // overlapping load/TPU setup with mic open and the Binder handshake.
        application.modelLifetime.preload()
        return binder
    }

    override fun onDestroy() {
        mainHandler.post { sessions.teardown() }
        super.onDestroy()
    }

    private inner class BinderCallbackSink(
        private val callingUid: Int,
        private val sessionId: Long,
        private val callback: IDictationCallback,
    ) : DictationSessionManager.CallbackSink {
        private val recipient = IBinder.DeathRecipient {
            mainHandler.post { sessions.onClientDied(callingUid, sessionId) }
        }
        private var linked = false

        init {
            linked = runCatching {
                callback.asBinder().linkToDeath(recipient, 0)
                true
            }.getOrDefault(false)
        }

        override fun ready(sessionId: Long) = callback.ready(sessionId)

        override fun partial(sessionId: Long, sequence: Long, text: String, delivery: Int) =
            callback.partial(sessionId, sequence, text, delivery)

        override fun result(
            sessionId: Long,
            sequence: Long,
            raw: String,
            processed: String,
            effectiveMode: String,
            flags: Int,
        ) = callback.result(sessionId, sequence, raw, processed, effectiveMode, flags)

        override fun error(sessionId: Long, code: Int, message: String) =
            callback.error(sessionId, code, message)

        override fun unlink() {
            if (!linked) return
            linked = false
            runCatching { callback.asBinder().unlinkToDeath(recipient, 0) }
                .onFailure { Log.d(TAG, "unlinkToDeath ignored: ${it.message}") }
        }
    }

    companion object {
        private const val TAG = "StarlingDictation"
    }
}
