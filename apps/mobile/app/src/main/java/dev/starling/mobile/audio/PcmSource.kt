package dev.starling.mobile.audio

import android.media.AudioRecord
import android.os.ParcelFileDescriptor
import android.system.ErrnoException
import android.system.Os
import android.system.OsConstants
import android.system.StructPollfd
import android.util.Log
import java.io.File
import java.io.FileInputStream
import java.io.IOException
import java.io.InputStream

/**
 * Where a capture reads its 16 kHz mono PCM16 from: the microphone, or in
 * debug builds a test WAV standing in for it ([debugSource]). The calls
 * follow [AudioRecord]'s: [read] blocks for audio and returns a byte count
 * or a negative AudioRecord error code; [stop] makes a blocked read return.
 */
internal interface PcmSource {
    fun start()
    fun read(buffer: ByteArray, count: Int): Int
    fun stop()
    fun release()

    companion object {
        /** Clean end-of-stream sentinel, distinct from AudioRecord negative error codes (-1..-6). */
        const val EOF = Int.MIN_VALUE

        /**
         * Debug builds only (StarlingApplication sets it): a stand-in for the
         * microphone, consulted at every capture start; null opens the mic.
         * Every entry point captures through [AudioCapture], so a device test
         * can drive the app, the keyboard and the recognizer with the same
         * audio without a speaker next to the phone.
         */
        @Volatile
        var debugSource: (() -> PcmSource?)? = null
    }
}

/**
 * Reads 16 kHz mono little-endian PCM16 from a pipe or stream (such as the
 * read end of a keyboard's `ParcelFileDescriptor.createReliablePipe()`).
 * Preserves 2-byte PCM16 sample alignment across arbitrary stream chunk
 * boundaries and translates clean stream closure into [PcmSource.EOF].
 *
 * When [waitForReadable] is provided (always set for Android pipe FDs via
 * `Os.poll`), reads wait in bounded slices and recheck [stopped], so [stop]
 * unblocks promptly even if a stalled writer never closes the write end.
 */
internal class StreamPcmSource(
    private val stream: InputStream,
    private val closeHandle: () -> Unit = { runCatching { stream.close() } },
    /**
     * Polls briefly for readability or hangup: returns `> 0` when ready to
     * read, `0` on poll timeout (recheck [stopped]), or `< 0` on error.
     */
    private val waitForReadable: (() -> Int)? = null,
) : PcmSource {
    @Volatile
    private var stopped = false
    private var hasCarry = false
    private var carryByte: Byte = 0

    override fun start() = Unit

    override fun read(buffer: ByteArray, count: Int): Int {
        if (stopped) return PcmSource.EOF
        val limit = minOf(buffer.size, count)
        if (limit < WavWriter.BYTES_PER_SAMPLE) return 0
        if (waitForReadable != null) {
            while (!stopped) {
                val ready = waitForReadable.invoke()
                if (ready == POLL_EOF) return PcmSource.EOF
                if (ready > 0) break
                if (ready < 0) return if (stopped) PcmSource.EOF else AudioRecord.ERROR_INVALID_OPERATION
            }
            if (stopped) return PcmSource.EOF
        }
        var offset = 0
        if (hasCarry) {
            buffer[0] = carryByte
            hasCarry = false
            offset = 1
        }
        val n = try {
            stream.read(buffer, offset, limit - offset)
        } catch (e: IOException) {
            if (!stopped) runCatching { Log.w(TAG, "PCM pipe read failed: ${e.message}") }
            return if (stopped) PcmSource.EOF else AudioRecord.ERROR_INVALID_OPERATION
        }
        if (n < 0) {
            return PcmSource.EOF
        }
        val total = offset + n
        if (total == 0) return 0
        if (total % WavWriter.BYTES_PER_SAMPLE != 0) {
            carryByte = buffer[total - 1]
            hasCarry = true
            return total - 1
        }
        return total
    }

    override fun stop() {
        stopped = true
        closeHandle()
    }

    override fun release() {
        stopped = true
        closeHandle()
    }

    companion object {
        private const val TAG = "StarlingPcm"
        private const val POLL_TIMEOUT_MS = 50
        internal const val POLL_EOF = 2

        fun fromParcelFileDescriptor(pfd: ParcelFileDescriptor): StreamPcmSource {
            val fd = pfd.fileDescriptor
            // Use FileInputStream directly rather than AutoCloseInputStream: on a
            // reliable pipe whose read copy was closed by the sender after Binder
            // transfer, AutoCloseInputStream.read() invokes checkError() at EOF
            // and throws IOException instead of returning -1.
            val stream = FileInputStream(fd)
            val pollEvents = OsConstants.POLLIN.toShort()
            return StreamPcmSource(
                stream = stream,
                closeHandle = {
                    runCatching { stream.close() }
                    runCatching { pfd.close() }
                },
                waitForReadable = {
                    val p = StructPollfd().apply {
                        this.fd = fd
                        events = pollEvents
                    }
                    try {
                        val rc = Os.poll(arrayOf(p), POLL_TIMEOUT_MS)
                        if (rc <= 0) {
                            0
                        } else {
                            val revents = p.revents.toInt()
                            when {
                                (revents and OsConstants.POLLIN) != 0 -> 1
                                (revents and OsConstants.POLLHUP) != 0 -> POLL_EOF
                                else -> {
                                    runCatching { Log.w(TAG, "PCM pipe poll revents=0x${revents.toString(16)}") }
                                    -1
                                }
                            }
                        }
                    } catch (e: ErrnoException) {
                        if (e.errno == OsConstants.EINTR) {
                            0
                        } else {
                            runCatching { Log.w(TAG, "PCM pipe poll errno=${e.errno}: ${e.message}") }
                            -1
                        }
                    }
                },
            )
        }
    }
}

internal class MicrophoneSource(private val audioRecord: AudioRecord) : PcmSource {
    override fun start() = audioRecord.startRecording()

    override fun read(buffer: ByteArray, count: Int): Int =
        audioRecord.read(buffer, 0, count, AudioRecord.READ_BLOCKING)

    override fun stop() = audioRecord.stop()

    override fun release() = audioRecord.release()
}

/**
 * Plays a PCM16 mono 16 kHz WAV in a loop at real-time pace, as if it were
 * spoken into the microphone: [read] returns audio no faster than the wall
 * clock allows, so captures, live streaming and their timing behave as
 * with a real take. Test hook only (see [PcmSource.debugSource]).
 */
internal class LoopingWavSource(
    private val pcm: ByteArray,
    private val nanoTime: () -> Long = System::nanoTime,
    private val sleep: (Long) -> Unit = Thread::sleep,
) : PcmSource {
    @Volatile
    private var stopped = false
    private var startNanos = 0L
    private var emitted = 0L

    init {
        require(pcm.size >= WavWriter.BYTES_PER_SAMPLE) { "The test WAV has no audio" }
    }

    override fun start() {
        startNanos = nanoTime()
    }

    override fun read(buffer: ByteArray, count: Int): Int {
        val wanted = count - count % WavWriter.BYTES_PER_SAMPLE
        if (wanted <= 0) return 0
        // Due once the wall clock has reached the end of this chunk.
        val dueNanos = startNanos + (emitted + wanted) * NANOS_PER_SECOND / BYTES_PER_SECOND
        while (!stopped) {
            val waitNanos = dueNanos - nanoTime()
            if (waitNanos <= 0) break
            sleep(minOf(waitNanos / 1_000_000 + 1, MAX_SLEEP_MILLIS))
        }
        if (stopped) return 0
        for (i in 0 until wanted) {
            buffer[i] = pcm[((emitted + i) % pcm.size).toInt()]
        }
        emitted += wanted
        return wanted
    }

    override fun stop() {
        stopped = true
    }

    override fun release() {
        stopped = true
    }

    companion object {
        private const val NANOS_PER_SECOND = 1_000_000_000L
        private const val BYTES_PER_SECOND = (WavWriter.SAMPLE_RATE * WavWriter.BYTES_PER_SAMPLE).toLong()
        private const val MAX_SLEEP_MILLIS = 50L

        /** The PCM payload of a 16 kHz mono PCM16 WAV, or null when [file] is not one. */
        fun fromWav(file: File): LoopingWavSource? {
            val decoded = dev.starling.mobile.engine.WavPcm.decodePcm16(file) ?: return null
            if (decoded.sampleRate != WavWriter.SAMPLE_RATE || decoded.pcm.size < WavWriter.BYTES_PER_SAMPLE) return null
            return LoopingWavSource(decoded.pcm)
        }
    }
}
