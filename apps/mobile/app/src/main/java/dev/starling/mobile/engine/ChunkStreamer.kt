package dev.starling.mobile.engine

/**
 * Rolling fixed-window state for on-device live transcription. Port of the
 * native server's ChunkStreamer (cpp/serve/stream_session.cpp, itself a
 * port of python-research-final:src/starling/stream_chunk.py), so on-device partials follow the
 * same window geometry and word stitching as `WS /stream`:
 *
 * - every full [chunkSeconds] window past the finalized boundary is
 *   transcribed once and stitched into the committed words, and the
 *   boundary advances by the window minus [overlapSeconds];
 * - between windows, the live tail (at least [minSeconds] of new audio, at most one
 *   window) is transcribed at most every [partialIntervalSeconds] for a
 *   responsive partial that is never committed, and never more than
 *   [PREVIEW_DUTY] of the time: a model whose previews take longer than the
 *   interval (the LLM models on a phone CPU) would otherwise re-run them back
 *   to back for the whole recording, a battery cost for text that is
 *   replaced a moment later;
 * - [flush] finalizes whatever remains on stop, reusing the last partial's
 *   transcription when it covered exactly the remaining tail (the native
 *   server's exact-tail reuse).
 *
 * One divergence from the server: a null from the [Transcriber] means the
 * on-device engine failed, not "busy, retry later", or that the session
 * cancelled a preview it no longer needs (Stop brought newer audio). The
 * session abandons the stream on the first failure (the saved WAV then goes
 * through the batch path), so [flush] makes a single attempt instead of
 * bounded busy retries; a cancelled preview just yields no partial.
 *
 * Not thread-safe; the owning session drives it from one worker thread.
 */
class ChunkStreamer(
    sampleRate: Int = SAMPLE_RATE,
    chunkSeconds: Double = CHUNK_SECONDS,
    overlapSeconds: Double = OVERLAP_SECONDS,
    val minSeconds: Double = MIN_SECONDS,
    val partialIntervalSeconds: Double = PARTIAL_INTERVAL_SECONDS,
    /** Measures how long a preview took (seconds, any monotonic origin). */
    private val clock: () -> Double = { System.nanoTime() / 1e9 },
) {
    /** Why the streamer transcribes audio; named like the server's call ledger kinds. */
    enum class CallKind(val label: String) {
        /** A full window committed while recording (or while catching up). */
        WINDOW("window"),

        /** The live tail, for a partial that is never committed. */
        PREVIEW("preview"),

        /** A full window committed by [flush]. */
        FLUSH_WINDOW("flush_window"),

        /** The remaining tail committed by [flush]. */
        FLUSH_TAIL("flush_tail"),
    }

    /**
     * Transcribes `samples[start until start + length]` for [kind]; null when
     * the engine failed or (previews only) the session cancelled the call.
     */
    fun interface Transcriber {
        fun transcribe(samples: FloatArray, start: Int, length: Int, kind: CallKind): String?
    }

    private val chunk: Int
    private val advance: Int
    private val min: Int
    private val maxOverlapWords: Int
    private val expectedOverlapWords: Double
    private var committed: List<String> = emptyList()
    // Exclusive end of the last successful commit. The next window starts
    // earlier (boundary) so it can use the overlap as context.
    private var coveredEnd = 0
    private var lastEmit = Double.NEGATIVE_INFINITY

    // How long the last preview took: the next one waits at least
    // lastPreviewCost / PREVIEW_DUTY after it started.
    private var lastPreviewCost = 0.0

    // The last successful preview: `samples[start until start + length]`
    // transcribed to [text]. Valid while no window was finalized since.
    private class Tail(var start: Int, val length: Int, val text: String)
    private var lastTail: Tail? = null

    /** Whether the last [flush] reused the last preview instead of transcribing the tail. */
    var flushReusedTail: Boolean = false
        private set

    /** Samples in one window: a buffer that holds this much always lets [catchUp] progress. */
    val windowSamples: Int
        get() = chunk

    /** Sample index up to which audio is finalized; audio before it can be dropped. */
    var boundary: Int = 0
        private set

    init {
        require(sampleRate > 0) { "sampleRate must be positive" }
        require(chunkSeconds > 0.0 && chunkSeconds.isFinite()) { "chunkSeconds must be positive" }
        require(overlapSeconds >= 0.0 && overlapSeconds < chunkSeconds) { "overlap must be in [0, chunk)" }
        require(minSeconds >= 0.0 && minSeconds <= chunkSeconds) { "minSeconds must be in [0, chunk]" }
        require(partialIntervalSeconds >= 0.0) { "partialIntervalSeconds must be nonnegative" }
        chunk = maxOf(1, (chunkSeconds * sampleRate).toInt())
        // The server caps the overlap at half a window; kept for identical geometry.
        val overlap = (minOf(overlapSeconds, chunkSeconds * 0.5) * sampleRate).toInt()
        advance = maxOf(1, chunk - overlap)
        min = (minSeconds * sampleRate).toInt()
        maxOverlapWords = maxOf(8, (overlapSeconds * 6).toInt() + 6)
        // Typical speech rate (~3 words/s) for the #357 periodic-repeat clamp.
        expectedOverlapWords = overlapSeconds * 3.0
    }

    /**
     * Advances the stream over `samples[0 until size]` at time [now]
     * (seconds, any monotonic origin). Finalizes full windows, then
     * (throttled) transcribes the live tail. Returns the full text to show
     * as a partial, or null when there is nothing new to show.
     */
    fun step(samples: FloatArray, size: Int, now: Double, tx: Transcriber): String? {
        val finalized = finalizeFullWindows(samples, size, tx, CallKind.WINDOW)
        val committedText: String? = if (finalized) join(committed) else null

        val tailLength = size - boundary
        // A full window is still waiting: it failed, and the session stops.
        if (tailLength >= chunk) return committedText
        val throttled = (now - lastEmit) < maxOf(partialIntervalSeconds, lastPreviewCost / PREVIEW_DUTY)
        val fresh = size - coveredEnd
        if (throttled || fresh <= 0 || fresh < min) return committedText

        val started = clock()
        val text = tx.transcribe(samples, boundary, tailLength, CallKind.PREVIEW) ?: return committedText
        lastPreviewCost = maxOf(0.0, clock() - started)
        // Only a successful preview starts the throttle interval.
        lastEmit = now
        lastTail = Tail(boundary, tailLength, text)
        return join(ChunkedTranscription.stitchWords(committed, split(text), maxOverlapWords, expectedOverlap = expectedOverlapWords))
    }

    /**
     * Finalizes the full windows of `samples[0 until size]` without a tail
     * partial, for a session reading back a backlog it is behind on. Returns
     * the committed text when a window was finalized, else null.
     */
    fun catchUp(samples: FloatArray, size: Int, tx: Transcriber): String? =
        if (finalizeFullWindows(samples, size, tx, CallKind.WINDOW)) join(committed) else null

    /**
     * Finalizes all remaining audio; the full text, or null when the engine
     * failed. [reuseTail] false forbids reusing the last preview (its engine
     * is no longer the one transcribing).
     */
    fun flush(samples: FloatArray, size: Int, tx: Transcriber, reuseTail: Boolean = true): String? {
        flushReusedTail = false
        finalizeFullWindows(samples, size, tx, CallKind.FLUSH_WINDOW)
        val tailLength = size - boundary
        if (size == coveredEnd) {
            boundary = size
            return join(committed)
        }
        // A full window still in the tail means finalizeFullWindows stopped on
        // an engine failure (it never advances past a failed window).
        if (tailLength >= chunk) return null
        // The same samples (the buffer only grows at its end) through the
        // same engine: the preview's text is what the flush would produce.
        val reuse = lastTail?.takeIf { reuseTail && it.start == boundary && it.length == tailLength }
        flushReusedTail = reuse != null
        val text = reuse?.text ?: tx.transcribe(samples, boundary, tailLength, CallKind.FLUSH_TAIL) ?: return null
        committed = ChunkedTranscription.stitchWords(committed, split(text), maxOverlapWords, expectedOverlap = expectedOverlapWords)
        boundary = size
        coveredEnd = size
        return join(committed)
    }

    /** Shifts the boundary after [dropped] finalized samples left the front of the buffer. */
    fun rebase(dropped: Int) {
        boundary = maxOf(0, boundary - dropped)
        coveredEnd = maxOf(0, coveredEnd - dropped)
        lastTail?.let { tail ->
            tail.start -= dropped
            if (tail.start < 0) lastTail = null
        }
    }

    private fun finalizeFullWindows(samples: FloatArray, size: Int, tx: Transcriber, kind: CallKind): Boolean {
        var did = false
        while (size - boundary >= chunk) {
            val text = tx.transcribe(samples, boundary, chunk, kind) ?: break
            committed = ChunkedTranscription.stitchWords(committed, split(text), maxOverlapWords, expectedOverlap = expectedOverlapWords)
            coveredEnd = boundary + chunk
            boundary += advance
            lastTail = null
            did = true
        }
        return did
    }

    private fun split(text: String): List<String> = text.trim().split(WHITESPACE).filter { it.isNotEmpty() }

    private fun join(words: List<String>): String = words.joinToString(" ")

    companion object {
        const val SAMPLE_RATE = 16_000

        // The server's WS /stream window geometry (docs/native-serving.md).
        const val CHUNK_SECONDS = 12.0
        const val OVERLAP_SECONDS = 3.0

        // Shorter than the server's 5 s / 3 s: there is no network round
        // trip to amortize, and the first words should appear quickly.
        const val MIN_SECONDS = 1.0
        const val PARTIAL_INTERVAL_SECONDS = 1.0

        /** Largest share of the recording time previews may keep the engine busy. */
        const val PREVIEW_DUTY = 0.5

        private val WHITESPACE = Regex("\\s+")
    }
}
