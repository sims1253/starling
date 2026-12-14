package dev.starling.mobile.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Window geometry and stitching of the on-device streamer. A 10 Hz "sample
 * rate" keeps the arithmetic readable: a 12 s window is 120 samples.
 */
class ChunkStreamerTest {
    private val rate = 10

    /** Records every call and answers with the words assigned to each second of audio. */
    private class ScriptedTranscriber(private val rate: Int, private val wordsPerSecond: (Int) -> String) :
        ChunkStreamer.Transcriber {
        val calls = mutableListOf<Pair<Int, Int>>()
        var failing = false

        val kinds = mutableListOf<ChunkStreamer.CallKind>()

        override fun transcribe(samples: FloatArray, start: Int, length: Int, kind: ChunkStreamer.CallKind): String? {
            calls += start to length
            kinds += kind
            if (failing) return null
            return (start / rate until (start + length) / rate).joinToString(" ") { wordsPerSecond(it) }
        }
    }

    private fun streamer() = ChunkStreamer(
        sampleRate = rate,
        chunkSeconds = 12.0,
        overlapSeconds = 3.0,
        minSeconds = 1.0,
        partialIntervalSeconds = 1.0,
    )

    @Test
    fun tailIsTranscribedForAPartialOnceItReachesTheMinimum() {
        val streamer = streamer()
        val tx = ScriptedTranscriber(rate) { "w$it" }
        val samples = FloatArray(300)

        assertNull(streamer.step(samples, 5, now = 0.0, tx = tx))
        assertEquals("w0 w1", streamer.step(samples, 20, now = 1.0, tx = tx))
        assertEquals(listOf(0 to 20), tx.calls)
    }

    @Test
    fun partialsAreThrottledByTheInterval() {
        val streamer = streamer()
        val tx = ScriptedTranscriber(rate) { "w$it" }
        val samples = FloatArray(300)

        assertEquals("w0 w1", streamer.step(samples, 20, now = 10.0, tx = tx))
        assertNull(streamer.step(samples, 30, now = 10.5, tx = tx))
        assertEquals("w0 w1 w2 w3", streamer.step(samples, 40, now = 11.0, tx = tx))
    }

    @Test
    fun slowPreviewsAreSpacedToTheDutyCycle() {
        // Each preview takes 3 s of engine time: with a 50 % duty cap the next
        // one may start 6 s after the last started, not after the 1 s interval.
        var clock = 0.0
        val streamer = ChunkStreamer(
            sampleRate = rate,
            minSeconds = 1.0,
            partialIntervalSeconds = 1.0,
            clock = { clock },
        )
        val tx = object : ChunkStreamer.Transcriber {
            var calls = 0
            override fun transcribe(samples: FloatArray, start: Int, length: Int, kind: ChunkStreamer.CallKind): String {
                calls++
                clock += 3.0
                return "w"
            }
        }
        val samples = FloatArray(300)

        assertEquals("w", streamer.step(samples, 20, now = 0.0, tx = tx))
        assertNull(streamer.step(samples, 30, now = 3.0, tx = tx))
        assertNull(streamer.step(samples, 40, now = 5.9, tx = tx))
        assertEquals("w", streamer.step(samples, 60, now = 6.0, tx = tx))
        assertEquals(2, tx.calls)
    }

    @Test
    fun fullWindowsAreFinalizedAndStitchedAcrossTheOverlap() {
        val streamer = streamer()
        val tx = ScriptedTranscriber(rate) { "w$it" }
        val samples = FloatArray(300)

        // 25 s: windows [0, 12) and [9, 21) finalize; the 4 s tail [18, 25) is the partial.
        val text = streamer.step(samples, 250, now = 0.0, tx = tx)

        assertEquals((0 until 25).joinToString(" ") { "w$it" }, text)
        assertEquals(listOf(0 to 120, 90 to 120, 180 to 70), tx.calls)
        assertEquals(180, streamer.boundary)
    }

    @Test
    fun flushFinalizesTheRemainderAndRebaseKeepsTheBoundaryAligned() {
        val streamer = streamer()
        val tx = ScriptedTranscriber(rate) { "w$it" }
        val samples = FloatArray(300)
        streamer.step(samples, 150, now = 0.0, tx = tx)
        assertEquals(90, streamer.boundary)

        // The owner dropped the 90 finalized samples from the buffer front.
        streamer.rebase(90)
        assertEquals(0, streamer.boundary)
        val tail = ScriptedTranscriber(rate) { "w${it + 9}" }

        assertEquals((0 until 16).joinToString(" ") { "w$it" }, streamer.flush(samples, 70, tail))
        assertEquals(listOf(0 to 70), tail.calls)
    }

    @Test
    fun callsAreLabelledWithTheirKind() {
        val streamer = streamer()
        val tx = ScriptedTranscriber(rate) { "w$it" }
        val samples = FloatArray(300)
        streamer.step(samples, 130, now = 0.0, tx = tx)
        streamer.flush(samples, 250, tx)

        assertEquals(
            listOf(
                ChunkStreamer.CallKind.WINDOW,
                ChunkStreamer.CallKind.PREVIEW,
                ChunkStreamer.CallKind.FLUSH_WINDOW,
                ChunkStreamer.CallKind.FLUSH_TAIL,
            ),
            tx.kinds,
        )
    }

    @Test
    fun flushReusesAPreviewOfExactlyTheRemainingTail() {
        val streamer = streamer()
        val tx = ScriptedTranscriber(rate) { "w$it" }
        val samples = FloatArray(300)
        assertEquals("w0 w1 w2 w3", streamer.step(samples, 40, now = 0.0, tx = tx))

        assertEquals("w0 w1 w2 w3", streamer.flush(samples, 40, tx))
        assertTrue(streamer.flushReusedTail)
        assertEquals(listOf(0 to 40), tx.calls)
    }

    @Test
    fun newFinalSamplesAreTranscribedInsteadOfReusingThePreview() {
        val streamer = streamer()
        val tx = ScriptedTranscriber(rate) { "w$it" }
        val samples = FloatArray(300)
        streamer.step(samples, 40, now = 0.0, tx = tx)

        assertEquals("w0 w1 w2 w3 w4", streamer.flush(samples, 50, tx))
        assertFalse(streamer.flushReusedTail)
        assertEquals(listOf(0 to 40, 0 to 50), tx.calls)
    }

    @Test
    fun aPreviewIsNotReusedOnceAWindowWasFinalizedAfterIt() {
        val streamer = streamer()
        val tx = ScriptedTranscriber(rate) { "w$it" }
        val samples = FloatArray(300)
        // Preview [0, 40); the flush finalizes [0, 120) and its tail [90, 130)
        // has the old preview's length but different audio.
        streamer.step(samples, 40, now = 0.0, tx = tx)
        streamer.flush(samples, 130, tx)

        assertFalse(streamer.flushReusedTail)
        assertEquals(listOf(0 to 40, 0 to 120, 90 to 40), tx.calls)
    }

    @Test
    fun aRebasedPreviewOfTheTailIsStillReused() {
        val streamer = streamer()
        val tx = ScriptedTranscriber(rate) { "w$it" }
        val samples = FloatArray(300)
        // Window [0, 120) finalizes and the tail [90, 130) is previewed; the
        // owner then drops the 90 finalized samples.
        streamer.step(samples, 130, now = 0.0, tx = tx)
        streamer.rebase(90)
        tx.calls.clear()

        streamer.flush(samples, 40, tx)
        assertTrue(streamer.flushReusedTail)
        assertEquals(emptyList<Pair<Int, Int>>(), tx.calls)
    }

    @Test
    fun commitShowsTextImmediatelyAndRequiresOneFreshSecondForPreview() {
        val streamer = streamer()
        val tx = ScriptedTranscriber(rate) { "w$it" }
        val samples = FloatArray(130)
        val committed = (0 until 12).joinToString(" ") { "w$it" }

        assertEquals(committed, streamer.step(samples, 120, 0.0, tx))
        assertEquals(90, streamer.boundary)
        assertNull(streamer.step(samples, 129, 2.0, tx))
        assertEquals("$committed w12", streamer.step(samples, 130, 2.1, tx))
        assertEquals(listOf(0 to 120, 90 to 40), tx.calls)
    }

    @Test
    fun commitDoesNotBypassOrRestartPreviewThrottle() {
        val streamer = streamer()
        val tx = ScriptedTranscriber(rate) { "w$it" }
        val samples = FloatArray(140)
        streamer.step(samples, 110, 0.0, tx)
        val committed = (0 until 12).joinToString(" ") { "w$it" }
        assertEquals(committed, streamer.step(samples, 130, 0.5, tx))
        assertEquals(listOf(0 to 110, 0 to 120), tx.calls)
        assertEquals("$committed w12", streamer.step(samples, 130, 1.0, tx))
        assertEquals(ChunkStreamer.CallKind.PREVIEW, tx.kinds.last())
    }

    @Test
    fun slowPreviewDutyLimitSurvivesCatchUpAndRebase() {
        var clock = 0.0
        val streamer = ChunkStreamer(sampleRate = rate, clock = { clock })
        val samples = FloatArray(220)
        val tx = ChunkStreamer.Transcriber { _, _, _, kind ->
            if (kind == ChunkStreamer.CallKind.PREVIEW) clock += 3.0
            kind.label
        }
        assertEquals("preview", streamer.step(samples, 100, 0.0, tx))
        assertEquals("window window", streamer.catchUp(samples, 210, tx))
        streamer.rebase(180)
        assertNull(streamer.step(samples, 40, 5.9, tx))
        assertEquals("window window preview", streamer.step(samples, 40, 6.0, tx))
    }

    @Test
    fun overlapOnlyIsNeverPreviewedOrFlushedEvenAtZeroMinimum() {
        val streamer = ChunkStreamer(sampleRate = rate, minSeconds = 0.0)
        val tx = ScriptedTranscriber(rate) { "w$it" }
        val samples = FloatArray(120)
        val committed = streamer.step(samples, 120, 0.0, tx)
        streamer.rebase(90)
        assertNull(streamer.step(samples, 30, 2.0, tx))
        assertEquals(committed, streamer.flush(samples, 30, tx))
        assertEquals(30, streamer.boundary)
        assertFalse(streamer.flushReusedTail)
        assertEquals(listOf(0 to 120), tx.calls)
    }

    @Test
    fun stopOnAWindowEndNeedsNoSeparateTail() {
        val streamer = streamer()
        val tx = ScriptedTranscriber(rate) { "w$it" }
        val samples = FloatArray(210)
        assertEquals((0 until 21).joinToString(" ") { "w$it" }, streamer.flush(samples, 210, tx))
        assertEquals(listOf(0 to 120, 90 to 120), tx.calls)
        assertEquals(210, streamer.boundary)
    }

    @Test
    fun catchUpAndPartialRebasePreserveEvenOneNewFinalSample() {
        val streamer = streamer()
        val tx = ScriptedTranscriber(rate) { "w$it" }
        val samples = FloatArray(220)
        streamer.catchUp(samples, 211, tx)
        streamer.rebase(100)
        assertNull(streamer.step(samples, 111, 1.0, tx))
        streamer.flush(samples, 111, tx)
        assertEquals(listOf(0 to 120, 90 to 120, 80 to 31), tx.calls)
        assertEquals(ChunkStreamer.CallKind.FLUSH_TAIL, tx.kinds.last())
        assertFalse(streamer.flushReusedTail)
    }

    @Test
    fun failedWindowDoesNotCountAsCovered() {
        val streamer = streamer()
        val tx = ScriptedTranscriber(rate) { "w$it" }.apply { failing = true }
        val samples = FloatArray(120)
        assertNull(streamer.flush(samples, 120, tx))
        tx.failing = false
        assertEquals((0 until 12).joinToString(" ") { "w$it" }, streamer.flush(samples, 120, tx))
        assertEquals(listOf(0 to 120, 0 to 120), tx.calls)
    }

    @Test
    fun emptyAudioFlushesToEmptyText() {
        assertEquals("", streamer().flush(FloatArray(0), 0, ScriptedTranscriber(rate) { "x" }))
    }

    @Test
    fun anEngineFailureDuringFlushIsReported() {
        val tx = ScriptedTranscriber(rate) { "w$it" }.apply { failing = true }

        assertNull(streamer().flush(FloatArray(50), 50, tx))
    }
}
