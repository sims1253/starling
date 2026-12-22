package dev.starling.mobile.audio

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CaptureStopPolicyTest {
    @Test
    fun settleMapsWrittenBytesToTheExactDuration() {
        val oneSecond = CaptureStopPolicy.settle(error = null, bytes = 32_000, cappedAtLimit = false)

        val completed = oneSecond as CaptureResult.Completed
        assertEquals(1.0, completed.durationSeconds, 0.0)
        assertFalse(completed.cappedAtLimit)
    }

    @Test
    fun settleReportsPartialSecondsWithoutRounding() {
        val completed = CaptureStopPolicy.settle(error = null, bytes = 15_999, cappedAtLimit = false)
            as CaptureResult.Completed

        assertEquals(15_999.0 / 32_000, completed.durationSeconds, 0.0)
    }

    @Test
    fun settlePropagatesTheCapFlagLikeACompletion() {
        val capped = CaptureStopPolicy.settle(error = null, bytes = 1, cappedAtLimit = true)
            as CaptureResult.Completed

        assertTrue(capped.cappedAtLimit)
    }

    @Test
    fun settleSurfacesAWorkerErrorOverTheCapturedAudio() {
        val failed = CaptureStopPolicy.settle(
            error = "Unable to finalize the WAV recording",
            bytes = 32_000,
            cappedAtLimit = true,
        ) as CaptureResult.Failed

        assertEquals("Unable to finalize the WAV recording", failed.message)
    }
}
