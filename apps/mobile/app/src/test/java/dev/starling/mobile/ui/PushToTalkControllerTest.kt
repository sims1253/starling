package dev.starling.mobile.ui

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PushToTalkControllerTest {
    @Test
    fun holdingPastThresholdStartsOnDownAndStopsOnRelease() {
        val ptt = PushToTalkController(tapToggleMs = 250L)
        var recording = false
        var starts = 0
        var stops = 0
        val holdStates = mutableListOf<Boolean>()

        ptt.onTouch(
            action = PushToTalkController.Action.DOWN,
            eventTimeMs = 1_000L,
            isRecording = recording,
            onStart = {
                starts++
                recording = true
                true
            },
            onStop = {
                stops++
                recording = false
            },
            onHoldChanged = { holdStates += it },
        )
        assertTrue(recording)
        assertTrue(ptt.isHolding)
        assertEquals(1, starts)
        assertEquals(0, stops)

        ptt.onTouch(
            action = PushToTalkController.Action.UP,
            eventTimeMs = 1_600L,
            isRecording = recording,
            onStart = { true },
            onStop = {
                stops++
                recording = false
            },
            onHoldChanged = { holdStates += it },
        )
        assertFalse(recording)
        assertFalse(ptt.isHolding)
        assertEquals(1, stops)
        assertEquals(listOf(true, false), holdStates)
    }

    @Test
    fun quickTapKeepsRecordingHandsFreeUntilNextTap() {
        val ptt = PushToTalkController(tapToggleMs = 250L)
        var recording = false
        var stops = 0

        ptt.onTouch(
            PushToTalkController.Action.DOWN,
            eventTimeMs = 1_000L,
            isRecording = recording,
            onStart = {
                recording = true
                true
            },
            onStop = { stops++ },
        )
        ptt.onTouch(
            PushToTalkController.Action.UP,
            eventTimeMs = 1_120L,
            isRecording = recording,
            onStart = { true },
            onStop = { stops++ },
        )
        assertTrue(recording)
        assertFalse(ptt.isHolding)
        assertEquals(0, stops)

        // Second tap stops the hands-free recording on release.
        ptt.onTouch(
            PushToTalkController.Action.DOWN,
            eventTimeMs = 5_000L,
            isRecording = recording,
            onStart = { throw AssertionError("must not start while recording") },
            onStop = { stops++ },
        )
        assertEquals(0, stops)
        ptt.onTouch(
            PushToTalkController.Action.UP,
            eventTimeMs = 5_080L,
            isRecording = recording,
            onStart = { true },
            onStop = {
                stops++
                recording = false
            },
        )
        assertFalse(recording)
        assertEquals(1, stops)
    }

    @Test
    fun cancelledHoldStopsRecordingSoMicIsNeverStuckOpen() {
        val ptt = PushToTalkController(tapToggleMs = 250L)
        var recording = false
        var stops = 0

        ptt.onTouch(
            PushToTalkController.Action.DOWN,
            eventTimeMs = 1_000L,
            isRecording = recording,
            onStart = {
                recording = true
                true
            },
            onStop = { stops++ },
        )
        ptt.onTouch(
            PushToTalkController.Action.CANCEL,
            eventTimeMs = 1_050L,
            isRecording = recording,
            onStart = { true },
            onStop = {
                stops++
                recording = false
            },
        )
        assertFalse(recording)
        assertFalse(ptt.isHolding)
        assertEquals(1, stops)
    }

    @Test
    fun refusedStartDoesNotEnterHoldingOrCallStopOnUp() {
        val ptt = PushToTalkController(tapToggleMs = 250L)
        var stops = 0

        ptt.onTouch(
            PushToTalkController.Action.DOWN,
            eventTimeMs = 1_000L,
            isRecording = false,
            onStart = { false },
            onStop = { stops++ },
        )
        assertFalse(ptt.isHolding)

        ptt.onTouch(
            PushToTalkController.Action.UP,
            eventTimeMs = 2_000L,
            isRecording = false,
            onStart = { true },
            onStop = { stops++ },
        )
        assertEquals(0, stops)
    }

    @Test
    fun externalResetClearsHoldingState() {
        val ptt = PushToTalkController(tapToggleMs = 250L)
        var stops = 0
        val holdStates = mutableListOf<Boolean>()

        ptt.onTouch(
            PushToTalkController.Action.DOWN,
            eventTimeMs = 1_000L,
            isRecording = false,
            onStart = { true },
            onStop = { stops++ },
            onHoldChanged = { holdStates += it },
        )
        ptt.reset(onHoldChanged = { holdStates += it })
        assertFalse(ptt.isHolding)

        ptt.onTouch(
            PushToTalkController.Action.UP,
            eventTimeMs = 2_000L,
            isRecording = false,
            onStart = { true },
            onStop = { stops++ },
        )
        assertEquals(0, stops)
        assertEquals(listOf(true, false), holdStates)
    }
}
