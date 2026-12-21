package dev.starling.mobile.ui

/**
 * Push-to-talk (hold-to-talk) touch controller with quick-tap hands-free
 * toggle fallback.
 *
 * - Pressing down while idle starts recording immediately.
 * - Releasing after holding for at least [tapToggleMs] stops recording at once
 *   (push-to-talk for short utterances without a second tap).
 * - A quick tap shorter than [tapToggleMs] keeps recording in hands-free mode
 *   until tapped again (for long dictations).
 * - Pressing and releasing while already recording stops the active take.
 * - A cancelled touch (`CANCEL`) while actively holding stops the take so an
 *   interrupted gesture never leaves the microphone open.
 *
 * Kept pure (no Android View dependency) so the gesture state machine is
 * directly unit-testable.
 */
class PushToTalkController(
    private val tapToggleMs: Long = DEFAULT_TAP_TOGGLE_MS,
) {
    enum class Action { DOWN, UP, CANCEL }

    private var holding = false
    private var downTimeMs = 0L
    private var stopOnUp = false

    /** True while the user is actively holding down to record. */
    val isHolding: Boolean get() = holding

    /**
     * Processes a touch event on the record button.
     *
     * [onStart] must return true iff recording actually started (false when
     * blocked by permissions, missing target, or low disk).
     */
    fun onTouch(
        action: Action,
        eventTimeMs: Long,
        isRecording: Boolean,
        onStart: () -> Boolean,
        onStop: () -> Unit,
        onHoldChanged: (Boolean) -> Unit = {},
    ) {
        when (action) {
            Action.DOWN -> {
                if (!isRecording) {
                    stopOnUp = false
                    if (onStart()) {
                        holding = true
                        downTimeMs = eventTimeMs
                        onHoldChanged(true)
                    }
                } else {
                    holding = false
                    stopOnUp = true
                }
            }
            Action.UP -> {
                if (holding) {
                    val heldMs = eventTimeMs - downTimeMs
                    holding = false
                    onHoldChanged(false)
                    if (heldMs >= tapToggleMs && isRecording) {
                        onStop()
                    }
                } else if (stopOnUp) {
                    stopOnUp = false
                    if (isRecording) onStop()
                }
            }
            Action.CANCEL -> {
                stopOnUp = false
                if (holding) {
                    holding = false
                    onHoldChanged(false)
                    if (isRecording) onStop()
                }
            }
        }
    }

    /** Clears gesture state when recording ends externally (e.g. notification Stop, disk limit). */
    fun reset(onHoldChanged: (Boolean) -> Unit = {}) {
        stopOnUp = false
        if (holding) {
            holding = false
            onHoldChanged(false)
        }
    }

    companion object {
        /**
         * Presses shorter than this stay in hands-free toggle mode; presses at
         * least this long stop on release. A normal tap is ~60–150 ms; even a
         * single spoken word takes ~400 ms+.
         */
        const val DEFAULT_TAP_TOGGLE_MS = 250L
    }
}
