package dev.starling.mobile.dictation

/**
 * Wire constants for `dev.starling.dictation.v1` (`IDictationService` /
 * `IDictationCallback`). Shared as MIT so companion keyboards vendor the
 * exact values without depending on Starling Mobile's implementation.
 */
object DictationContract {
    const val PROTOCOL_VERSION = 1

    const val CAP_STREAMING = 1 shl 0
    const val CAP_EPHEMERAL = 1 shl 1
    const val CAP_STAGING = 1 shl 2
    const val ALL_CAPABILITIES = CAP_STREAMING or CAP_EPHEMERAL or CAP_STAGING

    const val DELIVERY_COMPOSING = 1
    const val DELIVERY_DRAFT = 2
    const val DELIVERY_HELD = 3

    const val FLAG_EPHEMERAL = 1 shl 0
    const val FLAG_STAGED = 1 shl 1
    const val FLAG_INSERT_ACTION = 1 shl 2
    const val FLAG_SHOWING_RAW = 1 shl 3
    const val FLAG_DECISION_APPLIED = 1 shl 4
    const val FLAG_VERBATIM = 1 shl 5

    const val OP_TOGGLE_RAW = 1
    const val OP_SELECT_WORD = 2
    const val OP_DELETE_WORD = 3
    const val OP_UNDO_DECISION = 4
    const val OP_BACK_TO_RAW = 5

    const val ERR_BUSY = 1
    const val ERR_DISK_FULL = 2
    const val ERR_CAPTURE = 3
    const val ERR_TRANSCRIPTION = 4
    const val ERR_INVALID_SESSION = 5
    const val ERR_UNAUTHORIZED = 6
}
