// Copyright 2026 The Starling Authors. MIT License.
package dev.starling.dictation.v1;

/**
 * Callbacks from Starling Mobile to a bound companion keyboard for one
 * dictation session. All calls are oneway and ordered by [sequence] per
 * [sessionId]; the client drops stale sessionIds or out-of-order sequences.
 */
oneway interface IDictationCallback {
    /** Starling opened the PCM pipe and is ready to receive 16 kHz mono PCM16. */
    void ready(long sessionId);

    /**
     * Live partial transcript. [delivery] is one of:
     *   1 = COMPOSING (safe to show inline as composing text in direct mode)
     *   2 = DRAFT     (staged mode; show in the draft strip, not the field)
     *   3 = HELD      (possible leading mode phrase or trailing instruction; hold back from field)
     */
    void partial(long sessionId, long sequence, String text, int delivery);

    /**
     * Final or edited result for [sessionId].
     * [raw] is the exact model/draft raw text; [processed] is the text to
     * display or deliver according to the current view (or raw in direct/ephemeral).
     * [effectiveMode] is the resolved ModeCatalog id ("direct", "draft", "message", ...).
     * [flags] is a bitmask of FLAG_* constants in DictationContract.
     */
    void result(
        long sessionId,
        long sequence,
        String raw,
        String processed,
        String effectiveMode,
        int flags
    );

    /** Terminal failure for [sessionId]; [code] is an ERR_* constant. */
    void error(long sessionId, int code, String message);
}
