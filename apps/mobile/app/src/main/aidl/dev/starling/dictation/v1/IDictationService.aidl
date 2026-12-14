// Copyright 2026 The Starling Authors. MIT License.
package dev.starling.dictation.v1;

import android.os.ParcelFileDescriptor;
import dev.starling.dictation.v1.IDictationCallback;

/**
 * Bound dictation IPC served by Starling Mobile (dev.starling.mobile.DictationService)
 * to signature-matched companion keyboards. Audio is streamed from the keyboard
 * over [pcmRead] as 16 kHz mono little-endian PCM16 (ParcelFileDescriptor.createReliablePipe).
 */
interface IDictationService {
    /** Wire protocol version (1). */
    int getProtocolVersion();

    /** Capability bitmask (CAP_STREAMING | CAP_EPHEMERAL | CAP_STAGING). */
    int getCapabilities();

    /**
     * Starts a dictation session owned by the caller.
     * [mode] is a ModeCatalog id ("direct", "draft", "message", or empty for default).
     * When [ephemeral] is true (password/incognito field), Starling forces direct
     * verbatim mode, never stages or processes, and deletes audio on settlement.
     */
    oneway void start(
        long sessionId,
        in ParcelFileDescriptor pcmRead,
        String mode,
        boolean ephemeral,
        IDictationCallback callback
    );

    /**
     * Signals normal end of dictation. The client should flush and close the
     * write end of the PCM pipe; Starling finalizes once capture completes
     * (whether stop arrives before or after clean EOF).
     */
    oneway void stop(long sessionId);

    /** Aborts the session without delivering text; ephemeral audio is deleted. */
    oneway void cancel(long sessionId);

    /**
     * Edits a settled staged draft for [sessionId] and emits an updated result().
     * [operation] is one of OP_TOGGLE_RAW (1), OP_SELECT_WORD (2),
     * OP_DELETE_WORD (3), OP_UNDO_DECISION (4), OP_BACK_TO_RAW (5).
     */
    oneway void edit(long sessionId, int operation, int offset);

    /** Releases a settled staged session after the keyboard inserts or discards it. */
    oneway void finish(long sessionId);
}
