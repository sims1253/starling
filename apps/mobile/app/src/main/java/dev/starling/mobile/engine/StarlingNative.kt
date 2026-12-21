package dev.starling.mobile.engine

/**
 * JNI surface of libstarling_jni, the pure-Rust starling-engine bridge
 * (`crates/engine-jni`). Handles are heap-allocated engine sessions; [load]
 * returns 0 on failure and [lastError] then carries the reason. Calls are
 * serialized inside the engine, while [cancel] is safe from any thread.
 */
object StarlingNative {
    /** ABI the JNI library is built against; refused on mismatch. */
    const val EXPECTED_ABI_VERSION = 12

    init {
        System.loadLibrary("starling_jni")
    }

    external fun abiVersion(): Int

    /**
     * Loads [modelPath] (a GGUF file or HuggingFace snapshot directory) as the
     * engine [kind] ([ModelKind.nativeKind]); 0 on failure, including a kind
     * the pure-Rust engine does not yet support.
     */
    external fun load(modelPath: String, kind: Int): Long

    /** Mono float32 samples in [-1, 1] at [sampleRate] Hz; null on failure. */
    external fun transcribe(handle: Long, samples: FloatArray, sampleRate: Int): String?

    /**
     * Polled from a background watcher thread every 25 ms during
     * [transcribeCancellable] / [transcribeWithOptions]. Implementations must
     * be thread-safe and lock-free (must not acquire locks held by the caller).
     */
    fun interface Cancel {
        /** True asks the call in progress to stop. */
        fun requested(): Boolean
    }

    /**
     * [transcribe] that stops at the engine's next checkpoint once [cancel]
     * answers true. A stopped call returns null with [lastError]
     * [CANCELLED_ERROR].
     */
    external fun transcribeCancellable(handle: Long, samples: FloatArray, sampleRate: Int, cancel: Cancel): String?

    /**
     * Transcribes with explicit options and returns a JSON payload containing
     * `text`, optional `words` timestamps, `backend`, `elapsedMs`, `audioMs`,
     * `rtf`, and `cpuFallbackActive`. Returns null on failure with [lastError].
     */
    external fun transcribeWithOptions(
        handle: Long,
        samples: FloatArray,
        sampleRate: Int,
        language: String?,
        cleanMode: Boolean,
        punctuation: Boolean,
        wordTimestamps: Boolean,
        cancel: Cancel?,
    ): String?

    /** Signals cancellation to the in-flight call on [handle] without blocking on it. */
    external fun cancel(handle: Long)

    /** Sets default decoding options used by subsequent [transcribe] calls. */
    external fun setDecodeOptions(
        handle: Long,
        language: String?,
        cleanMode: Boolean,
        punctuation: Boolean,
        wordTimestamps: Boolean,
    )

    /** [lastError] of a call stopped by [cancel] or [Cancel]. */
    const val CANCELLED_ERROR = "cancelled"

    /** Non-blocking cached backend/device description for this loaded handle. */
    external fun describe(handle: Long): String?

    /** Returns JSON telemetry for [handle] (backend, quant policy, RTF, fallback state). */
    external fun telemetryJson(handle: Long): String?

    /** Estimates total RAM required for [modelBytes] of [kind] for [MemoryGate]. */
    external fun recommendedMemoryBytes(modelBytes: Long, kind: Int): Long

    external fun free(handle: Long)

    external fun lastError(handle: Long): String?

    /** Loads pure-Rust Silero VAD weights from [weightsPath]; 0 on failure. */
    external fun vadLoad(weightsPath: String): Long

    /** Evaluates one 16 kHz Silero window (512 samples); negative on failure. */
    external fun vadProcessWindow(handle: Long, samples: FloatArray): Float

    external fun vadReset(handle: Long)

    external fun vadFree(handle: Long)
}
