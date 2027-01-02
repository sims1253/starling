package dev.starling.mobile.engine

/**
 * Speech models supported by the pure-Rust on-device engine (`starling-engine`).
 * The kind is never chosen by the user: [detect] reads it from the GGUF's own
 * metadata at import (to refuse unsupported files before they can replace the
 * active model) and again at load.
 */
enum class ModelKind(
    val nativeKind: Int,
    val label: String,
    val workingSetBytes: Long,
    val maxWindowSeconds: Double = COHERE2_WINDOW_SECONDS,
) {
    COHERE2(13, "Cohere Transcribe 2", COHERE2_WORKING_SET_BYTES),
    ;

    /** Free memory a load of a [modelBytes] file of this kind asks for (see [workingSetBytes]). */
    fun requiredMemoryBytes(modelBytes: Long): Long = modelBytes + workingSetBytes

    /** What [detect] found in a GGUF's metadata. */
    sealed interface Detection {
        /** Loadable as [kind]; [displayName] adds the size where the metadata tells it. */
        data class Supported(val kind: ModelKind, val displayName: String) : Detection

        /** Not a model the engine can load; [reason] is a short user-facing sentence. */
        data class Unsupported(val reason: String) : Detection
    }

    companion object {
        /** Model kinds supported by the pure-Rust `starling-engine` JNI bridge. */
        val SUPPORTED_KINDS: Set<ModelKind> = setOf(COHERE2)

        /** u32 metadata value [detect] reads to distinguish Nano from 2B (retained by [GgufMetadata]). */
        const val COHERE2_HIDDEN_SIZE_KEY = "cohere2.enc.hidden_size"

        private const val ARCHITECTURE_KEY = "general.architecture"

        /** Longest architecture tag echoed into the user-facing rejection message. */
        private const val MAX_ARCHITECTURE_DISPLAY_CHARS = 40

        /**
         * The model kind of a parsed GGUF. Pure-Rust `starling-engine` loads
         * Cohere Transcribe 2 (`general.architecture = "cohere2"`); any other
         * GGUF is rejected with a short user-facing message.
         */
        fun detect(metadata: GgufMetadata.Parsed): Detection {
            val architecture = metadata.strings[ARCHITECTURE_KEY]
            if (architecture == "cohere2") {
                return Detection.Supported(COHERE2, displayName(metadata.uints))
            }
            if (architecture == "s1") {
                return Detection.Unsupported("S1-mini is a text model, not a speech model.")
            }
            val shown = architecture?.take(MAX_ARCHITECTURE_DISPLAY_CHARS) ?: "no architecture tag"
            return Detection.Unsupported("This GGUF ($shown) is not a supported speech model.")
        }

        private fun displayName(uints: Map<String, Long>): String =
            if (uints[COHERE2_HIDDEN_SIZE_KEY] == 768L) "${COHERE2.label} Nano" else COHERE2.label
    }
}

private const val COHERE2_WORKING_SET_BYTES = 768L * 1024 * 1024
private const val COHERE2_WINDOW_SECONDS = 30.0
