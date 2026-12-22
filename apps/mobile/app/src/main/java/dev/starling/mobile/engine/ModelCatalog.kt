package dev.starling.mobile.engine

/**
 * A model the app can fetch itself. The URL pins a repository revision, so
 * the bytes behind it never change; [sizeBytes] and [sha256] are checked
 * before the file can replace the active model.
 */
data class ModelDownload(
    val url: String,
    val sizeBytes: Long,
    val sha256: String,
    /** Shown in the model list instead of the long file name. */
    val label: String,
    /** What the file loads as; import validation detects the same kind from its metadata. */
    val kind: ModelKind,
) {
    /** Installed under the file name it has upstream, so it is recognizable in the model list. */
    val fileName: String = url.substringAfterLast('/')

    /** Minimum total device RAM (in GB) recommended for heavy models, or null when any phone fits. */
    val recommendedRamGb: Int? = if (kind.requiredMemoryBytes(sizeBytes) >= HEAVY_MODEL_REQUIRED_BYTES) 8 else null

    init {
        require(fileName.endsWith(".gguf")) { "A catalog model URL must end in a .gguf file name: $url" }
    }

    private companion object {
        const val HEAVY_MODEL_REQUIRED_BYTES = 1_800L * 1024 * 1024
    }
}

object ModelCatalog {
    /**
     * The recommended on-device model for the pure-Rust `starling-engine`:
     * Cohere Transcribe 2.0 Nano quantized with
     * `quants/recipes/cohere2-nano-q4pw-q8.recipe` (371 MB).
     */
    val RECOMMENDED_COHERE2_NANO = ModelDownload(
        url = "https://huggingface.co/scholzmx/cohere-transcribe-2.0-nano-gguf/resolve/" +
            "b905fd1bb513a8b8951c99b597c8cdf9cac30f7a/cohere2-nano-q4pw-q8.gguf",
        sizeBytes = 388_675_104L,
        sha256 = "8a785d0d35a7bce69b765dbe2653b75d104657df04fd4d8f85bef5b8f91fca13",
        label = "Cohere Transcribe 2.0 Nano",
        kind = ModelKind.COHERE2,
    )

    /** Models offered for download by the pure-Rust on-device engine. */
    val ALL = listOf(
        RECOMMENDED_COHERE2_NANO,
    )

    /** The catalog entry installed as [fileName], if any. */
    fun forFileName(fileName: String): ModelDownload? = ALL.firstOrNull { it.fileName == fileName }
}
