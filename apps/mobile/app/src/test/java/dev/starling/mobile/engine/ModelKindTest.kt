package dev.starling.mobile.engine

import java.io.ByteArrayOutputStream
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Model-kind detection from GGUF metadata, per-kind allowances, and catalog invariants. */
class ModelKindTest {
    private fun parsed(
        architecture: String? = null,
        keys: List<String> = emptyList(),
        uints: Map<String, Long> = emptyMap(),
    ) = GgufMetadata.Parsed(
        keys = listOfNotNull(architecture?.let { "general.architecture" }) + keys + uints.keys,
        strings = architecture?.let { mapOf("general.architecture" to it) }.orEmpty(),
        uints = uints,
    )

    private fun supported(metadata: GgufMetadata.Parsed): ModelKind.Detection.Supported {
        val detection = ModelKind.detect(metadata)
        return detection as? ModelKind.Detection.Supported ?: throw AssertionError("not supported: $detection")
    }

    private fun reason(metadata: GgufMetadata.Parsed): String {
        val detection = ModelKind.detect(metadata)
        return (detection as? ModelKind.Detection.Unsupported)?.reason ?: throw AssertionError("supported: $detection")
    }

    @Test
    fun cohere2DetectionDisplayNamesAndAllowances() {
        assertEquals(mapOf(ModelKind.COHERE2 to 13), ModelKind.entries.associateWith { it.nativeKind })
        assertEquals(ModelKind.COHERE2, supported(parsed("cohere2")).kind)
        assertEquals("Cohere Transcribe 2", supported(parsed("cohere2")).displayName)
        assertEquals(
            "Cohere Transcribe 2 Nano",
            supported(parsed("cohere2", uints = mapOf(ModelKind.COHERE2_HIDDEN_SIZE_KEY to 768L))).displayName,
        )
        assertEquals(
            "Cohere Transcribe 2",
            supported(parsed("cohere2", uints = mapOf(ModelKind.COHERE2_HIDDEN_SIZE_KEY to 1280L))).displayName,
        )

        val mib = 1024L * 1024
        assertEquals(600L * mib + 768L * mib, ModelKind.COHERE2.requiredMemoryBytes(600L * mib))
        assertEquals(30.0, ModelKind.COHERE2.maxWindowSeconds, 0.0)
    }

    @Test
    fun unsupportedArchitecturesAreRejectedCleanly() {
        assertEquals("S1-mini is a text model, not a speech model.", reason(parsed("s1")))
        for (arch in listOf("parakeet", "moss_transcribe", "ark", "granite", "qwen3", "llama", "whisper", "Cohere2")) {
            assertEquals("This GGUF ($arch) is not a supported speech model.", reason(parsed(arch)))
        }
        assertEquals(
            "This GGUF (no architecture tag) is not a supported speech model.",
            reason(parsed(keys = listOf("general.name"))),
        )
        val echoed = reason(parsed("x".repeat(200)))
            .removePrefix("This GGUF (")
            .removeSuffix(") is not a supported speech model.")
        assertEquals("x".repeat(40), echoed)
    }

    @Test
    fun catalogEntriesArePinnedUniqueAndSupported() {
        val pinned = Regex("""^https://huggingface\.co/[^/]+/[^/]+/resolve/[0-9a-f]{40}/[^/]+\.gguf$""")
        val all = ModelCatalog.ALL
        assertEquals(ModelCatalog.RECOMMENDED_COHERE2_NANO, all.first())
        assertEquals(all.size, all.map { it.fileName }.toSet().size)
        assertEquals(all.size, all.map { it.label }.toSet().size)
        for (spec in all) {
            assertTrue("not pinned to a revision: ${spec.url}", pinned.matches(spec.url))
            assertTrue("bad SHA-256 for ${spec.fileName}", Regex("^[0-9a-f]{64}$").matches(spec.sha256))
            assertTrue("no size for ${spec.fileName}", spec.sizeBytes > 0)
            assertEquals(spec, ModelCatalog.forFileName(spec.fileName))
            assertTrue("unsupported kind in catalog: ${spec.kind}", spec.kind in ModelKind.SUPPORTED_KINDS)
        }
    }

    companion object {
        private fun u32(value: Long): ByteArray = byteArrayOf(
            (value and 0xff).toByte(),
            ((value shr 8) and 0xff).toByte(),
            ((value shr 16) and 0xff).toByte(),
            ((value shr 24) and 0xff).toByte(),
        )

        private fun u64(value: Long): ByteArray {
            val out = ByteArray(8)
            for (i in 0 until 8) out[i] = ((value ushr (8 * i)) and 0xff).toByte()
            return out
        }

        /** A tensorless GGUFv3 header with string [kvs] and optional unsigned size metadata. */
        fun gguf(vararg kvs: Pair<String, String>, uints: Map<String, Long> = emptyMap()): ByteArray {
            val out = ByteArrayOutputStream()
            out.write("GGUF".toByteArray(Charsets.US_ASCII))
            out.write(u32(3))
            out.write(u64(0))
            out.write(u64(kvs.size.toLong() + uints.size))
            for ((key, value) in kvs) {
                out.write(u64(key.length.toLong()))
                out.write(key.toByteArray(Charsets.UTF_8))
                out.write(u32(8))
                out.write(u64(value.length.toLong()))
                out.write(value.toByteArray(Charsets.UTF_8))
            }
            for ((key, value) in uints) {
                out.write(u64(key.length.toLong()))
                out.write(key.toByteArray(Charsets.UTF_8))
                out.write(u32(4))
                out.write(u32(value))
            }
            return out.toByteArray()
        }
    }
}
