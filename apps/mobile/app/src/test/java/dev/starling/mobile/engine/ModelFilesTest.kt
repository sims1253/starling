package dev.starling.mobile.engine

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.RandomAccessFile
import java.nio.file.Files
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelFilesTest {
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

    /** A llama-family GGUF with an [architectureLength]-char architecture tag, sparsely padded to the minimum size. */
    private fun unrelatedGguf(architecture: String): File {
        val out = ByteArrayOutputStream()
        out.write("GGUF".toByteArray(Charsets.US_ASCII))
        out.write(u32(2))
        out.write(u64(0)) // tensor count
        out.write(u64(1)) // one KV
        out.write(u64("general.architecture".length.toLong()))
        out.write("general.architecture".toByteArray(Charsets.UTF_8))
        out.write(u32(8)) // string
        out.write(u64(architecture.length.toLong()))
        out.write(architecture.toByteArray(Charsets.UTF_8))
        val file = Files.createTempDirectory("starling-modelfiles").resolve("staged.gguf").toFile()
        RandomAccessFile(file, "rw").use { handled ->
            handled.write(out.toByteArray())
            handled.setLength(ModelFiles.MIN_MODEL_BYTES)
        }
        return file
    }

    @Test
    fun `caps the architecture echoed into the rejection message`() {
        val longTag = "l".repeat(200)

        val reason = ModelFiles.validateStaged(unrelatedGguf(longTag))

        assertTrue(reason!!.startsWith("This GGUF ("))
        val echoed = reason.removePrefix("This GGUF (").removeSuffix(") is not a supported speech model.")
        assertEquals(
            "only the first 40 characters of a corruption-controlled tag may reach the message",
            40,
            echoed.length,
        )
        assertTrue(echoed.all { it == 'l' })
    }

    @Test
    fun `short architecture tags are echoed in full`() {
        assertEquals(
            "This GGUF (llama) is not a supported speech model.",
            ModelFiles.validateStaged(unrelatedGguf("llama")),
        )
    }

    private fun stagedOf(header: ByteArray, sizeBytes: Long = ModelFiles.MIN_MODEL_BYTES): File {
        val file = Files.createTempDirectory("starling-modelfiles").resolve("staged.gguf").toFile()
        RandomAccessFile(file, "rw").use { handled ->
            handled.write(header)
            handled.setLength(sizeBytes)
        }
        return file
    }

    @Test
    fun `accepts cohere2 and rejects removed or unrelated architectures in validateStaged`() {
        val cohere = stagedOf(ModelKindTest.gguf("general.architecture" to "cohere2"))
        assertEquals(
            ModelKind.Detection.Supported(ModelKind.COHERE2, ModelKind.COHERE2.label),
            ModelFiles.inspect(cohere),
        )
        assertNull(ModelFiles.validateStaged(cohere))

        for (architecture in listOf("parakeet", "moss_transcribe", "ark", "granite", "qwen3")) {
            val staged = stagedOf(ModelKindTest.gguf("general.architecture" to architecture))
            assertEquals(
                "This GGUF ($architecture) is not a supported speech model.",
                ModelFiles.validateStaged(staged),
            )
        }
    }

    @Test
    fun `rejection messages name the problem`() {
        assertEquals(
            "This file is too small to be a speech model.",
            ModelFiles.validateStaged(stagedOf(ModelKindTest.gguf("general.architecture" to "cohere2"), 1024)),
        )
        assertEquals(
            "This model file is corrupt or truncated.",
            ModelFiles.validateStaged(stagedOf("GGUF".toByteArray() + u32(9))),
        )
        assertEquals(
            "S1-mini is a text model, not a speech model.",
            ModelFiles.validateStaged(stagedOf(ModelKindTest.gguf("general.architecture" to "s1"))),
        )
        assertEquals(
            "This GGUF (no architecture tag) is not a supported speech model.",
            ModelFiles.validateStaged(stagedOf(ModelKindTest.gguf("general.name" to "mystery"))),
        )
    }
}
