package dev.starling.mobile.engine

import java.io.BufferedInputStream
import java.io.DataInputStream
import java.io.EOFException
import java.io.File
import java.io.FileInputStream
import java.io.IOException

/**
 * Bounded reader for the metadata (key-value) and tensor-info sections of a
 * GGUF file, used to validate a staged model before it is allowed to
 * replace the active one (B08). It mirrors the acceptance rules of
 * `starling-engine`'s GGUF loader (`crates/engine/src/loader/gguf.rs`) closely
 * enough to reject what the engine would reject — including every tensor-info
 * record, the 5 tensor dtypes `starling-engine` supports (`F32`, `F16`,
 * `BF16`, `Q8_0`, `Q4_0`), and the sized, aligned data section — while never
 * reading more than [MAX_METADATA_BYTES].
 */
object GgufMetadata {
    /**
     * Metadata + tensor infos carry a full BPE tokenizer; 32 MiB leaves plenty
     * of room while bounding crafted files.
     */
    const val MAX_METADATA_BYTES = 32L * 1024 * 1024

    /** Bounds pathological KV counts before any per-pair work. */
    const val MAX_KV_COUNT = 1_000_000L

    private const val TYPE_UINT32 = 4L
    private const val TYPE_STRING = 8L
    private const val TYPE_ARRAY = 9L

    /** The one string value retained from the KV section (the model family). */
    private const val ARCHITECTURE_KEY = "general.architecture"

    /** u32 values retained from the KV section (model sizes, for display). */
    private val RETAINED_UINT32_KEYS = setOf(
        ModelKind.COHERE2_HIDDEN_SIZE_KEY,
    )

    /** The engine sizes the data section on this KV when present; it must be u32. */
    private const val ALIGNMENT_KEY = "general.alignment"

    private const val MAX_TENSOR_NAME = 64
    private const val MAX_TENSOR_DIMS = 4
    private const val GGUF_DEFAULT_ALIGNMENT = 32L

    /**
     * Returns `(blockSize, typeSize)` for the 5 GGUF tensor dtypes supported by
     * pure-Rust `starling-engine` (`F32`, `F16`, `Q4_0`, `Q8_0`, `BF16`), or
     * null for any unsupported/removed dtype.
     */
    private fun tensorTypeTraits(tensorType: Long): Pair<Long, Long>? = when (tensorType) {
        0L -> 1L to 4L // F32
        1L -> 1L to 2L // F16
        2L -> 32L to 18L // Q4_0
        8L -> 32L to 34L // Q8_0
        30L -> 1L to 2L // BF16
        else -> null
    }

    private val SCALAR_SIZES = longArrayOf(1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)

    data class Parsed(
        /** All metadata keys, in file order. */
        val keys: List<String>,
        /** The retained string value: [ARCHITECTURE_KEY], when present. */
        val strings: Map<String, String>,
        /** The retained u32 values: those of [RETAINED_UINT32_KEYS] present as u32. */
        val uints: Map<String, Long> = emptyMap(),
    )

    /** Null when [file]'s metadata section is malformed, unsupported, or over budget. */
    fun parse(file: File): Parsed? = try {
        DataInputStream(BufferedInputStream(FileInputStream(file))).use { input ->
            val reader = BudgetedReader(input, MAX_METADATA_BYTES)
            val magic = ByteArray(4)
            reader.readFully(magic)
            if (!magic.contentEquals("GGUF".toByteArray(Charsets.US_ASCII))) return null
            val version = reader.readU32().toInt()
            if (version !in 2..3) return null
            val tensorCount = reader.readU64()
            if (tensorCount < 0) return null
            val kvCount = reader.readU64()
            if (kvCount < 0 || kvCount > MAX_KV_COUNT) return null

            val keys = LinkedHashSet<String>()
            val strings = LinkedHashMap<String, String>()
            val uints = LinkedHashMap<String, Long>()
            var alignment = GGUF_DEFAULT_ALIGNMENT
            var scratch = ByteArray(64)
            for (index in 0 until kvCount) {
                val key = reader.readUtf8String(scratch)
                scratch = key.first
                if (key.second.isEmpty() || !keys.add(key.second)) return null
                // Types are compared as the unsigned u32 Long before any
                // toInt() narrowing: values >= 0x80000000 narrow to negative
                // Ints, and the range check below must catch them.
                val type = reader.readU32()
                // The engine reads general.alignment as u32 and refuses any
                // other type for it, whatever the declared value.
                if (key.second == ALIGNMENT_KEY && type != TYPE_UINT32) return null
                when (type) {
                    TYPE_STRING -> {
                        if (key.second == ARCHITECTURE_KEY) {
                            val value = reader.readUtf8String(scratch)
                            scratch = value.first
                            strings[key.second] = value.second
                        } else {
                            reader.skipString()
                        }
                    }
                    TYPE_ARRAY -> {
                        val elementType = reader.readU32()
                        if (elementType >= SCALAR_SIZES.size || elementType == TYPE_ARRAY) return null
                        val count = reader.readU64()
                        if (count < 0) return null
                        if (elementType == TYPE_STRING) {
                            // Each element costs at least its u64 length field:
                            // reject padded huge counts in O(1) instead of
                            // skipping them one by one (the Int bound closes
                            // the wraparound hole before repeat()).
                            if (count > Int.MAX_VALUE || count > reader.remaining() / 8) return null
                            // Skipped, never decoded: a 150k-piece
                            // vocabulary must not allocate per token.
                            repeat(count.toInt()) { reader.skipString() }
                        } else {
                            val elementSize = SCALAR_SIZES[elementType.toInt()]
                            if (count > reader.remaining() / elementSize) return null
                            reader.skipFully(elementSize * count)
                        }
                    }
                    else -> {
                        if (type >= SCALAR_SIZES.size) return null
                        if (key.second == ALIGNMENT_KEY) {
                            // Nonzero power of two, as the engine requires.
                            alignment = reader.readU32()
                            if (alignment == 0L || alignment and (alignment - 1) != 0L) return null
                        } else if (type == TYPE_UINT32 && key.second in RETAINED_UINT32_KEYS) {
                            uints[key.second] = reader.readU32()
                        } else {
                            reader.skipFully(SCALAR_SIZES[type.toInt()])
                        }
                    }
                }
            }

            // Tensor-info section: the engine parses every record and sizes
            // the aligned data section before it will load a model, so this
            // must reject here — before the file can replace the last usable
            // model — everything the engine's load would refuse.
            val tensorNames = HashSet<String>()
            var dataBytes = 0L
            for (index in 0 until tensorCount) {
                if (!tensorNames.add(reader.readTensorName())) return null
                val nDims = reader.readU32()
                if (nDims > MAX_TENSOR_DIMS) return null
                val dims = longArrayOf(1L, 1L, 1L, 1L)
                for (dimension in 0 until nDims.toInt()) {
                    val extent = reader.readU64()
                    if (extent < 0) return null
                    dims[dimension] = extent
                }
                val (blockSize, typeSize) = tensorTypeTraits(reader.readU32()) ?: return null
                if (dims[0] % blockSize != 0L) return null
                // nbytes with the engine's shape (undeclared dims are 1);
                // exact math so an unrepresentable size is rejected.
                val tensorBytes =
                    productExact(typeSize, dims[0] / blockSize, dims[1], dims[2], dims[3]) ?: return null
                val offset = reader.readU64()
                if (offset < 0 || offset != dataBytes) return null
                dataBytes = padExact(tensorBytes, alignment)?.let { sumExact(dataBytes, it) } ?: return null
            }
            if (tensorCount > 0) {
                // The data section starts at the next alignment boundary
                // after the tensor infos and the file must hold all of it —
                // the engine reads the whole blob (truncation fails there).
                val dataStart = padExact(reader.consumed(), alignment) ?: return null
                val requiredBytes = sumExact(dataStart, dataBytes) ?: return null
                if (file.length() < requiredBytes) return null
            }
            // A skip can run past the end of the file without failing (a
            // FileInputStream seeks); the sections read must lie inside it.
            if (reader.consumed() > file.length()) return null
            Parsed(keys.toList(), strings, uints)
        }
    } catch (_: EOFException) {
        null
    } catch (_: IOException) {
        null
    }

    /** ggml's GGML_PAD: [value] rounded up to a multiple of [alignment]; null on overflow. */
    private fun padExact(value: Long, alignment: Long): Long? = runCatching {
        Math.multiplyExact(Math.addExact(value, alignment - 1) / alignment, alignment)
    }.getOrNull()

    private fun productExact(vararg factors: Long): Long? = runCatching {
        var product = 1L
        for (factor in factors) product = Math.multiplyExact(product, factor)
        product
    }.getOrNull()

    private fun sumExact(left: Long, right: Long): Long? = runCatching { Math.addExact(left, right) }.getOrNull()

    /**
     * Little-endian reader with a hard byte budget: any read that would
     * exceed [remaining] bytes fails as truncated instead of trusting the
     * file's self-described sizes. Scratch buffers are per-reader fields —
     * the KV loop runs up to [MAX_KV_COUNT] iterations and must not allocate
     * per read.
     */
    private class BudgetedReader(private val input: DataInputStream, budget: Long) {
        private var remainingBytes = budget
        private val startBudget = budget
        private val scratch4 = ByteArray(4)
        private val scratch8 = ByteArray(8)
        private val nameScratch = ByteArray(MAX_TENSOR_NAME)

        /** File bytes consumed so far (the read position; the data section starts after any padding). */
        fun consumed(): Long = startBudget - remainingBytes

        fun remaining(): Long = remainingBytes

        private fun take(count: Long) {
            if (count > remainingBytes) throw EOFException("metadata read exceeds budget")
            remainingBytes -= count
        }

        fun readFully(buffer: ByteArray) {
            take(buffer.size.toLong())
            input.readFully(buffer)
        }

        fun readU32(): Long {
            readFully(scratch4)
            return (scratch4[0].toLong() and 0xff) or
                ((scratch4[1].toLong() and 0xff) shl 8) or
                ((scratch4[2].toLong() and 0xff) shl 16) or
                ((scratch4[3].toLong() and 0xff) shl 24)
        }

        fun readU64(): Long {
            readFully(scratch8)
            var value = 0L
            for (i in 7 downTo 0) value = (value shl 8) or (scratch8[i].toLong() and 0xff)
            return value
        }

        /**
         * Reads a GGUF string (u64 length + UTF-8 bytes); returns the
         * (possibly grown) scratch buffer and the value. The length is
         * checked against the budget BEFORE the buffer allocation on
         * purpose: an adversarial length must fail without first
         * materializing a ByteArray of that size.
         */
        fun readUtf8String(scratch: ByteArray): Pair<ByteArray, String> {
            val length = readU64()
            if (length < 0 || length > remainingBytes) throw EOFException("string length exceeds budget")
            val buffer = if (length <= scratch.size) scratch else ByteArray(length.toInt())
            if (length > 0) {
                take(length)
                input.readFully(buffer, 0, length.toInt())
            }
            return buffer to String(buffer, 0, length.toInt(), Charsets.UTF_8)
        }

        /**
         * Skips a GGUF string (u64 length + bytes) without decoding it; the
         * length is checked against the budget before any byte is skipped.
         */
        fun skipString() {
            val length = readU64()
            if (length < 0 || length > remainingBytes) throw EOFException("string length exceeds budget")
            skipFully(length)
        }

        /**
         * Reads a tensor name (u64 length + UTF-8 bytes). A length at or
         * above ggml's GGML_MAX_NAME is malformed — the engine refuses it —
         * and never allocates: names fit the fixed scratch.
         */
        fun readTensorName(): String {
            val length = readU64()
            if (length < 0 || length >= MAX_TENSOR_NAME || length > remainingBytes) {
                throw EOFException("tensor name length out of range")
            }
            if (length == 0L) return ""
            take(length)
            input.readFully(nameScratch, 0, length.toInt())
            return String(nameScratch, 0, length.toInt(), Charsets.UTF_8)
        }

        fun skipFully(count: Long) {
            var left = count
            take(left)
            while (left > 0) {
                val skipped = input.skip(left)
                if (skipped <= 0) {
                    if (input.read() == -1) throw EOFException("unexpected end of metadata")
                    left -= 1
                } else {
                    left -= skipped
                }
            }
        }
    }
}
