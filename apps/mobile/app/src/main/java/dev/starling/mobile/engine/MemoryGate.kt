package dev.starling.mobile.engine

/**
 * Decides whether the device has enough memory to load a speech model without
 * triggering an OOM kill, while avoiding false refusals on high-RAM Android
 * phones (8–16 GB Pixels) where Android intentionally keeps background apps
 * cached in RAM.
 *
 * Background:
 * - `ActivityManager.MemoryInfo.availMem` reports Linux `MemAvailable`, which
 *   excludes cached background app processes that Android's `lmkd` evicts on
 *   demand when a foreground app allocates memory. On a healthy 8–16 GB Pixel,
 *   `availMem` frequently sits around 800–1400 MB.
 * - `cpp/runtime/model_loader.cpp` loads GGUF weights via `MAP_PRIVATE` `mmap`
 *   (file-backed, demand-paged, reclaimable by the kernel), so the weights do
 *   not require contiguous upfront anonymous RAM equal to the entire file size
 *   plus worst-case KV cache.
 * - Requiring `availMem >= modelBytes + 768 MiB` therefore falsely refuses
 *   0.6B–1.7B models on healthy 8–16 GB phones.
 */
object MemoryGate {
    sealed interface Result {
        data object Allowed : Result
        data class Refused(val requiredBytes: Long, val availableBytes: Long) : Result
    }

    /**
     * Pure-Rust Cohere2 memory footprint estimate matching
     * `crates/engine-jni/src/session.rs` (`recommended_memory_bytes_for_mode`):
     * unlike legacy GGML mmap, `starling-engine` holds owned repacked weights
     * in host RAM and (on GPU) uploads an additional device-resident copy plus
     * staging buffers on unified mobile memory.
     */
    fun cohere2RequiredBytes(modelBytes: Long, useGpu: Boolean = true): Long {
        val base = modelBytes.coerceAtLeast(0L)
        return if (useGpu) {
            base * 3L + COHERE2_GPU_WORKING_SET_BYTES
        } else {
            base * 2L + COHERE2_CPU_WORKING_SET_BYTES
        }
    }

    /**
     * Evaluates whether [modelBytes] of [kind] may be loaded given Android's
     * `ActivityManager.MemoryInfo` snapshot.
     */
    fun evaluate(
        modelBytes: Long,
        kind: ModelKind,
        availMem: Long,
        totalMem: Long,
        threshold: Long,
        lowMemory: Boolean,
        useGpu: Boolean = true,
    ): Result {
        val fullRequired = if (kind == ModelKind.COHERE2) {
            cohere2RequiredBytes(modelBytes, useGpu)
        } else {
            kind.requiredMemoryBytes(modelBytes)
        }
        // Hard physical cap: never try to load a model whose estimated
        // footprint exceeds 75% of the device's total RAM.
        if (totalMem > 0L && fullRequired > (totalMem * 3L) / 4L) {
            return Result.Refused(fullRequired, availMem)
        }
        // Android itself reports critical memory pressure (availMem <= threshold
        // and lmkd has already been reclaiming).
        if (lowMemory) {
            return Result.Refused(fullRequired, availMem)
        }
        // For pure-Rust Cohere2 (owned repacked weights, NOT reclaimable mmap),
        // require a higher working floor even on high-RAM phones.
        val floor = if (kind == ModelKind.COHERE2) {
            maxOf(threshold, if (useGpu) COHERE2_GPU_WORKING_SET_BYTES else COHERE2_CPU_WORKING_SET_BYTES)
        } else {
            maxOf(threshold, minOf(kind.workingSetBytes, HIGH_RAM_WORKING_FLOOR_BYTES))
        }
        // On devices with ample total RAM (>= 3x the model's full footprint),
        // lmkd can reclaim cached background apps; enforce enough immediately
        // available memory for the active working set above Android's threshold.
        val effectiveFloor = if (totalMem > 0L && totalMem >= fullRequired * 3L) {
            minOf(fullRequired, floor)
        } else {
            fullRequired
        }
        return if (availMem >= effectiveFloor) {
            Result.Allowed
        } else {
            Result.Refused(effectiveFloor, availMem)
        }
    }

    const val COHERE2_CPU_WORKING_SET_BYTES = 512L * 1024 * 1024
    const val COHERE2_GPU_WORKING_SET_BYTES = 768L * 1024 * 1024

    /**
     * Immediate `availMem` floor on high-RAM devices (where total RAM is at
     * least 3× the model's full footprint): 384 MiB covers Parakeet's 128 MiB
     * working set and leaves comfortable headroom for 0.6B–1.7B LLM decoders
     * while letting Android reclaim cached background apps for mmap'd weights.
     */
    const val HIGH_RAM_WORKING_FLOOR_BYTES = 384L * 1024 * 1024
}
