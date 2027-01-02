package dev.starling.mobile.engine

/**
 * Decides whether the device has enough memory to load a speech model without
 * triggering an OOM kill, while avoiding false refusals on high-RAM Android
 * phones (8–16 GB Pixels) where Android intentionally keeps background apps
 * cached in RAM.
 */
object MemoryGate {
    sealed interface Result {
        data object Allowed : Result
        data class Refused(val requiredBytes: Long, val availableBytes: Long) : Result
    }

    /**
     * Pure-Rust Cohere2 memory footprint estimate: `starling-engine` holds
     * owned repacked weights in host RAM and (on GPU) uploads an additional
     * device-resident copy plus staging buffers on unified mobile memory.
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
        val fullRequired = cohere2RequiredBytes(modelBytes, useGpu)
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
        // Pure-Rust Cohere2 holds owned repacked weights (not reclaimable mmap),
        // so require a working floor even on high-RAM phones.
        val floor = maxOf(
            threshold,
            if (useGpu) COHERE2_GPU_WORKING_SET_BYTES else COHERE2_CPU_WORKING_SET_BYTES,
        )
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
}
