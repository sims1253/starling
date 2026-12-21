package dev.starling.mobile.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MemoryGateTest {
    private val mib = 1024L * 1024
    private val gib = 1024L * mib

    @Test
    fun highRamPixelWithCachedBackgroundAppsAllows06BLlmModel() {
        // 12 GB Pixel where Android keeps cached apps so availMem is ~900 MB:
        // Qwen3-ASR 0.6B (662 MB) must be allowed instead of falsely refusing.
        val result = MemoryGate.evaluate(
            modelBytes = 662L * mib,
            kind = ModelKind.QWEN3,
            availMem = 900L * mib,
            totalMem = 12L * gib,
            threshold = 216L * mib,
            lowMemory = false,
        )
        assertEquals(MemoryGate.Result.Allowed, result)
    }

    @Test
    fun highRamPixelStillRefusesWhenAndroidReportsLowMemory() {
        val result = MemoryGate.evaluate(
            modelBytes = 364L * mib,
            kind = ModelKind.PARAKEET,
            availMem = 200L * mib,
            totalMem = 12L * gib,
            threshold = 216L * mib,
            lowMemory = true,
        )
        assertTrue(result is MemoryGate.Result.Refused)
    }

    @Test
    fun highRamPixelRefusesLlmModelWhenAvailMemBelowWorkingFloor() {
        val result = MemoryGate.evaluate(
            modelBytes = 662L * mib,
            kind = ModelKind.QWEN3,
            availMem = 300L * mib,
            totalMem = 12L * gib,
            threshold = 216L * mib,
            lowMemory = false,
        )
        assertTrue(result is MemoryGate.Result.Refused)
    }

    @Test
    fun smallRamPhoneKeepsStrictFullFootprintCheck() {
        // 3 GB phone trying to load a 662 MB LLM model (full footprint ~1430 MB > 1.5 GB):
        // totalMem < 2x required, so availMem must cover full footprint.
        val result = MemoryGate.evaluate(
            modelBytes = 662L * mib,
            kind = ModelKind.QWEN3,
            availMem = 900L * mib,
            totalMem = 3L * gib,
            threshold = 180L * mib,
            lowMemory = false,
        )
        assertTrue(result is MemoryGate.Result.Refused)
    }

    @Test
    fun modelExceedingThreeQuartersOfTotalRamIsAlwaysRefused() {
        val result = MemoryGate.evaluate(
            modelBytes = 2500L * mib,
            kind = ModelKind.QWEN3,
            availMem = 3500L * mib,
            totalMem = 4L * gib,
            threshold = 180L * mib,
            lowMemory = false,
        )
        assertTrue(result is MemoryGate.Result.Refused)
    }

    @Test
    fun cohere2UsesOwnedAndGpuMemoryFootprint() {
        val modelBytes = 600L * mib
        assertEquals(1712L * mib, MemoryGate.cohere2RequiredBytes(modelBytes, useGpu = false))
        assertEquals(2568L * mib, MemoryGate.cohere2RequiredBytes(modelBytes, useGpu = true))
        // 12 GB phone with only 500 MiB available: GPU Cohere2 requires 768 MiB floor.
        assertTrue(
            MemoryGate.evaluate(
                modelBytes = modelBytes,
                kind = ModelKind.COHERE2,
                availMem = 500L * mib,
                totalMem = 12L * gib,
                threshold = 216L * mib,
                lowMemory = false,
                useGpu = true,
            ) is MemoryGate.Result.Refused,
        )
        // 3 GB phone refuses GPU Cohere2 (2568 MiB > 75% of 3 GiB).
        assertTrue(
            MemoryGate.evaluate(
                modelBytes = modelBytes,
                kind = ModelKind.COHERE2,
                availMem = 2600L * mib,
                totalMem = 3L * gib,
                threshold = 180L * mib,
                lowMemory = false,
                useGpu = true,
            ) is MemoryGate.Result.Refused,
        )
    }
}
