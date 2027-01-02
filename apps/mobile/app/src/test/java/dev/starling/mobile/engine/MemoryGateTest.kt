package dev.starling.mobile.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MemoryGateTest {
    private val mib = 1024L * 1024
    private val gib = 1024L * mib

    @Test
    fun highRamPixelAllowsCohere2AboveWorkingFloor() {
        // 12 GB Pixel with ~900 MiB availMem: Cohere2 Nano (371 MiB) fits above
        // the 768 MiB GPU working floor.
        val result = MemoryGate.evaluate(
            modelBytes = 371L * mib,
            kind = ModelKind.COHERE2,
            availMem = 900L * mib,
            totalMem = 12L * gib,
            threshold = 216L * mib,
            lowMemory = false,
            useGpu = true,
        )
        assertEquals(MemoryGate.Result.Allowed, result)
    }

    @Test
    fun refusesUnderLowMemoryBelowFloorOrOverThreeQuartersRam() {
        val modelBytes = 600L * mib
        assertEquals(1712L * mib, MemoryGate.cohere2RequiredBytes(modelBytes, useGpu = false))
        assertEquals(2568L * mib, MemoryGate.cohere2RequiredBytes(modelBytes, useGpu = true))

        // Low-memory flag always refuses.
        assertTrue(
            MemoryGate.evaluate(371L * mib, ModelKind.COHERE2, 900L * mib, 12L * gib, 216L * mib, lowMemory = true)
                is MemoryGate.Result.Refused,
        )
        // High-RAM phone below the 768 MiB GPU working floor refuses.
        assertTrue(
            MemoryGate.evaluate(modelBytes, ModelKind.COHERE2, 500L * mib, 12L * gib, 216L * mib, lowMemory = false, useGpu = true)
                is MemoryGate.Result.Refused,
        )
        // Small-RAM phone keeps full-footprint check (totalMem < 3x required).
        assertTrue(
            MemoryGate.evaluate(371L * mib, ModelKind.COHERE2, 900L * mib, 4L * gib, 180L * mib, lowMemory = false, useGpu = true)
                is MemoryGate.Result.Refused,
        )
        // Exceeding 75% of total RAM always refuses.
        assertTrue(
            MemoryGate.evaluate(modelBytes, ModelKind.COHERE2, 2600L * mib, 3L * gib, 180L * mib, lowMemory = false, useGpu = true)
                is MemoryGate.Result.Refused,
        )
    }
}
