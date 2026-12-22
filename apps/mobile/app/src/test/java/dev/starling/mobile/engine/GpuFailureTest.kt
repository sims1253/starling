package dev.starling.mobile.engine

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class GpuFailureTest {
    @Test
    fun theNativeGpuFailureMessagesMatch() {
        listOf(
            "GPU driver init failed: vulkan device lost",
            "GPU driver failure: shader dispatch panicked",
            "device lost: the GPU driver has failed",
        ).forEach { assertTrue(it, GpuFailure.matches(it)) }
    }

    @Test
    fun otherErrorsDoNotMatch() {
        assertFalse(GpuFailure.matches(null))
        assertFalse(GpuFailure.matches("audio is empty"))
        assertFalse(GpuFailure.matches("fast moss: decode did not terminate"))
        assertFalse(GpuFailure.matches("the model could not be loaded"))
    }
}
