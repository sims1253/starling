package dev.starling.mobile.engine

/**
 * Recognizes GPU-driver failures from `crates/engine-jni`: driver init or
 * runtime device loss/wedge errors. After one of these, the caller frees the
 * model and reloads it so the process-wide `GPU_WEDGED` latch falls back to
 * CPU SIMD instead of retrying a failing GPU driver.
 */
internal object GpuFailure {
    fun matches(error: String?): Boolean =
        error != null && error.contains("GPU driver", ignoreCase = true)
}
