package dev.starling.mobile.engine

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * The on-device library refuses to load when its ABI differs from
 * [StarlingNative.EXPECTED_ABI_VERSION], so a header bump without a matching
 * app bump breaks every on-device recording. Catch that drift on the JVM.
 */
class AbiVersionTest {
    @Test
    fun expectedAbiMatchesRustJniBridge() {
        val session = generateSequence(File("").absoluteFile) { it.parentFile }
            .map { File(it, "crates/engine-jni/src/session.rs") }
            .firstOrNull { it.isFile }
            ?: error("crates/engine-jni/src/session.rs not found above ${File("").absolutePath}")
        val abi = Regex("""^pub const ABI_VERSION:\s*i32\s*=\s*(\d+);""", RegexOption.MULTILINE)
            .find(session.readText())?.groupValues?.get(1)?.toInt()
            ?: error("ABI_VERSION missing from $session")
        assertEquals(abi, StarlingNative.EXPECTED_ABI_VERSION)
    }
}
