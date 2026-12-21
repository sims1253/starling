package dev.starling.mobile.engine

import android.os.Build
import android.system.Os
import dev.starling.mobile.BuildConfig
import java.io.File

/**
 * Device checks for the native engine, kept out of the JNI layer so they run
 * before libstarling_jni is ever loaded.
 *
 * The arm64 build targets armv8.2-a with the dot-product and FP16 vector
 * extensions by default (apps/mobile/app/src/main/cpp/CMakeLists.txt): the
 * quantized matmuls are several times faster with them, and every mainstream
 * arm64 phone core since 2018 (Cortex-A55/A75 and newer) has both. The i8mm
 * APK variant additionally requires the int8 matrix-multiply extension.
 * A core without a required feature would crash with SIGILL inside the
 * engine, so on those devices the app reports why it cannot transcribe
 * instead.
 */
object NativeSupport {
    /** CPU features (as named in /proc/cpuinfo) this build's arm64 library requires. */
    private val REQUIRED_ARM64_FEATURES = BuildConfig.ARM64_REQUIRED_CPU_FEATURES.toList()

    private const val THREADS_ENV = "STARLING_GGML_THREADS"

    private const val RAYON_THREADS_ENV = "RAYON_NUM_THREADS"

    private const val ENGINE_ENV = "STARLING_ENGINE"

    private const val FAST_CACHE_ENV = "STARLING_FAST_CACHE_DIR"

    private const val NPU_DIR_ENV = "STARLING_NPU_DIR"

    @Volatile
    private var threadsApplied = false

    // True when the launcher/test harness already set STARLING_ENGINE before
    // the app wrote its own preference, so an explicit env override still wins.
    private val externalEngineOverride: Boolean by lazy {
        !System.getenv(ENGINE_ENV).isNullOrEmpty()
    }

    /** Null when this device can run the native engine, else the reason it cannot. */
    fun unsupportedReason(): String? = unsupportedReason(
        System.getProperty("os.arch"),
        runCatching { File("/proc/cpuinfo").readText() }.getOrNull(),
    )

    internal fun unsupportedReason(
        osArch: String?,
        cpuinfo: String?,
        required: List<String> = REQUIRED_ARM64_FEATURES,
    ): String? {
        when (osArch) {
            "aarch64" -> Unit
            // The x86_64 library (emulators, Chromebooks) is built without
            // extra ISA requirements.
            "x86_64", "amd64" -> return null
            // The APK ships arm64-v8a and x86_64 only; anything else cannot
            // load the engine at all.
            else -> return "the on-device engine is built for 64-bit ARM and x86_64 only " +
                "(this device reports $osArch)."
        }
        // Unreadable cpuinfo proves nothing either way; do not block on it.
        val text = cpuinfo ?: return null
        val featureLines = text.lineSequence()
            .filter { it.trimStart().startsWith("Features", ignoreCase = true) }
            .map { line -> line.substringAfter(':').trim().split(Regex("\\s+")).filter(String::isNotEmpty).toSet() }
            .filter { it.isNotEmpty() }
            .toList()
        // An empty or missing Features field proves nothing; do not block on it.
        if (featureLines.isEmpty()) return null
        // arm64 kernels print the system-wide (all-core intersection) hwcaps
        // on every processor line, so one line already covers big.LITTLE
        // parts; every listed line is still checked in case a kernel differs.
        val missing = required.filter { feature -> featureLines.any { feature !in it } }
        if (missing.isEmpty()) return null
        val remedy = if ("i8mm" in missing && missing.size == 1) {
            "Install the standard Starling Mobile APK instead of the i8mm build."
        } else {
            "This phone cannot run Starling's speech engine."
        }
        return "this phone's CPU lacks instructions this engine build requires " +
            "(missing: ${missing.joinToString()}). $remedy"
    }

    /**
     * Sets the engine's CPU thread count to the number of performance cores
     * unless [THREADS_ENV] is already set. The engine's own default counts
     * every core, and on big.LITTLE phones the efficiency cores then gate
     * each parallel step. Must run before the first model load.
     */
    fun applyThreadDefault() {
        if (threadsApplied) return
        val existingGgml = System.getenv(THREADS_ENV)?.takeIf { it.isNotEmpty() }
        val existingRayon = System.getenv(RAYON_THREADS_ENV)?.takeIf { it.isNotEmpty() }
        if (existingGgml != null && existingRayon != null) {
            threadsApplied = true
            return
        }
        val threads = existingGgml ?: run {
            val maxFrequencies = (0 until Runtime.getRuntime().availableProcessors()).mapNotNull { cpu ->
                runCatching {
                    File("/sys/devices/system/cpu/cpu$cpu/cpufreq/cpuinfo_max_freq").readText().trim().toLong()
                }.getOrNull()
            }
            performanceCores(maxFrequencies, Runtime.getRuntime().availableProcessors()).toString()
        }
        // Marked applied only once both variables are set, so a failed setenv
        // is retried before the next load instead of skipped forever.
        val ggmlOk = existingGgml != null || runCatching { Os.setenv(THREADS_ENV, threads, false) }.isSuccess
        val rayonOk = existingRayon != null || runCatching { Os.setenv(RAYON_THREADS_ENV, existingRayon ?: threads, false) }.isSuccess
        if (ggmlOk && rayonOk) {
            threadsApplied = true
        }
    }

    /**
     * Points the fast (Vulkan) engine's pipeline cache at app-private storage
     * so driver shader compilation is paid once, not on every process start.
     * Must run before the first model load; an explicit environment wins.
     */
    fun applyFastEngineDefaults(cacheDir: File?, npuDirs: List<File> = emptyList()) {
        if (cacheDir != null && System.getenv(FAST_CACHE_ENV).isNullOrEmpty()) {
            // The engine writes there but never creates it (a reinstall that
            // finds its models in shared storage has no private model folder).
            cacheDir.mkdirs()
            runCatching { Os.setenv(FAST_CACHE_ENV, cacheDir.absolutePath, false) }
        }
        // The engine reports what it needs (status-*.txt) only into existing
        // directories, and npu_compile_all.sh reads those reports.
        npuDirs.forEach { runCatching { it.mkdirs() } }
        npuDirValue(npuDirs)?.let { dirs ->
            if (System.getenv(NPU_DIR_ENV).isNullOrEmpty()) runCatching { Os.setenv(NPU_DIR_ENV, dirs, false) }
        }
    }

    /**
     * Where the engine looks for Pixel TPU encoder artifacts (compiled over
     * adb by scripts/npu/npu_compile.sh; the app only loads them):
     * colon-separated, first match wins. Null when there is nothing to set.
     */
    internal fun npuDirValue(npuDirs: List<File>): String? =
        npuDirs.map { it.absolutePath }.filter { it.isNotEmpty() && ':' !in it }.distinct()
            .joinToString(":").ifEmpty { null }

    /**
     * Returns true on virtual Android emulators where Vulkan is typically
     * backed by SwiftShader software emulation (orders of magnitude slower
     * than pure-Rust CPU SIMD for compute shaders).
     */
    fun isSoftwareVulkanEmulator(): Boolean = isSoftwareVulkanEmulator(
        hardware = runCatching { Build.HARDWARE }.getOrNull(),
        fingerprint = runCatching { Build.FINGERPRINT }.getOrNull(),
    )

    internal fun isSoftwareVulkanEmulator(hardware: String?, fingerprint: String?): Boolean {
        val hw = hardware?.lowercase().orEmpty()
        val fp = fingerprint?.lowercase().orEmpty()
        return hw == "ranchu" ||
            hw == "goldfish" ||
            fp.contains("emu64") ||
            fp.contains("sdk_gphone") ||
            fp.startsWith("generic/")
    }

    /** Whether GPU acceleration should actually be used for this device. */
    fun effectiveUseGpu(useGpu: Boolean): Boolean = useGpu && !isSoftwareVulkanEmulator()

    /**
     * Applies the user's GPU-acceleration preference (`auto` when enabled on
     * hardware GPUs, `ggml` CPU-only when disabled or on software-Vulkan
     * emulators). An explicit `STARLING_ENGINE` set in the process environment
     * before the app started still wins.
     */
    fun applyEnginePreference(useGpu: Boolean) {
        if (externalEngineOverride) return
        val value = if (effectiveUseGpu(useGpu)) "auto" else "ggml"
        runCatching { Os.setenv(ENGINE_ENV, value, true) }
    }

    /**
     * Every core except the slowest cluster: the prime and performance
     * clusters, not the efficiency cores that would gate each parallel step
     * (Tensor G5: 1 X4 + 5 A725 -> 6 of 8; 1+3+4 -> 4 of 8). A single-cluster
     * CPU uses all of its cores. On 2+6 all-performance SoCs (e.g. Snapdragon
     * 8 Elite: 2 prime + 6 performance within 25% of peak clock), uses every
     * core instead of dropping to 2; on 2+6 big.LITTLE with a wide clock gap,
     * keeps at least half the cores. Falls back to half the cores when
     * frequencies are unreadable.
     */
    internal fun performanceCores(maxFrequenciesKhz: List<Long>, availableProcessors: Int): Int {
        val available = maxOf(1, availableProcessors)
        val slowest = maxFrequenciesKhz.minOrNull()
        val fastest = maxFrequenciesKhz.maxOrNull()
        if (slowest == null || fastest == null || slowest <= 0L || maxFrequenciesKhz.size < available) {
            return maxOf(1, available / 2)
        }
        val faster = maxFrequenciesKhz.count { it > slowest }
        if (faster == 0) return maxFrequenciesKhz.size.coerceIn(1, available)
        if (faster >= available / 2) return faster.coerceIn(1, available)
        // Fewer than half the cores are above the slowest cluster (e.g. 2+6):
        // if the slowest cluster is within 25% of peak clock it is a
        // performance cluster (e.g. Oryon 2+6), so use every core; otherwise
        // keep at least half the cores.
        val chosen = if (slowest * 4 >= fastest * 3) maxFrequenciesKhz.size else maxOf(faster, available / 2)
        return chosen.coerceIn(1, available)
    }
}
