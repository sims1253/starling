package dev.starling.mobile

import android.app.ActivityManager
import android.app.Application
import android.content.ComponentCallbacks2
import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.util.Log
import dev.starling.mobile.audio.LoopingWavSource
import dev.starling.mobile.audio.PcmSource
import dev.starling.mobile.engine.MemoryGate
import dev.starling.mobile.engine.ModelKind
import dev.starling.mobile.engine.ModelLifetime
import dev.starling.mobile.engine.NativeSupport
import dev.starling.mobile.engine.OnDeviceBackend
import dev.starling.mobile.engine.OnDeviceEngine
import dev.starling.mobile.engine.StreamDebug
import dev.starling.mobile.engine.StreamTrace
import dev.starling.mobile.processing.ModeCatalog
import dev.starling.mobile.processing.ProfilesDocument
import dev.starling.mobile.processing.SpokenCommands
import dev.starling.mobile.processing.SpokenInstructions
import dev.starling.mobile.storage.AudioUpkeep
import dev.starling.mobile.storage.DiskLevel
import dev.starling.mobile.storage.DiskPolicy
import dev.starling.mobile.storage.DiskReading
import dev.starling.mobile.storage.FreeSpaceProbe
import dev.starling.mobile.storage.RecordingStore
import dev.starling.mobile.storage.StorageSettings
import dev.starling.mobile.transcription.TranscriptionCoordinator
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit

class StarlingApplication : Application() {
    lateinit var recordings: RecordingStore
        private set
    lateinit var modelStorage: ModelStorage
        private set
    lateinit var transcription: TranscriptionCoordinator
        private set
    lateinit var onDeviceEngine: OnDeviceEngine
        private set
    lateinit var modelDownloads: ModelDownloadController
        private set
    lateinit var modelLifetime: ModelLifetime
        private set
    lateinit var storageSettings: StorageSettings
        private set
    lateinit var audioUpkeep: AudioUpkeep
        private set

    /**
     * The keyboard's modes and the rules step (#302), from the app's assets:
     * the built-in profiles document and the contract tables shared with
     * the desktop. Loaded on first use; a broken asset is a build error the
     * unit tests catch, so a failure here is not recovered from.
     */
    val modeCatalog: ModeCatalog by lazy {
        fun asset(name: String) = assets.open(name).use { it.readBytes().toString(Charsets.UTF_8) }
        val commands = SpokenCommands(asset("contracts/spoken-commands.json"))
        ModeCatalog(
            ProfilesDocument.parse(asset("modes/android-profiles.json")),
            commands,
            SpokenInstructions(asset("contracts/spoken-instructions.json"), commands),
        )
    }

    private val mainHandler = Handler(Looper.getMainLooper())

    // One worker for releases: repeated trims while a transcription holds the
    // engine queue behind each other instead of stacking waiting threads.
    private val releaseExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "starling-model-release").apply { isDaemon = true }
    }

    // Speculative loads (ModelLifetime.preload). One thread at most, and none
    // while nothing is queued: it exits after a short idle period.
    private val preloadExecutor = ThreadPoolExecutor(1, 1, 5, TimeUnit.SECONDS, LinkedBlockingQueue()) { runnable ->
        Thread(runnable, "starling-model-preload").apply { isDaemon = true }
    }.apply { allowCoreThreadTimeOut(true) }

    override fun onCreate() {
        super.onCreate()
        recordings = RecordingStore(this)
        modelStorage = ModelStorage(this)
        storageSettings = StorageSettings(this)
        NativeSupport.applyEnginePreference(isGpuAccelerationEnabled())
        audioUpkeep = AudioUpkeep(
            recordings,
            storageSettings,
            Executors.newSingleThreadExecutor { runnable ->
                Thread(runnable, "starling-audio-upkeep").apply {
                    isDaemon = true
                    priority = Thread.MIN_PRIORITY
                }
            },
            onFailure = { t -> runCatching { Log.w(TAG, "history audio upkeep failed", t) } },
        )
        onDeviceEngine = OnDeviceEngine(
            modelStorage::current,
            modelStorage.privateDir,
            partialTag = packageName,
            memoryGate = ::memoryGate,
            keepAwake = partialWakeLock(),
            // TPU encoder artifacts: files/npu (debug builds: run-as), else the
            // adb-writable external files dir (release builds).
            npuDirs = listOfNotNull(File(filesDir, "npu"), getExternalFilesDir("npu")),
        )
        modelDownloads = ModelDownloadController(this, onDeviceEngine)
        modelLifetime = ModelLifetime(
            engine = object : ModelLifetime.Engine {
                override fun preload(allowed: (model: String) -> Boolean) = onDeviceEngine.preload(allowed)
                override fun refreshAccelerator() = onDeviceEngine.refreshAccelerator()
                override fun releaseIfIdle(generation: Long) = onDeviceEngine.releaseIfIdle(generation)
            },
            worker = preloadExecutor,
            // The timer lives on the main looper (no thread of its own); the
            // release itself waits for the engine lock, so it runs off it.
            scheduler = { delayMs, task ->
                val post = Runnable { releaseExecutor.execute(task) }
                mainHandler.postDelayed(post, delayMs)
                ModelLifetime.Cancellable { mainHandler.removeCallbacks(post) }
            },
            deliver = { mainHandler.post(it) },
            logFailure = { t -> runCatching { Log.w(TAG, "on-device model preload failed", t) } },
        )
        onDeviceEngine.observer = modelLifetime
        transcription = TranscriptionCoordinator(
            recordings,
            OnDeviceBackend(onDeviceEngine),
            injectedFailure = if (BuildConfig.DEBUG) ::debugInjectedFailure else { -> null },
            onAttemptSettled = audioUpkeep::schedule,
        )
        if (BuildConfig.DEBUG) {
            PcmSource.debugSource = ::debugTestMicrophone
            FreeSpaceProbe.debugOverride = FreeSpaceProbe { directory -> debugFreeSpace() ?: FreeSpaceProbe.SYSTEM.availableBytes(directory) }
            StreamDebug.cadence = ::debugStreamCadence
            StreamDebug.traceSink = { if (File(filesDir, "debug/stream-trace").exists()) ::debugWriteTrace else null }
        }
        scheduleAudioUpkeep()
        // Whatever an earlier move left behind, for every entry point (the
        // keyboard and the recognizer start the process too).
        moveModelsToSharedStorage()
    }

    /**
     * History-audio upkeep (#342) now and every 15 minutes while the
     * process lives; it also runs after each transcription attempt and
     * after the storage settings change.
     */
    private fun scheduleAudioUpkeep() {
        audioUpkeep.schedule()
        mainHandler.postDelayed(::scheduleAudioUpkeep, AudioUpkeep.INTERVAL_MILLIS)
    }

    /**
     * The free space before a take starts, for every entry point (#342):
     * null when it cannot be measured, which never blocks recording.
     */
    fun diskBeforeTake(): DiskReading? =
        DiskPolicy.DEFAULT.check(FreeSpaceProbe.current, File(filesDir, "recordings"))

    /**
     * What a starting take says about [disk] (from [diskBeforeTake]): the
     * low-space estimate, the desktop's "can't check" note when the space
     * could not be measured, or null when there is room.
     */
    fun diskWarning(disk: DiskReading?): String? = when {
        disk == null -> getString(R.string.disk_unchecked_warning)
        disk.level == DiskLevel.LOW -> getString(R.string.disk_low_warning, DiskPolicy.DEFAULT.minutesLeft(disk.availableBytes))
        else -> null
    }

    /**
     * What a running take says when its free space first drops below the
     * warning threshold (#342); the take keeps recording until the stop
     * threshold.
     */
    fun diskLowDuringTake(minutesLeft: Long): String = getString(R.string.disk_low_in_take, minutesLeft)

    /** Whether a take that starts on [disk] already showed the low-space warning, which it gives once. */
    fun diskWarnedAtStart(disk: DiskReading?): Boolean = disk?.level == DiskLevel.LOW

    /**
     * Debug-build device-test hooks (#356), driven over `adb shell run-as`:
     * `files/debug/test-mic.wav` (16 kHz mono PCM16) replaces the
     * microphone for every capture that starts while it exists, looped at
     * real-time pace; `files/debug/fail-transcription` makes every
     * transcription attempt fail after Stop; `files/debug/free-space-mb`
     * holding a number stands in for the free space (#342), so the
     * low-space warning, refusal and in-take stop can be driven;
     * `files/debug/stream-cadence` holding "<min> <interval>" (seconds)
     * overrides the on-device preview cadence, and while
     * `files/debug/stream-trace` exists every on-device live session that
     * starts records and writes its call ledger to `files/debug/stream-traces/`
     * (#226/#357; checked per session, so removing it stops tracing from the
     * next take on). Release builds never read them.
     */
    private fun debugTestMicrophone(): PcmSource? =
        File(filesDir, "debug/test-mic.wav").takeIf(File::isFile)?.let(LoopingWavSource::fromWav)
            ?.also { runCatching { Log.i(TAG, "debug: capturing from files/debug/test-mic.wav") } }

    private fun debugFreeSpace(): Long? =
        File(filesDir, "debug/free-space-mb").takeIf(File::isFile)
            ?.let { runCatching { it.readText().trim().toLong() * 1024 * 1024 }.getOrNull() }

    private fun debugStreamCadence(): Pair<Double, Double>? =
        File(filesDir, "debug/stream-cadence").takeIf(File::isFile)?.let { file ->
            runCatching {
                val (min, interval) = file.readText().trim().split(Regex("\\s+")).map(String::toDouble)
                min to interval
            }.getOrNull()
        }

    private fun debugWriteTrace(trace: StreamTrace) {
        runCatching {
            val dir = File(filesDir, "debug/stream-traces").apply { mkdirs() }
            val json = trace.toJson()
            File(dir, "${System.currentTimeMillis()}.json").writeText(json.toString())
            Log.i(TAG, "debug: stream trace with ${json.getJSONArray("events").length()} events written")
        }.onFailure { Log.w(TAG, "debug: stream trace not written", it) }
    }

    private fun debugInjectedFailure(): String? =
        if (File(filesDir, "debug/fail-transcription").exists()) "Injected transcription failure (debug test hook)" else null

    /**
     * Resource budget for the on-device model (E13): the resident model is
     * hundreds of MB of native memory, so it is released under real pressure
     * (TRIM_MEMORY_RUNNING_CRITICAL) or once the process is in the background
     * LRU list (TRIM_MEMORY_BACKGROUND and above). Merely hiding the UI
     * (TRIM_MEMORY_UI_HIDDEN) keeps it, so switching apps mid-dictation does
     * not force a reload. The next transcription reloads it.
     */
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        @Suppress("DEPRECATION") // Still delivered; the only signal for a foreground process in trouble.
        val underPressure = level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL ||
            level >= ComponentCallbacks2.TRIM_MEMORY_BACKGROUND
        if (underPressure) releaseOnDeviceModel()
    }

    @Deprecated("Deprecated in Java")
    override fun onLowMemory() {
        @Suppress("DEPRECATION")
        super.onLowMemory()
        releaseOnDeviceModel()
    }

    // releaseWhenIdle waits for an in-flight transcription; never on the main thread.
    private fun releaseOnDeviceModel() {
        releaseExecutor.execute { onDeviceEngine.releaseWhenIdle() }
    }

    /**
     * Whether the Vulkan GPU fast engine is allowed (default: true). Turning
     * this off forces the ggml CPU engine (`STARLING_ENGINE=ggml`) as a safety
     * valve for phones with buggy mobile GPU drivers.
     */
    fun isGpuAccelerationEnabled(): Boolean =
        getSharedPreferences(ENGINE_PREFS, MODE_PRIVATE).getBoolean(KEY_USE_GPU, true)

    fun setGpuAccelerationEnabled(enabled: Boolean) {
        getSharedPreferences(ENGINE_PREFS, MODE_PRIVATE).edit().putBoolean(KEY_USE_GPU, enabled).apply()
        NativeSupport.applyEnginePreference(enabled)
        releaseExecutor.execute {
            onDeviceEngine.releaseWhenIdle()
            preloadOnDeviceModel()
        }
    }

    // Main thread only: whether a move runs, and who waits for its outcome.
    private var movingModels = false
    private val moveListeners = mutableListOf<(OnDeviceEngine.Adoption) -> Unit>()

    /**
     * Once models are kept in shared storage ([ModelStorage]), moves the
     * ones still in app-private storage there, off the main thread (a model
     * is hundreds of MB to GBs). Main thread. [done] gets what moved, on the
     * main thread, also when it joins a move already running; it is not
     * called when there is nothing to move. Models it could not move stay
     * installed where they are.
     */
    fun moveModelsToSharedStorage(done: (OnDeviceEngine.Adoption) -> Unit = {}) {
        if (movingModels) {
            moveListeners += done
            return
        }
        if (!modelStorage.isShared || modelStorage.unmovedModels() == 0) return
        movingModels = true
        moveListeners += done
        Thread({
            val moved = try {
                onDeviceEngine.adoptModels(modelStorage.privateDir)
            } catch (t: Throwable) {
                runCatching { Log.w(TAG, "moving models to shared storage failed", t) }
                // The same storage trouble can fail the count; a throw here would end the process.
                OnDeviceEngine.Adoption(0, runCatching { modelStorage.unmovedModels() }.getOrDefault(1))
            }
            mainHandler.post {
                movingModels = false
                val listeners = moveListeners.toList()
                moveListeners.clear()
                for (listener in listeners) listener(moved)
            }
        }, "starling-model-move").apply { isDaemon = true }.start()
    }

    /** Whether [moveModelsToSharedStorage] is copying models right now. Main thread. */
    val isMovingModels: Boolean get() = movingModels

    /**
     * A voice surface became active (the keyboard shown, the recognizer popup
     * or the recorder opened): start loading the selected local model so the
     * first words of a recording do not wait for it. Never opens the
     * microphone, never downloads (see ModelLifetime).
     */
    fun preloadOnDeviceModel() {
        runCatching { modelLifetime.preload() }
            .onFailure { t ->
                // runCatching around Log: it is a stub in local unit tests,
                // and a failed diagnostic must not take down the surface.
                runCatching { Log.w(TAG, "on-device model preload failed", t) }
            }
    }

    /**
     * Whether a take streams while the model is still loading:
     * the one predicate behind the voice surfaces' "loading" status (the
     * recorder, the recognizer popup and the keyboard), so they cannot
     * drift apart. True while the model is Loading, and while it is
     * Unloaded — a take that starts cold loads in its own prepare(), which
     * reports its state asynchronously, so Unloaded at the Record tap means
     * the load is about to start. Failed and DriverFailed are not loading:
     * nothing retries them speculatively, so the surface must not promise
     * text that will not come. Audio is saved from the first sample either
     * way.
     */
    fun isOnDeviceModelLoading(): Boolean = isLoading(modelLifetime.state())

    /**
     * Whether the last load of the active model failed (e.g., low memory or
     * GPU driver failure). Audio is still recorded and saved so the user can
     * retry once the condition clears, and voice surfaces warn upfront instead
     * of promising live streaming.
     */
    fun isOnDeviceModelFailed(): Boolean = when (modelLifetime.state()) {
        is ModelLifetime.State.Failed,
        is ModelLifetime.State.DriverFailed,
        -> true
        else -> false
    }

    /**
     * Refuses a model load that clearly cannot fit, delegating to [MemoryGate]
     * so high-RAM devices (where Android keeps cached background apps in RAM
     * that lmkd evicts on demand) are not falsely blocked while genuinely
     * memory-constrained phones still fail cleanly instead of being OOM-killed.
     */
    private fun memoryGate(modelBytes: Long, kind: ModelKind): String? {
        val manager = getSystemService(ActivityManager::class.java) ?: return null
        val info = ActivityManager.MemoryInfo().also(manager::getMemoryInfo)
        val result = MemoryGate.evaluate(
            modelBytes = modelBytes,
            kind = kind,
            availMem = info.availMem,
            totalMem = info.totalMem,
            threshold = info.threshold,
            lowMemory = info.lowMemory,
            useGpu = NativeSupport.effectiveUseGpu(isGpuAccelerationEnabled()),
        )
        return when (result) {
            MemoryGate.Result.Allowed -> null
            is MemoryGate.Result.Refused -> {
                val mb = 1024 * 1024
                getString(R.string.on_device_memory_error, result.requiredBytes / mb, result.availableBytes / mb)
            }
        }
    }

    /**
     * The engine's keepAwake, one hold per native call: kernel suspend with
     * GPU work outstanding wedges the Pixel's GPU driver
     * (benchmarks/fast_engine/RESEARCH_LOG.md, P3-4). Reference-counted, so
     * nested holds are fine; the timeout only bounds a leaked hold. Not
     * covered: the system disables partial wake locks of cached (backgrounded)
     * processes and in deep Doze; that needs a foreground service.
     */
    private fun partialWakeLock(): () -> AutoCloseable {
        val lock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "starling:on-device-engine")
        return {
            lock.acquire(WAKE_LOCK_TIMEOUT_MS)
            // Released once per hold, even after its timeout, to keep the count
            // balanced; a platform that throws under-locked then must not fail
            // the GPU work this wraps.
            AutoCloseable { runCatching { lock.release() } }
        }
    }

    internal companion object {
        private const val TAG = "StarlingApplication"
        private const val ENGINE_PREFS = "engine_settings"
        private const val KEY_USE_GPU = "use_gpu_acceleration"

        /** Upper bound on one wake-lock hold (one native load, window or free). */
        private const val WAKE_LOCK_TIMEOUT_MS = 10L * 60 * 1000

        /**
         * The state half of [isOnDeviceModelLoading], split out for its
         * unit test (the application itself needs the main looper).
         */
        fun isLoading(state: ModelLifetime.State): Boolean = when (state) {
            is ModelLifetime.State.Loading -> true
            ModelLifetime.State.Unloaded -> true
            is ModelLifetime.State.Ready,
            is ModelLifetime.State.Failed,
            is ModelLifetime.State.DriverFailed,
            -> false
        }
    }
}

fun Context.starlingApplication(): StarlingApplication =
    applicationContext as StarlingApplication
