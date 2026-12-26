import java.security.MessageDigest

plugins {
    id("com.android.application")
}

// Release builds (the release-android workflow) pass the tag-derived version
// as Gradle properties; local builds keep the defaults below.
val starlingVersionName = providers.gradleProperty("starlingVersionName").orElse("0.1.0").get()
fun gradleFlag(name: String): Boolean {
    val raw = providers.gradleProperty(name).orElse("false").get()
    return raw.toBooleanStrictOrNull()
        ?: throw GradleException("$name must be 'true' or 'false': $raw")
}
val starlingExperimental = gradleFlag("starlingExperimental")
val starlingPlayStore = gradleFlag("starlingPlayStore")
val starlingArm64Only = gradleFlag("starlingArm64Only")
val starlingX64Only = gradleFlag("starlingX64Only")
require(!(starlingArm64Only && starlingX64Only)) {
    "starlingArm64Only and starlingX64Only cannot both be true"
}
// Cargo feature set for crates/engine-jni: "wgpu" (default, CubeCL Vulkan/WGPU
// with automatic CPU SIMD fallback), "vulkan" (direct SPIR-V), or "cpu-only".
val starlingRustFeatures = providers.gradleProperty("starlingRustFeatures").orElse("wgpu").get()
require(starlingRustFeatures in setOf("wgpu", "vulkan", "cpu-only")) {
    "starlingRustFeatures must be 'wgpu', 'vulkan', or 'cpu-only': $starlingRustFeatures"
}
val starlingVersionCode = providers.gradleProperty("starlingVersionCode").orElse("1").get().let { raw ->
    raw.toIntOrNull()?.takeIf { it > 0 }
        ?: throw GradleException("starlingVersionCode must be an integer in 1..${Int.MAX_VALUE}: $raw")
}
// The commit a debug APK is built from, so on-device measurements (#357)
// record which build they ran; "unknown" outside a git checkout.
val starlingGitSha = runCatching {
    providers.exec {
        commandLine("git", "rev-parse", "HEAD")
        isIgnoreExitValue = true
    }.standardOutput.asText.get().trim()
}.getOrNull()?.takeIf { Regex("[0-9a-f]{40}").matches(it) } ?: "unknown"

// arm64 codegen target of the native engine. The default runs on every
// mainstream arm64 phone core since 2018; `-PstarlingArmArch=armv8.2-a+dotprod+fp16+i8mm`
// builds the variant with int8 matrix-multiply kernels (Tensor G3+/Pixel 8+,
// Snapdragon 8 Gen 1+), which the release workflow publishes as a separate APK.
// Each extension the target enables becomes a CPU feature NativeSupport
// requires at runtime, so a phone without it gets an explanation, not SIGILL.
val starlingArmArch = providers.gradleProperty("starlingArmArch").orElse("armv8.2-a+dotprod+fp16").get()
val cpuFeatureNames = mapOf("dotprod" to "asimddp", "fp16" to "asimdhp", "i8mm" to "i8mm")
val starlingArmExtensions = starlingArmArch.split('+').drop(1)
require(Regex("armv[89]\\.[0-9]+-a").matches(starlingArmArch.substringBefore('+'))) {
    "starlingArmArch must start with an arm64 base such as armv8.2-a: $starlingArmArch"
}
require(starlingArmExtensions.none(String::isBlank)) {
    "starlingArmArch has an empty '+' extension (malformed): $starlingArmArch"
}
require(starlingArmExtensions.all { it in cpuFeatureNames }) {
    "starlingArmArch may only enable ${cpuFeatureNames.keys}: $starlingArmArch"
}
val requiredCpuFeatures = starlingArmExtensions.map(cpuFeatureNames::getValue)

// Rust Cargo profile selector of the native engine in every variant. Matching
// the historical RelWithDebInfo default, release optimizations stay enabled
// for debug APKs too because on-device tests run the debug APK.
// `-PstarlingNativeBuildType=Debug` restores an unoptimized engine.
val starlingNativeBuildType = providers.gradleProperty("starlingNativeBuildType").orElse("RelWithDebInfo").get()
require(starlingNativeBuildType in setOf("Debug", "Release", "RelWithDebInfo", "MinSizeRel")) {
    "starlingNativeBuildType must be a build type (Debug, Release, RelWithDebInfo, MinSizeRel): $starlingNativeBuildType"
}
val rustUseReleaseProfile = starlingNativeBuildType != "Debug"

// Release signing is configured only when all four variables are present, so
// `assembleRelease` without them still works and produces an unsigned APK.
// The keystore must stay the same across releases: Android refuses to update
// an installed app with an APK signed by a different key.
val signingEnv = listOf(
    "STARLING_ANDROID_KEYSTORE",
    "STARLING_ANDROID_KEYSTORE_PASSWORD",
    "STARLING_ANDROID_KEY_ALIAS",
    "STARLING_ANDROID_KEY_PASSWORD",
).associateWith { providers.environmentVariable(it).orNull?.takeIf(String::isNotEmpty) }
val missingSigningEnv = signingEnv.filterValues { it == null }.keys
// Some but not all set is a misconfiguration, not "no signing": say which.
if (missingSigningEnv.isNotEmpty() && missingSigningEnv.size < signingEnv.size) {
    throw GradleException("Release signing is partially configured; also set: ${missingSigningEnv.joinToString()}")
}
val releaseSigning = signingEnv.takeIf { missingSigningEnv.isEmpty() }?.mapValues { requireNotNull(it.value) }

// A bad keystore path only matters when a release build will sign with it;
// checked once the task graph is known so debug builds are never blocked.
if (releaseSigning != null) {
    val keystore = file(releaseSigning.getValue("STARLING_ANDROID_KEYSTORE"))
    gradle.taskGraph.whenReady {
        if (allTasks.any { it.project == project && it.name.contains("Release") } && !keystore.isFile) {
            throw GradleException("STARLING_ANDROID_KEYSTORE does not exist: $keystore")
        }
    }
}

// Contract data shared with the Python oracles and the Rust ports
// (packages/contracts/mode-routing, insertion-boundary). The JVM tests replay its fixtures in
// place; the runtime tables ship as assets, copied at build time, so the
// app and every other port read one copy.
val contractsDir = layout.projectDirectory.dir("../../../packages/contracts")

@CacheableTask
abstract class ContractAssetsTask : DefaultTask() {
    @get:InputFiles
    @get:PathSensitive(PathSensitivity.NAME_ONLY)
    abstract val tables: ConfigurableFileCollection

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @TaskAction
    fun copy() {
        val out = outputDir.get().asFile.resolve("contracts")
        out.deleteRecursively()
        check(out.mkdirs() || out.isDirectory) { "Unable to create the contract assets directory $out" }
        tables.files.forEach { it.copyTo(out.resolve(it.name)) }
    }
}

val contractAssets = tasks.register<ContractAssetsTask>("contractAssets") {
    tables.from(
        contractsDir.file("mode-routing/spoken-commands.json"),
        contractsDir.file("mode-routing/spoken-instructions.json"),
    )
}

// Third-party notices (licenses/README.md): every runtime Maven artifact of
// the variant, licensed by the rules in licenses/android-dependencies.json,
// plus the pure-Rust engine components and fonts from licenses/components.json,
// as assets/licenses/third-party-notices.json for the Licenses screen. The
// same schema scripts/licenses/notices.py writes for the desktop app.
val repoRoot = layout.projectDirectory.dir("../../..")

abstract class BuildRustJniTask : DefaultTask() {
    @get:Input
    abstract val abis: ListProperty<String>

    @get:Input
    abstract val rustFeatures: Property<String>

    @get:Input
    abstract val releaseProfile: Property<Boolean>

    @get:Input
    abstract val apiLevel: Property<Int>

    @get:Input
    abstract val ndkDirPath: Property<String>

    @get:Input
    abstract val rustcVersion: Property<String>

    @get:Input
    abstract val effectiveArmRustFlags: Property<String>

    @get:Input
    abstract val effectiveX64RustFlags: Property<String>

    @get:InputFiles
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val rustSources: ConfigurableFileCollection

    @get:Internal
    abstract val manifestFile: RegularFileProperty

    @get:Internal
    abstract val cargoTargetDir: DirectoryProperty

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @get:javax.inject.Inject
    abstract val execOps: org.gradle.process.ExecOperations

    @TaskAction
    fun build() {
        val ndkDir = File(ndkDirPath.get())
        val hostTag = detectNdkHostTag(ndkDir)
        val binDir = ndkDir.resolve("toolchains/llvm/prebuilt/$hostTag/bin")
        val exeSuffix = if (System.getProperty("os.name").lowercase().contains("win")) ".cmd" else ""
        val api = apiLevel.get()
        val manifest = manifestFile.get().asFile
        val targetBase = cargoTargetDir.get().asFile
        val outBase = outputDir.get().asFile
        outBase.deleteRecursively()
        check(outBase.mkdirs() || outBase.isDirectory) { "Unable to create $outBase" }

        val features = rustFeatures.get()
        val useRelease = releaseProfile.get()
        val profileDir = if (useRelease) "release" else "debug"
        val abiToTriple = mapOf(
            "arm64-v8a" to "aarch64-linux-android",
            "x86_64" to "x86_64-linux-android",
        )
        val armRustFlags = effectiveArmRustFlags.get()
        val x64RustFlags = effectiveX64RustFlags.get()

        for (abi in abis.get()) {
            val triple = abiToTriple[abi]
                ?: throw GradleException("Unsupported Android ABI for Rust engine: $abi")
            val clang = binDir.resolve("$triple$api-clang$exeSuffix").absolutePath
            val clangxx = binDir.resolve("$triple$api-clang++$exeSuffix").absolutePath
            val ar = binDir.resolve("llvm-ar${if (exeSuffix.isNotEmpty()) ".exe" else ""}").absolutePath
            val tripleEnv = triple.replace('-', '_')
            val tripleUpper = tripleEnv.uppercase()
            val args = buildList {
                add("cargo")
                add("build")
                add("--locked")
                add("--manifest-path")
                add(manifest.absolutePath)
                add("--target")
                add(triple)
                add("--lib")
                add("--no-default-features")
                add("--features")
                add(features)
                if (useRelease) add("--release")
            }
            execOps.exec {
                commandLine(args)
                // Remove inherited flags so Cargo always honors our explicit
                // per-target Android ISA extensions and 16 KB ELF alignment.
                environment.remove("RUSTFLAGS")
                environment.remove("CARGO_ENCODED_RUSTFLAGS")
                environment("ANDROID_NDK_HOME", ndkDir.absolutePath)
                environment("ANDROID_NDK_ROOT", ndkDir.absolutePath)
                environment("CARGO_TARGET_DIR", targetBase.absolutePath)
                environment("CC_$tripleEnv", clang)
                environment("CXX_$tripleEnv", clangxx)
                environment("AR_$tripleEnv", ar)
                environment("CARGO_TARGET_${tripleUpper}_LINKER", clang)
                environment(
                    "CARGO_TARGET_${tripleUpper}_RUSTFLAGS",
                    if (abi == "arm64-v8a") armRustFlags else x64RustFlags,
                )
            }
            val builtSo = targetBase.resolve("$triple/$profileDir/libstarling_jni.so")
            check(builtSo.isFile) { "Cargo did not produce $builtSo" }
            val abiOut = outBase.resolve(abi)
            check(abiOut.mkdirs() || abiOut.isDirectory) { "Unable to create $abiOut" }
            builtSo.copyTo(abiOut.resolve("libstarling_jni.so"), overwrite = true)
        }
    }

    private fun detectNdkHostTag(ndkDir: File): String {
        val os = System.getProperty("os.name").lowercase()
        val arch = System.getProperty("os.arch").lowercase()
        val candidates = when {
            os.contains("mac") && (arch.contains("aarch64") || arch.contains("arm")) ->
                listOf("darwin-arm64", "darwin-x86_64")
            os.contains("mac") -> listOf("darwin-x86_64")
            os.contains("win") -> listOf("windows-x86_64")
            else -> listOf("linux-x86_64")
        }
        return candidates.firstOrNull { ndkDir.resolve("toolchains/llvm/prebuilt/$it").isDirectory }
            ?: throw GradleException("No supported NDK LLVM host prebuilt found under $ndkDir/toolchains/llvm/prebuilt")
    }
}

abstract class ThirdPartyNoticesTask : DefaultTask() {
    /** group:artifact:version of every runtime module. */
    @get:Input
    abstract val modules: ListProperty<String>

    @get:Input
    abstract val rustTargets: ListProperty<String>

    @get:Input
    abstract val rustFeatures: Property<String>

    @get:Input
    abstract val rustcReleaseVersion: Property<String>

    /** licenses/, the repository LICENSE, lockfiles, and font license files. */
    @get:InputFiles
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val licenseFiles: ConfigurableFileCollection

    @get:Internal
    abstract val root: DirectoryProperty

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @get:javax.inject.Inject
    abstract val execOps: org.gradle.process.ExecOperations

    @TaskAction
    fun generate() {
        val root = root.get().asFile
        val texts = sortedMapOf<String, String>()
        val missing = mutableListOf<String>()
        fun addText(text: String): String {
            val digest = MessageDigest.getInstance("SHA-256").digest(text.toByteArray())
            val key = digest.joinToString("") { "%02x".format(it) }.take(16)
            texts.putIfAbsent(key, text)
            return key
        }
        fun read(file: File): String =
            file.readText().replace("\r\n", "\n").lines().joinToString("\n") { it.trimEnd() }.trim() + "\n"
        fun text(spec: String, who: String): String? {
            val file = if (spec.startsWith("spdx:")) root.resolve("licenses/spdx/${spec.removePrefix("spdx:")}.txt")
            else root.resolve(spec)
            if (!file.isFile) {
                missing += "$who: $spec does not exist"
                return null
            }
            return addText(read(file))
        }

        @Suppress("UNCHECKED_CAST")
        fun json(file: File) = groovy.json.JsonSlurper().parse(file) as Map<String, Any?>
        // Every field the notices carry, as a string ("" allowed): a typo in
        // the rules or components fails here, not as a null on the screen.
        fun field(entry: Map<String, Any?>, key: String, file: String): String =
            entry[key] as? String ?: throw GradleException("$file: ${entry["match"] ?: entry["name"]} has no \"$key\"")
        @Suppress("UNCHECKED_CAST")
        val rules = json(root.resolve("licenses/android-dependencies.json"))["rules"] as List<Map<String, Any?>>
        val components = mutableListOf<Map<String, Any?>>()
        for (module in modules.get()) {
            val (group, name, version) = module.split(":")
            val rule = rules.firstOrNull { "$group:$name".startsWith(it["match"] as String) }
            if (rule == null) {
                missing += "$module: no license rule; check its license and add one to licenses/android-dependencies.json"
                continue
            }
            val specs = (rule["texts"] as? List<*>)?.takeIf { it.isNotEmpty() && it.all { t -> t is String } }
                ?.map { it as String }
                ?: throw GradleException("licenses/android-dependencies.json: ${rule["match"]} needs \"texts\", a non-empty list of strings")
            val keys = specs.mapNotNull { text(it, module) }
            val rulesFile = "licenses/android-dependencies.json"
            components += mapOf(
                "name" to "$group:$name", "version" to version, "license" to field(rule, "license", rulesFile),
                "url" to field(rule, "url", rulesFile), "texts" to keys,
            )
        }
        // Enumerate the shipped pure-Rust crate dependency graph via notices.py.
        val rustOut = temporaryDir.resolve("rust-crates.json")
        val pyArgs = buildList {
            add("python3")
            add(root.resolve("scripts/licenses/notices.py").absolutePath)
            add("--workspace")
            add(root.resolve("crates/engine-jni").absolutePath)
            add("--root-crate")
            add("starling-engine-jni")
            add("--no-default-features")
            add("--features")
            add(rustFeatures.get())
            add("--crates-only")
            for (target in rustTargets.get()) {
                add("--target")
                add(target)
            }
            add("--out")
            add(rustOut.absolutePath)
        }
        execOps.exec { commandLine(pyArgs) }
        val rustNotices = json(rustOut)
        @Suppress("UNCHECKED_CAST")
        for ((k, v) in rustNotices["texts"] as Map<String, String>) {
            texts.putIfAbsent(k, v)
        }
        @Suppress("UNCHECKED_CAST")
        for (crate in rustNotices["components"] as List<Map<String, Any?>>) {
            components += crate
        }
        val actualRustVer = rustcReleaseVersion.get()
        @Suppress("UNCHECKED_CAST")
        for (component in json(root.resolve("licenses/components.json"))["components"] as List<Map<String, Any?>>) {
            if ("android" !in (component["apps"] as List<*>)) continue
            @Suppress("UNCHECKED_CAST")
            val keys = (component["texts"] as List<String>).mapNotNull { text(it, component["name"] as String) }
            val name = field(component, "name", "licenses/components.json")
            val version = if (name == "Rust standard library" && actualRustVer.isNotBlank()) {
                actualRustVer
            } else {
                field(component, "version", "licenses/components.json")
            }
            components += mapOf(
                "name" to name,
                "version" to version,
                "license" to field(component, "license", "licenses/components.json"),
                "url" to field(component, "url", "licenses/components.json"),
                "texts" to keys,
            )
        }
        if (missing.isNotEmpty()) {
            throw GradleException("Third-party notices are incomplete:\n  " + missing.joinToString("\n  "))
        }
        val notices = mapOf(
            "schema" to 1,
            "app" to "android",
            "starling" to mapOf("license" to "MIT", "text" to addText(read(root.resolve("LICENSE")))),
            "components" to components.sortedWith(compareBy({ (it["name"] as String).lowercase() }, { it["version"] as String })),
            "texts" to texts,
        )
        val out = outputDir.get().asFile.resolve("licenses")
        out.deleteRecursively()
        check(out.mkdirs() || out.isDirectory) { "Unable to create the notices assets directory $out" }
        out.resolve("third-party-notices.json").writeText(groovy.json.JsonOutput.toJson(notices))
    }
}

/** Every external module in a resolved dependency graph, as group:artifact:version. */
fun runtimeModules(root: org.gradle.api.artifacts.result.ResolvedComponentResult): List<String> {
    val seen = mutableSetOf<org.gradle.api.artifacts.component.ComponentIdentifier>()
    val queue = ArrayDeque(listOf(root))
    val modules = sortedSetOf<String>()
    while (queue.isNotEmpty()) {
        val component = queue.removeFirst()
        if (!seen.add(component.id)) continue
        (component.id as? org.gradle.api.artifacts.component.ModuleComponentIdentifier)?.let {
            modules += "${it.group}:${it.module}:${it.version}"
        }
        component.dependencies.filterIsInstance<org.gradle.api.artifacts.result.ResolvedDependencyResult>()
            .forEach { queue += it.selected }
    }
    return modules.toList()
}

val enabledAbis = when {
    starlingArm64Only -> listOf("arm64-v8a")
    starlingX64Only -> listOf("x86_64")
    else -> listOf("arm64-v8a", "x86_64")
}
val enabledRustTargets = enabledAbis.map { abi ->
    when (abi) {
        "arm64-v8a" -> "aarch64-linux-android"
        "x86_64" -> "x86_64-linux-android"
        else -> throw GradleException("Unsupported Android ABI: $abi")
    }
}
val rustcVerboseProvider = providers.exec {
    commandLine("rustc", "--version", "--verbose")
    isIgnoreExitValue = true
}.standardOutput.asText.map { it.trim() }
val rustcReleaseProvider = rustcVerboseProvider.map { verbose ->
    Regex("""^release:\s*(\S+)""", RegexOption.MULTILINE).find(verbose)?.groupValues?.get(1).orEmpty()
}
val armExtFlags = starlingArmExtensions.map { "+$it" }
val effectiveArmRustFlagsValue = buildList {
    if (armExtFlags.isNotEmpty()) {
        add("-C target-feature=${armExtFlags.joinToString(",")}")
    }
    add("-C link-arg=-Wl,-z,max-page-size=16384")
}.joinToString(" ")
val effectiveX64RustFlagsValue = "-C link-arg=-Wl,-z,max-page-size=16384"

val rustCargoTargetDir = providers.environmentVariable("CARGO_TARGET_DIR")
    .map { layout.dir(providers.provider { file(it) }).get() }
    .orElse(repoRoot.dir("crates/engine-jni/target"))

val buildRustJni = tasks.register<BuildRustJniTask>("buildRustJni") {
    abis.set(enabledAbis)
    rustFeatures.set(starlingRustFeatures)
    releaseProfile.set(rustUseReleaseProfile)
    apiLevel.set(26)
    ndkDirPath.set(androidComponents.sdkComponents.ndkDirectory.map { it.asFile.absolutePath })
    rustcVersion.set(rustcVerboseProvider)
    effectiveArmRustFlags.set(effectiveArmRustFlagsValue)
    effectiveX64RustFlags.set(effectiveX64RustFlagsValue)
    manifestFile.set(repoRoot.file("crates/engine-jni/Cargo.toml"))
    cargoTargetDir.set(rustCargoTargetDir)
    rustSources.from(
        repoRoot.dir("crates/engine/src").asFileTree,
        repoRoot.file("crates/engine/Cargo.toml"),
        repoRoot.file("crates/engine/Cargo.lock"),
        repoRoot.dir("crates/engine-jni/src").asFileTree,
        repoRoot.file("crates/engine-jni/Cargo.toml"),
        repoRoot.file("crates/engine-jni/Cargo.lock"),
    )
}

androidComponents {
    onVariants { variant ->
        variant.sources.assets?.addGeneratedSourceDirectory(contractAssets, ContractAssetsTask::outputDir)
        variant.sources.jniLibs?.addGeneratedSourceDirectory(buildRustJni, BuildRustJniTask::outputDir)
        val notices = tasks.register<ThirdPartyNoticesTask>("${variant.name}ThirdPartyNotices") {
            modules.set(variant.runtimeConfiguration.incoming.resolutionResult.rootComponent.map(::runtimeModules))
            rustTargets.set(enabledRustTargets)
            rustFeatures.set(starlingRustFeatures)
            rustcReleaseVersion.set(rustcReleaseProvider)
            root.set(repoRoot)
            licenseFiles.from(
                repoRoot.dir("licenses"),
                repoRoot.file("LICENSE"),
                repoRoot.file("scripts/licenses/notices.py"),
                repoRoot.file("crates/engine-jni/Cargo.toml"),
                repoRoot.file("crates/engine-jni/Cargo.lock"),
                repoRoot.file("crates/engine/Cargo.toml"),
                repoRoot.dir("assets/fonts").asFileTree.matching { include("*.txt") },
            )
        }
        variant.sources.assets?.addGeneratedSourceDirectory(notices, ThirdPartyNoticesTask::outputDir)
    }
}

tasks.withType<Test>().configureEach {
    // Run JVM unit test classes across parallel forks so heavy tests (such as
    // FlacTest's fidelity-corpus round-trips) overlap with the rest of the suite.
    maxParallelForks = (Runtime.getRuntime().availableProcessors() / 2).coerceAtLeast(1)
    systemProperty("starling.contracts", contractsDir.asFile.absolutePath)
    inputs.dir(contractsDir.dir("mode-routing")).withPropertyName("contracts").withPathSensitivity(PathSensitivity.RELATIVE)
    inputs.dir(contractsDir.dir("insertion-boundary")).withPropertyName("boundaryContract")
        .withPathSensitivity(PathSensitivity.RELATIVE)
    inputs.file(contractsDir.file("fidelity-corpus/corpus.json")).withPropertyName("fidelityCorpus")
        .withPathSensitivity(PathSensitivity.NONE)
    inputs.file(repoRoot.file("tests/fixtures/2086-149220-0033.wav")).withPropertyName("audioFixture")
        .withPathSensitivity(PathSensitivity.NONE)
    inputs.file(repoRoot.file("crates/engine-jni/src/session.rs")).withPropertyName("jniSession")
        .withPathSensitivity(PathSensitivity.NONE)
    inputs.file("src/main/assets/modes/android-profiles.json").withPropertyName("shippedProfiles")
        .withPathSensitivity(PathSensitivity.NONE)
}

android {
    namespace = "dev.starling.mobile"
    compileSdk = 37

    defaultConfig {
        applicationId = "dev.starling.mobile"
        minSdk = 26
        targetSdk = 36
        versionCode = starlingVersionCode
        versionName = starlingVersionName
        buildConfigField("boolean", "PLAY_STORE", "$starlingPlayStore")
        buildConfigField("String", "ARM64_ARCH", "\"$starlingArmArch\"")
        buildConfigField(
            "String[]",
            "ARM64_REQUIRED_CPU_FEATURES",
            requiredCpuFeatures.joinToString(prefix = "{", postfix = "}") { "\"$it\"" },
        )
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk {
            abiFilters += enabledAbis
        }
    }

    ndkVersion = "28.2.13676358"

    signingConfigs {
        if (releaseSigning != null) {
            create("release") {
                storeFile = file(releaseSigning.getValue("STARLING_ANDROID_KEYSTORE"))
                storePassword = releaseSigning.getValue("STARLING_ANDROID_KEYSTORE_PASSWORD")
                keyAlias = releaseSigning.getValue("STARLING_ANDROID_KEY_ALIAS")
                keyPassword = releaseSigning.getValue("STARLING_ANDROID_KEY_PASSWORD")
            }
        }
    }

    // Experimental builds overlay the user-visible names. A release-source-set
    // overlay outranks src/main, whereas resValue would collide with the same
    // names in src/main/res/values/strings.xml.
    if (starlingExperimental) {
        sourceSets.getByName("release").res.srcDir("src/experimental/res")
    }

    // Play Store builds strip MANAGE_EXTERNAL_STORAGE via a manifest overlay
    // (Google Play rejects it for non-file-manager apps) and hide the shared-
    // storage toggle via BuildConfig.PLAY_STORE.
    if (starlingPlayStore) {
        sourceSets.getByName("release").manifest.srcFile("src/play/AndroidManifest.xml")
        sourceSets.getByName("debug").manifest.srcFile("src/play/AndroidManifest.xml")
    }

    buildTypes {
        // Installs beside a release build, so device tests never need to
        // uninstall (and wipe) the app someone actually uses.
        debug {
            applicationIdSuffix = ".debug"
            buildConfigField("String", "GIT_SHA", "\"$starlingGitSha\"")
        }
        release {
            if (starlingExperimental) {
                applicationIdSuffix = ".experimental"
            }
            if (releaseSigning != null) signingConfig = signingConfigs.getByName("release")
            isMinifyEnabled = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    buildFeatures {
        aidl = true
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    packaging {
        resources.excludes += "/META-INF/{AL2.0,LGPL2.1}"
    }
}

dependencies {
    implementation("androidx.core:core:1.20.0")
    // HTTP client for model downloads. Keep OkHttp and MockWebServer on the
    // same version so tests exercise one implementation.
    implementation("com.squareup.okhttp3:okhttp:5.5.1")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20261213")
    testImplementation("com.squareup.okhttp3:mockwebserver:5.5.1")
    androidTestImplementation("androidx.test:runner:1.7.0")
    androidTestImplementation("androidx.test:core:1.7.0")
    androidTestImplementation("androidx.test:rules:1.7.0")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
}
