# Starling Mobile (Android)

Starling Mobile is a native Kotlin Android app that transcribes speech on the
phone. It records 16 kHz mono PCM16 audio to app-private storage, transcribes
it with the embedded pure-Rust engine (`crates/engine-jni`), and saves the
exact model output as the raw transcript. Audio stays on the phone; the network
is only used to download models.

While you speak, the same 16 kHz chunks feed live partial transcripts to the
recorder, the Starling Voice Input keyboard, and the Android system speech
recognizer. Stopping a take saves the WAV first and then finalizes the
transcript.

## Engine and models

The app compiles [`crates/engine-jni/`](../../crates/engine-jni/) into
`libstarling_jni.so` using Cargo and the Android NDK (zero CMake, zero C++,
zero GGML). On phones with a supported Vulkan driver, inference runs on CubeCL
(`wgpu` by default) and falls back automatically to pure-Rust NEON CPU SIMD on
driver errors or software-Vulkan emulators.

Tap **Download recommended model** to fetch **Cohere Transcribe 2.0 Nano**
(`cohere2-nano-q4pw-q8.gguf`, 371 MB) from
[`scholzmx/cohere-transcribe-2.0-nano-gguf`](https://huggingface.co/scholzmx/cohere-transcribe-2.0-nano-gguf).
Downloads pin an exact commit, resume across restarts, and verify SHA-256
before replacing the active model (`engine/ModelCatalog.kt`). You can also
import a local Cohere Transcribe 2 `.gguf` file with **Import model (.gguf)**;
unrelated or unsupported GGUF architectures are rejected before promotion.

Models live in app-private storage by default. On Android 11+, tap **Keep
models across reinstalls** and grant *All files access* to store them in
`Starling/models` on shared storage, where release, experimental, and debug
builds share the same files across uninstalls.

The `arm64-v8a` build targets `armv8.2-a+dotprod+fp16` (mainstream arm64 phone
cores since 2018). On older CPUs, `NativeSupport` refuses inference with an
explanation instead of crashing with `SIGILL`. CPU inference runs on
performance cores only (`RAYON_NUM_THREADS`), and the loaded model unloads
under memory pressure or after 60 seconds idle.

## Prerequisites

- JDK 17 and Android SDK (`compileSdk = 37`, `targetSdk = 36`, `minSdk = 26`).
- Android NDK `28.2.13676358`.
- Rust toolchain with `aarch64-linux-android` and `x86_64-linux-android`
  targets (CI pins Rust `1.98.1`).

## Build and test

From `apps/mobile/`:

```bash
./gradlew testDebugUnitTest
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Useful Gradle flags:

- `-PstarlingRustFeatures=wgpu|vulkan|cpu-only` (default `wgpu`).
- `-PstarlingNativeBuildType=Debug` for an unoptimized native debug build
  (default `RelWithDebInfo`, which uses Cargo `--release`).
- `-PstarlingArm64Only=true` to skip `x86_64`.
- `-PstarlingArmArch=armv8.2-a+dotprod+fp16+i8mm` to enable `i8mm` codegen.

Debug builds install as **Starling Debug** (`dev.starling.mobile.debug`) beside
release or experimental installs. For the emulator E2E journey and audio
verifier, see [`e2e/README.md`](e2e/README.md).

## Voice keyboard, staging, and system recognition

Enable **Starling Voice Input** in Android keyboard settings to dictate into
other apps. The **⌨** key returns to your previous keyboard.

- **Boundary rules:** before committing text, the keyboard reads up to 128
  characters before the cursor (`getTextBeforeCursor`) to add a leading space
  or adjust leading case when continuing a sentence
  (`packages/contracts/insertion-boundary/`). Password and incognito fields
  (`IME_FLAG_NO_PERSONALIZED_LEARNING`) are never read, and verbatim modes
  skip adjustments. Boundary-adjusted text is stored as a derived revision
  while the raw transcript stays untouched.
- **Modes:** long-press Record or tap the mode chip to pick **Direct** (live
  composing text committed on Stop), **Draft** (editable proposal above the
  keyboard with spoken punctuation/layout rules and word replacement before
  explicit **Insert**), or **Message** (Draft plus the field's editor action).
- **Private fields:** password and incognito fields create ephemeral takes that
  never appear in history and delete their WAV and transcript once settled.
- **Foreground capture:** keyboard takes keep recording across screen locks or
  app switches through a microphone foreground service with a Stop action in
  its notification. If focus leaves the original field, composing text is
  cleared and the final transcript waits for explicit insertion or copy.
- **Live fallback:** the WAV on disk is always the source of truth. If live
  streaming fails or falls behind, Starling drops the live session and
  transcribes the saved WAV after Stop.
- **System speech recognizer:** `StarlingRecognitionService` and
  `RecognizeSpeechActivity` (`ACTION_RECOGNIZE_SPEECH`) let open-source
  keyboards (such as HeliBoard) and apps delegate voice input to Starling.
  Every dictation still appears in Saved recordings for retry or deletion.

## Release builds and signing

[Nightly releases](https://github.com/sims1253/starling/releases?q=nightly&expanded=true)
publish a signed arm64 APK (`starling-mobile-arm64.apk`, installed as
**Starling Experimental**, `dev.starling.mobile.experimental`) whenever
`master` changes. Tagged `v*` or `android-v*` releases publish signed APKs via
`.github/workflows/release-android.yml`.

Release signing reads four secrets (`STARLING_ANDROID_KEYSTORE_BASE64`,
`STARLING_ANDROID_KEYSTORE_PASSWORD`, `STARLING_ANDROID_KEY_ALIAS`,
`STARLING_ANDROID_KEY_PASSWORD`). Create the keystore once and keep it so
Android allows in-place updates:

```bash
keytool -genkeypair -keystore starling-release.jks -storetype PKCS12 \
  -alias starling -keyalg RSA -keysize 3072 -validity 10000 \
  -dname "CN=Starling Mobile"
gh secret set STARLING_ANDROID_KEYSTORE_BASE64 < <(base64 -w0 starling-release.jks)
gh secret set STARLING_ANDROID_KEYSTORE_PASSWORD
gh secret set STARLING_ANDROID_KEY_ALIAS --body starling
gh secret set STARLING_ANDROID_KEY_PASSWORD
```

Local release builds read the same four names from environment variables
(`STARLING_ANDROID_KEYSTORE` as a file path) and produce an unsigned APK if
they are unset.

## Limitations

- The voice keyboard is Android-only; [`apps/ios/`](../ios/README.md) is a
  standalone recorder.
- Hardware push-to-talk keys are not wired yet.
- Model weights are downloaded on demand and are not bundled inside the APK.
