# Try the nightly master build

Open [Nightly releases](https://github.com/sims1253/starling/releases?q=nightly&expanded=true)
and pick the latest **Pre-release** entry. Download the archive for your
machine and its matching `.sha256` file from **Assets**. No GitHub account or
compiler is needed.

The nightly workflow (`.github/workflows/nightly.yml`) runs daily at 03:23 UTC
and builds only when `master` has moved since the last published nightly. It
publishes all five packages together before removing older nightlies; failed
runs leave the previous nightly intact. Tagged stable releases keep GitHub's
**Latest** label.

## Downloads

| Platform | Asset |
| --- | --- |
| Linux desktop (x64) | `starling-desktop-linux-x64.tar.gz` |
| Windows desktop (x64) | `starling-desktop-windows-x64.zip` |
| macOS desktop (Apple Silicon) | `starling-desktop-macos-arm64.zip` |
| Android (arm64) | `starling-mobile-arm64.apk` |
| iOS Simulator (unsigned) | `starling-ios-simulator.zip` |

Every desktop archive bundles the on-demand Electron + Effect UI, the resident
Rust daemon (`starlingd`) with the floating recording pill, the pure-Rust
CubeCL/SIMD speech engine, and the `starling` CLI (placed next to `starlingd`
under `resources/`, or `Contents/Resources` on macOS).

## Desktop (Linux, Windows, macOS)

1. Verify the checksum (`sha256sum -c starling-desktop-linux-x64.tar.gz.sha256`
   on Linux, `shasum -a 256 -c` on macOS).
2. Extract the archive and launch Starling. Electron starts `starlingd`
   automatically; closing the last window exits Electron while dictation and
   the floating pill continue in `starlingd`. To stop everything, choose
   **Quit** from the tray icon (Windows, and Linux desktops with tray support).
3. Open **Models** to download or register **Cohere Transcribe 2.0-nano**
   (450M) or **Cohere Transcribe 2.0** (2B), then test capture in
   **Quick setup** or **Scratchpad**.

Linux requires Ubuntu 24.04 or a compatible distro with Wayland or X11,
PipeWire/PulseAudio, and these system libraries:

```bash
sudo apt install libasound2t64 libxcb1 libxkbcommon0 libxkbcommon-x11-0 \
  libwayland-client0 libvulkan1 libfontconfig1
```

The app asks GitHub whether a newer nightly exists and shows a link when there
is one. It installs nothing itself. Set `STARLING_UPDATE_CHECK=0` to turn the
check off.

Windows and macOS nightlies are unsigned and not notarized, so the OS may show
a security prompt on first launch.

## Android

Download and open `starling-mobile-arm64.apk` on an arm64 Android phone
(Android 8.0+ with ARMv8.2 dotprod/FP16). Allow installs from your browser or
file manager when prompted.

It installs as **Starling Experimental** (`dev.starling.mobile.experimental`)
beside the regular app, with its own settings and recordings. Future nightly
APKs update in place using the repository's persistent signing key.

Open the app and tap **Download recommended model** to fetch **Cohere
Transcribe 2.0 Nano** (371 MB). Transcription runs offline on the pure-Rust
engine (CubeCL Vulkan/WGPU GPU with automatic NEON CPU fallback). Tap **Keep
models across reinstalls** to store models in `Starling/models` on shared
storage. To dictate into other apps, enable **Starling Experimental Voice
Input** in Android keyboard settings. See [`apps/mobile/README.md`](../apps/mobile/README.md)
for details.

## iOS Simulator

`starling-ios-simulator.zip` contains an unsigned Simulator build of the
standalone SwiftUI recorder (`apps/ios/`). A physical-device IPA requires Apple
signing and provisioning. The iOS recorder connects to a standalone
`starling-serve` server over HTTP/WebSocket.

## Standalone server (`starling-serve`)

Tagged releases publish standalone `starling-serve-<platform>-<backend>`
archives (CPU, Vulkan, CUDA, ROCm, Metal). See [`docs/native-serving.md`](native-serving.md)
and [`docs/release-runtime.md`](release-runtime.md) for downloads and driver
prerequisites.

## Bug reports

Each nightly release notes the exact `master` commit SHA it was built from.
Include that SHA, your OS, active backend (GPU or CPU), model, and steps to
reproduce when filing an issue.
