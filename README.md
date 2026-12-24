# Starling

<img align="right" src="assets/branding/starling-logo.webp" alt="Starling logo: a watercolor starling and sound wave inside a golden hexagon" width="160" height="160">

Local speech recognition for desktop, phone, and self-hosted servers. Starling
runs speech models on CPU or GPU without Python or a cloud account.

The active engine is [`crates/engine/`](crates/engine/), a pure-Rust runtime
built on CubeCL (Vulkan, Metal, CUDA, ROCm, WGPU) with AVX2 and NEON CPU SIMD
fallback. It runs **Cohere Transcribe 2.0-nano** (450M), **Cohere Transcribe
2.0** (2B), and pure-Rust **Silero VAD v5**. Desktop dictation runs in the
resident Rust daemon (`starlingd`) with a native floating pill and an on-demand
Electron + Effect UI ([`apps/desktop/`](apps/desktop/)). Android runs the same
pure-Rust engine on device through [`crates/engine-jni/`](crates/engine-jni/).
See [architecture and platform status](docs/monorepo.md) for what each target
runs today.

<br clear="right">

## Desktop (resident daemon + Electron UI)

Everyday dictation lives in `starlingd` (microphone capture, global hotkeys,
floating pill, local history, and pure-Rust inference). Opening the Electron UI
connects over Resident IPC v1; closing the last window quits Electron so idle
memory stays in the Rust daemon.

```bash
# Build starlingd and the CLI (requires the Rust toolchain pinned in apps/desktop-gpui)
(cd apps/desktop-gpui && cargo build --locked -p starling-resident --bins)

# Launch the on-demand Electron + Effect UI (requires Node 24.12+)
cd apps/desktop
npm ci --allow-remote=root
npm exec -- install-electron
STARLINGD_BIN="$PWD/../desktop-gpui/target/debug/starlingd" npm run dev
```

See [apps/desktop/README.md](apps/desktop/README.md) for mock mode, socket
options, and verification commands.

## Nightly builds

[Nightly releases](https://github.com/sims1253/starling/releases?q=nightly&expanded=true)
publish portable desktop archives (Linux x64, Windows x64, macOS arm64 — each
bundling the Electron UI, `starlingd`, the floating pill, and `starling` CLI),
the signed arm64 Android APK, and an unsigned iOS Simulator app whenever
`master` changes. Read the [nightly install guide](docs/experimental-releases.md)
for downloads and setup steps.

## Android and iOS

- **Android** ([`apps/mobile/`](apps/mobile/README.md)): native Kotlin recorder,
  voice keyboard, and system speech recognizer backed by the pure-Rust
  `libstarling_jni.so` engine and Cohere Transcribe 2.0-nano. Audio stays on
  the phone.
- **iOS** ([`apps/ios/`](apps/ios/README.md)): standalone SwiftUI recorder that
  connects to an OpenAI-compatible transcription endpoint over HTTP/WebSocket.

## Workspace

| Component | Location |
| --- | --- |
| Pure-Rust CubeCL/SIMD engine (Cohere 2.0, Silero VAD) | [`crates/engine/`](crates/engine/) |
| Pure-Rust Android JNI bridge (`libstarling_jni.so`) | [`crates/engine-jni/`](crates/engine-jni/) |
| On-demand Electron + Effect desktop UI | [`apps/desktop/`](apps/desktop/) |
| Resident daemon (`starlingd`), floating pill, and desktop Rust core crates | [`apps/desktop-gpui/`](apps/desktop-gpui/README.md) |
| Android recorder and voice keyboard | [`apps/mobile/`](apps/mobile/) |
| iOS recorder | [`apps/ios/`](apps/ios/) |
| Shared IPC, HTTP, and behavior contracts | [`packages/contracts/`](packages/contracts/) |
| Conversion, licensing, and nightly release scripts | [`scripts/`](scripts/) · [`tests/`](tests/) |

## Documentation

[Architecture and platform status](docs/monorepo.md) · [Models](docs/models.md) ·
[API](docs/api.md) · [Nightly builds](docs/experimental-releases.md) ·
[Dependency policy](docs/dependency-policy.md) · [Glossary](GLOSSARY.md)
