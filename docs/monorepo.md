# Starling architecture and platform status

Starling runs local speech recognition across desktop and mobile using a
pure-Rust inference engine (`starling-engine`). Every target keeps CPU SIMD as
a baseline and adds CubeCL GPU acceleration behind its engine boundary.

## Architecture

```mermaid
flowchart LR
  Electron["Desktop UI · Electron + Effect<br/>apps/desktop (on-demand)"] -->|Resident IPC v1| Daemon["starlingd + starling-pill<br/>apps/desktop-gpui/crates/resident"]
  Daemon --> RustEngine["starling-engine · Pure Rust<br/>crates/engine (CubeCL GPU + AVX2/NEON)"]
  Android["Android · Kotlin<br/>apps/mobile (recorder + voice keyboard)"] -->|JNI| RustJni["libstarling_jni.so<br/>crates/engine-jni"]
  RustJni --> RustEngine
  iOS["iOS · SwiftUI<br/>apps/ios (recorder)"] -->|HTTP / WS| Api["OpenAI-compatible server<br/>(docs/api.md)"]
```

Each build system owns its own boundary: Cargo owns `crates/engine*` and
`apps/desktop-gpui/`, npm owns `apps/desktop/`, Gradle + Cargo own
`apps/mobile/`, SwiftPM + XcodeGen own `apps/ios/`, and `uv` owns the root
Python tooling.

## Workspace map

| Path | Ownership |
| --- | --- |
| `crates/engine` | Pure-Rust CubeCL + SIMD speech engine (`Cohere2Model`, `SileroVad`, GGUF and safetensors loaders) |
| `crates/engine-jni` | Panic-fenced Android JNI library (`libstarling_jni.so`, ABI 12) |
| `apps/desktop` | On-demand Electron + Effect desktop UI talking to `starlingd` over Resident IPC v1 |
| `apps/desktop-gpui` | Desktop Rust workspace: `resident` (`starlingd`, `starling`), `pill`, `platform`, `insertion`, `processing`, `dictation` |
| `apps/mobile` | Native Kotlin Android recorder, voice keyboard, and system speech recognizer |
| `apps/ios` | Standalone SwiftUI iOS recorder (HTTP/WS client for OpenAI-compatible transcription servers) |
| `packages/contracts` | Shared schemas and fixtures (`resident-ipc`, `openapi.json`, `insertion-boundary`, `mode-routing`, `fidelity-corpus`) |
| `scripts`, `tests` | Cohere2 GGUF converter, third-party license notices, nightly release tooling |

## Platform status

| Target | Active runtime | Notes |
| --- | --- | --- |
| Linux desktop | `starlingd` + `apps/desktop` (Electron) | Packaged in nightly releases (`starling-desktop-linux-x64.tar.gz`) |
| Windows desktop | `starlingd` + `apps/desktop` (Electron) | Packaged in nightly releases (`starling-desktop-windows-x64.zip`, unsigned); named-pipe transport tests run on Windows CI |
| macOS desktop | `starlingd` + `apps/desktop` (Electron) | Packaged in nightly releases (`starling-desktop-macos-arm64.zip`, not notarized) |
| Android | Pure-Rust `libstarling_jni.so` (Cohere 2.0-nano) | Recorder, voice keyboard, and system speech recognizer run offline; signed arm64 APK in nightly releases |
| iOS / iPadOS | SwiftUI recorder -> HTTP/WS server | Standalone recorder with share/copy (unsigned Simulator zip in nightly releases; no keyboard extension or on-device engine) |

## Durability and fidelity rules

Every app follows the same data-safety rules:

1. **Audio is written to disk before transcription.** Desktop writes append-only
   fsynced audio journals (`store_v2`); Android writes private WAV files first.
   Errors, timeouts, crashes, or model switches keep the audio available for
   retry or export.
2. **Raw transcripts are never overwritten.** Cleanup tiers (`Raw`, `Polish`,
   `Enhanced`), dictionary replacements, and boundary adjustments are stored as
   separate versions alongside the raw recognition output.
3. **Delivery is explicit or focus-verified.** Keyboard and desktop insertion
   checks focus and boundary rules before writing, and skips reading password
   or incognito fields.
4. **Failures stay visible.** An empty transcript or failed live stream is
   surfaced and falls back to transcribing the saved audio instead of silently
   dropping speech.
