# Starling architecture and platform status

Starling runs local speech recognition across desktop, mobile, and self-hosted
servers. Every target keeps CPU as a baseline and adds GPU acceleration behind
its engine boundary.

## Architecture

```mermaid
flowchart LR
  Electron["Desktop UI · Electron + Effect<br/>apps/desktop (on-demand)"] -->|Resident IPC v1| Daemon["starlingd + starling-pill<br/>apps/desktop-gpui/crates/resident"]
  Daemon --> RustEngine["starling-engine · Pure Rust<br/>crates/engine (CubeCL GPU + AVX2/NEON)"]
  Android["Android · Kotlin<br/>apps/mobile (recorder + voice keyboard)"] -->|JNI| RustJni["libstarling_jni.so<br/>crates/engine-jni"]
  RustJni --> RustEngine
  Gpui["Desktop UI · Rust GPUI<br/>starling-gpui"] -->|HTTP / WS| Serve["starling-serve · C++/GGML<br/>backends/native + cpp"]
  iOS["iOS · SwiftUI<br/>apps/ios (recorder)"] -->|HTTP / WS| Serve
```

Two inference stacks coexist during the transition to pure Rust:

- **Pure-Rust stack (`crates/engine/`, `crates/engine-jni/`, `starlingd`,
  `apps/desktop/`, `apps/mobile/`):** CubeCL GPU backends (Vulkan, Metal, CUDA,
  ROCm, WGPU) with AVX2/NEON CPU SIMD fallback. Runs Cohere Transcribe
  2.0-nano (450M), Cohere Transcribe 2.0 (2B), and pure-Rust Silero VAD v5.
- **C++/GGML stack (`cpp/`, `backends/native/`, `starling-serve`,
  `starling-gpui`, `apps/ios/`):** `libstarling_ggml` (ABI 12) behind the
  OpenAI-compatible HTTP and WebSocket server. Supports `cohere2`, `parakeet`,
  `moss`, `ark`, `ark06`, `granite`, `qwen3`, `qwen3_06`, and `s1`.

Each build system owns its own boundary: Cargo owns `crates/engine*` and
`apps/desktop-gpui/`, npm owns `apps/desktop/`, Gradle + Cargo own
`apps/mobile/`, CMake owns `backends/native/` and `cpp/`, SwiftPM + XcodeGen
own `apps/ios/`, and `uv` owns the root dev/conversion scripts and `quants/`.

## Workspace map

| Path | Ownership |
| --- | --- |
| `crates/engine` | Pure-Rust CubeCL + SIMD speech engine (`Cohere2Model`, `SileroVad`, GGUF and safetensors loaders) |
| `crates/engine-jni` | Panic-fenced Android JNI library (`libstarling_jni.so`, ABI 12) |
| `apps/desktop` | On-demand Electron + Effect desktop UI talking to `starlingd` over Resident IPC v1 |
| `apps/desktop-gpui` | Desktop Rust workspace: `resident` (`starlingd`, `starling`), `pill`, `platform`, `insertion`, `processing`, `dictation`, `runtime`, `host`, and `app` (`starling-gpui`) |
| `apps/mobile` | Native Kotlin Android recorder, voice keyboard, and system speech recognizer |
| `apps/ios` | Standalone SwiftUI iOS recorder (HTTP/WS client for `starling-serve`) |
| `backends/native`, `cpp` | C++/GGML engine (`libstarling_ggml`), `starling-serve`, `starling-quantize`, `starling-bench` |
| `packages/contracts` | Shared schemas and fixtures (`resident-ipc`, `openapi.json`, `runtime-protocol`, `insertion-boundary`, `mode-routing`, `fidelity-corpus`, `capabilities`, `insight-events`, `multilingual`, `personalization`) |
| `quants` | Calibrated GGUF quant recipes and catalog validation CLI |
| `scripts`, `tests`, `tools`, `benchmarks` | GGUF converters, golden capture, parity/conformance suites, paired benchmark harness |

The retired Python/CUDA research backend (`src/starling`, `backends/python`)
remains archived at git tag `python-research-final`.

## Platform status

| Target | Active runtime | Notes |
| --- | --- | --- |
| Linux desktop | `starlingd` + `apps/desktop` (Electron) and `starling-gpui` | Experimental releases currently package `starling-gpui`; Electron + `starlingd` is tested in `desktop-electron.yml` |
| Windows desktop | `starlingd` + `apps/desktop` (Electron) and `starling-gpui` | Experimental releases package unsigned `starling-gpui` zip archives; named-pipe host tests run on Windows CI |
| macOS desktop | `starling-gpui` (universal DMG) and `starlingd` + `apps/desktop` | CI compiles and packages unsigned universal `Starling.app` DMG; notarization is separate |
| Android | Pure-Rust `libstarling_jni.so` (Cohere 2.0-nano) | Recorder, voice keyboard, and system speech recognizer run offline; tested on emulator CI |
| iOS / iPadOS | SwiftUI recorder -> `starling-serve` | Standalone recorder with share/copy (no keyboard extension or on-device engine) |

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
