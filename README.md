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

The repository also maintains the standalone C++/GGML HTTP server
(`starling-serve`), the currently packaged GPUI desktop app (`starling-gpui`),
and a standalone iOS recorder (`apps/ios`). See
[architecture and platform status](docs/monorepo.md) for what each target runs
today.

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

To run the currently packaged GPUI desktop app instead, build from
[`apps/desktop-gpui/`](apps/desktop-gpui/README.md):

```bash
cd apps/desktop-gpui
cargo run -p starling-gpui --release
```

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
  connects to a `starling-serve` endpoint over HTTP and WebSocket.

## Standalone native server (`starling-serve`)

If you want an OpenAI-compatible HTTP and WebSocket server without building
from source, download a `starling-serve-<platform>-<backend>` archive from
[GitHub releases](https://github.com/sims1253/starling/releases). On Linux with
the CPU build:

```bash
tar xzf starling-serve-linux-cpu.tar.gz
sha256sum -c starling-serve-linux-cpu.sha256
./starling-serve-linux-cpu --model cohere2 --gguf /path/to/model.gguf --port 8181
```

Each archive includes `RUNTIME.md` ([`docs/release-runtime.md`](docs/release-runtime.md))
listing the drivers and system libraries that build requires.

To build `starling-serve` from source (CMake, C++17 compiler, Git, Bash):

```bash
git submodule update --init --recursive
cmake -B build -DSTARLING_SERVE=ON
cmake --build build -j --target starling-serve
./build/starling-serve --model cohere2 --gguf /path/to/model.gguf --port 8181
```

Send a 16 kHz WAV file to the OpenAI-compatible endpoint:

```bash
curl http://127.0.0.1:8181/v1/audio/transcriptions \
  -F model=cohere2 -F file=@recording.wav
```

`POST /v1/audio/transcriptions` accepts 16 kHz WAV and returns `{"text":"…"}`.
`GET /v1/models` returns the loaded model, and live dictation uses `WS /stream`.
Read the [API contract](docs/api.md) before connecting a third-party client.

## Dictation guarantees

Recognition stores raw text. Apps keep audio on disk so failed runs can be
retried without losing recordings. Vocabulary hints and cleanup tiers stay
separate from the raw transcript and never silently overwrite it.

## Workspace

| Component | Location |
| --- | --- |
| Pure-Rust CubeCL/SIMD engine (Cohere 2.0, Silero VAD) | [`crates/engine/`](crates/engine/) |
| Pure-Rust Android JNI bridge (`libstarling_jni.so`) | [`crates/engine-jni/`](crates/engine-jni/) |
| On-demand Electron + Effect desktop UI | [`apps/desktop/`](apps/desktop/) |
| Resident daemon (`starlingd`), floating pill, platform/insertion crates, and GPUI desktop app | [`apps/desktop-gpui/`](apps/desktop-gpui/) |
| Android recorder and voice keyboard | [`apps/mobile/`](apps/mobile/) |
| iOS recorder | [`apps/ios/`](apps/ios/) |
| Native C++/GGML server and engine source | [`backends/native/`](backends/native/) · `cpp/` |
| Quant recipes, catalog, and artifact checks | [`quants/`](quants/) |
| Shared IPC, HTTP, and behavior contracts | [`packages/contracts/`](packages/contracts/) |
| Python converters, golden capture, parity and server tests | [`scripts/`](scripts/) · [`tests/`](tests/) · [`tools/starling_ggml.py`](tools/starling_ggml.py) |

The root `pyproject.toml` holds the Python dev and conversion tools (`uv run
pytest tests -q` runs the CPU test suite; `uv run --group convert ...` runs the
GGUF converters). The retired Python/CUDA research backend lives at the git tag
`python-research-final`.

## Documentation

[Architecture and platform status](docs/monorepo.md) · [Models](docs/models.md) ·
[API](docs/api.md) · [Native serving](docs/native-serving.md) ·
[Runtime prerequisites](docs/release-runtime.md) ·
[Nightly builds](docs/experimental-releases.md) ·
[Quantization tools](quants/README.md) · [Quantization notes](docs/quantization.md) ·
[Benchmarks](docs/benchmarks.md) · [GGML engine notes](docs/ggml-engine.md) ·
[Fast Vulkan engines](docs/fast-engine.md) ·
[Coding-agent dictation (MCP)](docs/mcp-dictation.md) ·
[Dependency policy](docs/dependency-policy.md) · [Glossary](GLOSSARY.md)
