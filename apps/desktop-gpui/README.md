# Starling desktop Rust workspace

This Cargo workspace holds Starling's desktop Rust core: the resident dictation
daemon (`starlingd`), the `starling` CLI, the native floating pill
(`starling-pill`), and the platform, insertion, processing, storage, and
runtime crates.

The on-demand Electron + Effect desktop UI lives in
[`apps/desktop/`](../desktop/README.md) and connects to `starlingd` over
Resident IPC v1. The legacy GPUI desktop UI (`crates/app` / `starling-gpui`)
was removed; shared Plumage fonts now live in [`assets/fonts/`](../../assets/fonts/).

## Workspace layout

| Crate | Binaries | Role |
| --- | --- | --- |
| `crates/resident` (`starling-resident`) | `starlingd`, `starling` | Always-on resident daemon and CLI for `apps/desktop`. Directly links pure-Rust `starling-engine` (Cohere 2.0-nano, Cohere 2.0 2B, Silero VAD) with 5-minute idle eviction, `store_v2` SQLite + FLAC history, 3-tier cleanup, and Resident IPC v1. |
| `crates/pill` (`starling-pill`) | `pill-snapshot` | Cross-platform floating recording pill rendered with `tiny-skia` and `cosmic-text` (Wayland, X11, Windows, macOS). Driven by `starlingd`. |
| `crates/platform` (`starling-platform`) | — | OS orchestration without UI dependencies: global shortcuts (`global-hotkey` and Wayland GlobalShortcuts portal), active-app metadata, system checks, screen-reader announcements, clipboard, audio ducking, and focus-safe delivery. |
| `crates/insertion` (`starling-insertion`) | — | Focus-safe cross-app text insertion and AT-SPI cursor-boundary reads (X11, Wayland, Windows, macOS). |
| `crates/processing` (`starling-processing`) | — | Staged draft editor, mode routing, spoken commands/instructions, and transcript cleanup providers. |
| `crates/dictation` (`starling-dictation`) | — | Audio prep, `cpal` capture (with Bluetooth HFP avoidance), `rodio` playback, `store_v2` (SQLite + fsynced audio journals + FLAC), `starling-serve` HTTP/WS client, sidecar supervisor, fidelity checks, speedcheck, and vocabulary miner. |
| `crates/runtime` (`starling-runtime`) | — | Versioned capture, jobs, context/mode, documents/revisions, and delivery state machines. |
| `crates/host` (`starling-runtime-host`) | `starling-runtime-host`, `mcp-dictation`, `renderer-double` | Per-user recording host and stdio MCP dictation bridge ([`docs/mcp-dictation.md`](../../docs/mcp-dictation.md)). |

## Build and test

`rust-toolchain.toml` pins the workspace to Rust `1.100.1`; `rustup` installs
it automatically when you invoke Cargo in this directory.

```bash
cd apps/desktop-gpui

# Resident daemon and CLI (used by apps/desktop)
cargo build --locked -p starling-resident --bins

# Workspace tests
cargo test --locked --workspace
```

Linux needs a Wayland or X11 session, Vulkan loader, fontconfig, and a
PipeWire/PulseAudio microphone source.

## Packaging

Nightly desktop releases (`.github/workflows/package-desktop.yml`) package the
Electron UI (`apps/desktop/`) together with `starlingd` and `starling` for
Linux x64, Windows x64, and macOS arm64.

To stage standalone `starling-serve` binaries locally for `starling-dictation`
integration tests, use `scripts/stage-engines.sh`:

```bash
scripts/stage-engines.sh --cpu build-cpu/starling-serve \
  [--vulkan build-vulkan/starling-serve] --out /tmp/engines
```
