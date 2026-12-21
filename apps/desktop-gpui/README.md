# Starling desktop Rust workspace

This Cargo workspace holds Starling's desktop Rust core: the resident dictation
daemon (`starlingd`), the native floating pill (`starling-pill`), platform and
text-insertion crates, and the existing GPUI desktop app (`starling-gpui`).

The on-demand Electron + Effect UI lives in [`apps/desktop/`](../desktop/README.md)
and talks to `starlingd` over Resident IPC v1. `starling-gpui` remains the
currently packaged desktop app in experimental releases while the Electron +
`starlingd` transition completes.

## Workspace layout

| Crate | Binaries | Role |
| --- | --- | --- |
| `crates/resident` (`starling-resident`) | `starlingd`, `starling` | Always-on resident daemon and CLI for `apps/desktop`. Directly links pure-Rust `starling-engine` (Cohere 2.0-nano, Cohere 2.0 2B, Silero VAD) with 5-minute idle eviction, `store_v2` SQLite + FLAC history, 3-tier cleanup, and Resident IPC v1. |
| `crates/pill` (`starling-pill`) | `pill-snapshot` | Cross-platform floating recording pill rendered with `tiny-skia` and `cosmic-text` (Wayland, X11, Windows, macOS). Driven by `starlingd`. |
| `crates/platform` (`starling-platform`) | — | OS orchestration without UI dependencies: global shortcuts (`global-hotkey` and Wayland GlobalShortcuts portal), active-app metadata, system checks, screen-reader announcements, clipboard, and focus-safe delivery. |
| `crates/insertion` (`starling-insertion`) | — | Focus-safe cross-app text insertion and AT-SPI cursor-boundary reads (X11, Wayland, Windows, macOS). |
| `crates/processing` (`starling-processing`) | — | Staged draft editor, mode routing, spoken commands/instructions, and transcript cleanup providers. |
| `crates/dictation` (`starling-dictation`) | — | Audio prep, `cpal` capture, `rodio` playback, `store_v2` (SQLite + fsynced audio journals + FLAC), `starling-serve` HTTP/WS client, sidecar supervisor, fidelity checks, and speedcheck. |
| `crates/runtime` (`starling-runtime`) | — | Versioned capture, jobs, context/mode, documents/revisions, and delivery state machines. |
| `crates/host` (`starling-runtime-host`) | `starling-runtime-host`, `mcp-dictation`, `renderer-double` | Per-user recording host used by `starling-gpui`, plus the stdio MCP dictation bridge ([`docs/mcp-dictation.md`](../../docs/mcp-dictation.md)). |
| `crates/app` (`starling-gpui`) | `starling-gpui` | Native GPUI (`gpui 0.3.0`) desktop UI with embedded Literata and Atkinson Hyperlegible fonts (`crates/app/assets/fonts`). |

## Build and run

`rust-toolchain.toml` pins the workspace to Rust `1.100.1`; `rustup` installs
it automatically when you invoke Cargo in this directory.

```bash
cd apps/desktop-gpui

# Resident daemon and CLI (used by apps/desktop)
cargo build --locked -p starling-resident --bins

# GPUI desktop app
cargo run -p starling-gpui --release

# Workspace tests
cargo test --workspace
```

Linux needs a Wayland or X11 session, Vulkan loader, fontconfig, and a
PipeWire/PulseAudio microphone source. If your shell has `rustup` shim path
issues, add `~/.rustup/toolchains/1.100.1-x86_64-unknown-linux-gnu/bin` to
`PATH` first.

## Packaging (`starling-gpui`)

[Experimental releases](https://github.com/sims1253/starling/releases?q=experimental&expanded=true)
publish unsigned Linux and Windows `starling-gpui` archives from
`.github/workflows/package-desktop.yml`. Those archives bundle CPU and Vulkan
`starling-serve` binaries in `engines/`.

`scripts/package-macos.sh` builds a universal (`aarch64` + `x86_64`)
`Starling.app` bundle and `target/package/Starling-macOS-universal.dmg` on
macOS pushes (`desktop-gpui-rust.yml`).

### Built-in engine for `starling-gpui`

`starling-gpui` supervises bundled `starling-serve` binaries from `engines/`
next to the executable, picking Vulkan when available and falling back to CPU.
Development builds do not bundle `engines/`; stage built server binaries and
point the app at them:

```bash
scripts/stage-engines.sh --cpu build-cpu/starling-serve \
  [--vulkan build-vulkan/starling-serve] --out /tmp/engines
STARLING_ENGINE_DIR=/tmp/engines cargo run -p starling-gpui --release
```

To use an external server instead, select **My own server** under Settings →
Transcription engine and point it at a running `starling-serve` instance (for
example `http://127.0.0.1:8181`).

Data locations for `starling-gpui` on Linux (created on demand):

- SQLite store, audio journals, quarantine: `~/.local/share/starling-gpui/`
- Recording host log: `~/.local/share/starling-gpui/runtime-host.log`
- Settings: `~/.config/starling-gpui/settings.json`
- Models and sidecar engine logs: `~/.local/share/starling-gpui/models/` and `engine/logs/engine.log`

## Durability, staging, and hotkeys (`starling-gpui`)

- **Recordings survive failures:** every take writes 16 kHz audio to an
  append-only journal (confirmed every 250 ms or 64 KiB) before transcription.
  Engine crashes, timeouts, or network errors keep the audio in history for
  playback, WAV/FLAC export, or retry. Closing the window does not stop an
  active take; `starling-gpui --runtime-host` finishes and stores it after a
  20-second orphan grace period.
- **Staging panel:** live words appear in italic until marked stable. Your
  manual edits are never overwritten by incoming live text, and the raw
  transcript stays available via **Back to raw**.
- **Global shortcuts:** default `Cmd/Ctrl+Shift+Space`, configurable in
  Settings → Dictation (Hold or tap, Hold to talk, or Toggle). Pressing Escape
  cancels the active take and keeps recorded audio as an interrupted take.
