# Starling Desktop

The on-demand Electron app connects to the resident Rust daemon. Closing the last window exits Electron on every OS. Dictation and the floating pill continue in `starlingd`.

This directory replaces the [previous Electron app](https://github.com/sims1253/starling/blob/e4669e012c6304c6afa3614216d530c96388902a/apps/desktop/src/App.tsx) referenced by the GPUI port.

## Run

Use Node 24.12+ and npm in this directory. To build a local daemon, use the Rust toolchain pinned in `../desktop-gpui` and the system libraries listed in the [Electron workflow](../../.github/workflows/desktop-electron.yml).

```sh
npm ci --allow-remote=root
npm exec -- install-electron
(cd ../desktop-gpui && cargo build --locked -p starling-resident --bins)
STARLINGD_BIN="$PWD/../desktop-gpui/target/debug/starlingd" npm run dev
```

If Cargo uses a shared target directory, point `STARLINGD_BIN` at its debug binary instead. Electron first tries the existing daemon. For a missing or refused endpoint it launches the configured binary, otherwise the bundled resource or `starlingd` on PATH. Set `STARLING_AUTOSTART=0` to connect only. Set `STARLING_SOCKET` to use a private socket or local pipe matching the daemon's `--socket` argument.

Run `npm run dev -- --mock` or set `STARLING_MOCK=1` for standalone UI development. Mock state resets on exit. Use `--slow-cleanup` with `--mock` to exercise the Enhanced timeout. Mock History always includes “Chapter four” from [LibriSpeech 2086-149220-0033](https://www.openslr.org/12) (CC BY 4.0, unchanged). Install optional `espeak` before building to synthesize the other six clips.

## Live behavior

- Electron main owns [Resident IPC v1](../../packages/contracts/resident-ipc/README.md). Unix uses a private, user-owned runtime directory and socket. The daemon checks peer credentials. Windows uses the daemon’s per-user pipe name and restricted DACL. The sandboxed preload exposes only snapshot, send and subscribe. Main checks the sender, main frame, URL and intent schema. Native dialogs keep checkpoint paths out of renderer requests.
- A subscription receives an atomic status snapshot followed by pushed events. Each command uses a separate socket because the daemon switches subscribers to push-only mode. On disconnect the scoped Effect client drops pending reads, reconnects and reloads the projections. It never retries mutations.
- The foundation daemon supports modes, status and system checks. The expanded v1 daemon advertises engine status and staged capture. It also supplies history, reprocessing, dictionary, model management and pill settings. Find the pill controls under Diagnostics. History searches the current page. Live playback requires an audio API beyond the metadata in v1.
- Scratchpad and Quick setup use staged capture to prevent system delivery. Final text stays separate from the live tail. Draft editing, undo, redo and sandbox delivery are local to the Electron session. Copy writes to the clipboard. The optional six-second microphone meter discards its samples.

## Verification

Run `npm test` after closing the app, or `xvfb-run -a npm test` on headless Linux. Use an isolated display for clipboard tests. The suite type-checks, builds, runs mock and framed transcript tests, builds the Rust binaries and launches real Electron against a temporary preview daemon. It checks events, commands, reconnection, process exit and axe on all seven views. Preview mode needs no speech weights. Use `npm run test:desktop` for the standalone suite without Rust. Set `STARLING_SHOTS=1` to capture mock views in `/tmp`.

Before replacing GPUI, repeat the keyboard and announcement workflows with NVDA, JAWS and Narrator on Windows, VoiceOver on macOS, and Orca on Linux. Check focus after navigation, live-tail silence when unfocused, edit and playback controls, permission denial and real insertion evidence.
