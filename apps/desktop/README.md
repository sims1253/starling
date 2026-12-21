# Starling Desktop

This on-demand Electron app runs independently of the resident Rust pill, `starlingd` and the GPUI app. The last window closes the entire Electron process on every OS.

The GPUI port's reference to `apps/desktop/src/App.tsx` describes the [previous Electron app](https://github.com/sims1253/starling/blob/e4669e012c6304c6afa3614216d530c96388902a/apps/desktop/src/App.tsx). This workspace reuses its directory.

## Run

Use Node 24.12+ and npm in this directory. Install the pinned Electron binary up front, as CI does, so the first launch can run offline.

```sh
npm ci --allow-remote=root
npm exec -- install-electron
npm run dev
```

Run the checks separately after closing the app. `npm test` includes the type check and build.

```sh
npm run check
npm run build
npm test
```

On headless Linux use `xvfb-run -a npm test`. Tests launch Electron, exercise the clipboard and use a fake microphone. Use an isolated display for clipboard tests. Set `STARLING_SHOTS=1` to capture views in `/tmp`. The two experimental Effect UI dependencies use the same [upstream snapshot](https://github.com/Effect-TS/ui/tree/9a74c82) with lockfile integrity hashes. Older npm versions that don't recognize the remote flag can use `npm ci`.

The [Desktop Electron workflow](../../.github/workflows/desktop-electron.yml) runs the type check, build and Electron suite on Ubuntu with Node 24 and Xvfb when the app, its shared inputs or the runtime contract change.

The in-memory mock is the only adapter in this build. Closing Electron resets it. History plays local sample audio. The build always includes “Chapter four” from [LibriSpeech 2086-149220-0033](https://www.openslr.org/12) (CC BY 4.0, unchanged). Install optional `espeak` before building to synthesize the other six clips. Missing clips have playback and reprocessing disabled.

Quick setup checks microphone permission and level for six seconds on request. The meter discards the samples. Streaming uses a scripted phrase. Copy writes to the real clipboard and a manual paste verifies in-app insertion. Deliver only writes to a sandbox text box. Model installs, recognition, hotkeys, app rules and cleanup are simulated. Run `npm run dev -- --slow-cleanup` to exercise the 1.2 second Enhanced timeout and Polish fallback.

## Boundaries

- The Electron main process owns the adapter. It validates the sender, main frame and exact Effect Schema intent shape. The sandboxed preload exposes only snapshot, send and subscribe. The renderer has no Node, store, inference or arbitrary IPC API.
- Effect UI renders native DOM controls with UI Kit buttons. Editor input stays responsive while ordered commands settle. The renderer keeps temporary input and selection state. Each reply includes the authoritative projection and its revision. An Effect subscription receives commits independently of replies and refreshes the snapshot after a disconnect or missing receipt. Mutations never retry automatically. Scoped fibers cancel sample streaming and release microphone resources on teardown.
- Replace the mock at the main-process boundary. Desktop intents are private. The [v1 protocol](../../packages/contracts/runtime-protocol/README.md) and [host framing](../desktop-gpui/crates/host/src/frame.rs) use authenticated local IPC, bounded big-endian length-prefixed JSON, and host-assigned sequence numbers. Correlate receipts separately from completion events. Wait for a frozen route before submitting a recognition job. Preserve the original and append each attempt. Prepare a delivery against a specific revision and target, apply the returned delivery ID only on explicit request, and report the evidence or conflict. Never send Enter.
- The mock synthesizes the mode decision and frozen route locally. Store, model and diagnostic projections still need the resident host adapter. It must supply bounded audio handles, resynchronize on owner changes and reject stale edits. Context rules accept only app ID and window title.

## Accessibility gate

Tests run axe on all seven views and use only the keyboard for the history-to-editor path. They also check focused live-tail announcements, forced colors, reduced motion, cancellation, stale delivery, reconnection and process exit. Before replacing GPUI, repeat the workflows with NVDA, JAWS and Narrator on Windows, VoiceOver on macOS, and Orca on Linux. Check focus after navigation, live-tail silence when unfocused, edit and playback controls, permission denial, and real insertion evidence with the resident host.
