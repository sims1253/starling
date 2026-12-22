# Starling Desktop (Electron + Effect UI)

This app is the on-demand desktop UI for `starlingd`. Closing the last window
exits Electron on every OS while dictation, global hotkeys, and the floating
pill stay alive in `starlingd`.

It replaces the earlier Electron app archived at commit `e4669e01`.

## Run

You need Node 24.12+ and npm in this directory. To build `starlingd` locally,
use the Rust toolchain pinned in `../desktop-gpui` and the system libraries
listed in [`.github/workflows/desktop-electron.yml`](../../.github/workflows/desktop-electron.yml).

```sh
npm ci --allow-remote=root
npm exec -- install-electron
(cd ../desktop-gpui && cargo build --locked -p starling-resident --bins)
STARLINGD_BIN="$PWD/../desktop-gpui/target/debug/starlingd" npm run dev
```

If Cargo uses a shared target directory, point `STARLINGD_BIN` at its debug
binary instead. Electron tries an existing daemon first. If the socket is
missing or refused, it starts `STARLINGD_BIN`, a bundled binary, or `starlingd`
from `PATH`. Set `STARLING_AUTOSTART=0` to connect without launching a daemon.
Set `STARLING_SOCKET` to match a custom daemon `--socket` path.

Run `npm run dev -- --mock` or set `STARLING_MOCK=1` for standalone UI work
without Rust. Mock state resets on exit. Pass `--slow-cleanup` with `--mock` to
exercise the Enhanced cleanup timeout. Mock history includes "Chapter four"
from [LibriSpeech 2086-149220-0033](https://www.openslr.org/12) (CC BY 4.0);
install optional `espeak` before building to synthesize the other six clips.

## How it connects to `starlingd`

- Electron main owns [Resident IPC v1](../../packages/contracts/resident-ipc/README.md).
  Unix uses a user-private runtime directory and socket with peer-credential
  checks. Windows uses a per-user named pipe with a restricted DACL. The
  sandboxed preload exposes only `snapshot`, `send`, and `subscribe`. Main
  validates the sender, main frame, URL, and Effect Schema intents, and opens
  native file dialogs so checkpoint paths stay out of renderer requests.
- Subscriptions receive an atomic status snapshot followed by pushed events.
  Commands open separate request sockets because `starlingd` switches
  subscribers to push-only mode. On disconnect, the Effect client drops pending
  reads, reconnects, and reloads projections without retrying mutations.
- Scratchpad and Quick setup use staged capture so test text is never pasted
  into another app. Final text stays separate from the live tail. Draft edits,
  undo, redo, and sandbox delivery stay local to the Electron session. Copy
  writes to the clipboard, and the six-second microphone meter discards its
  audio samples.
- Pill controls live under Diagnostics. History searches the current page; live
  audio playback is not yet part of Resident IPC v1.

## Test

Close any running Starling Desktop window, then run `npm test` (or
`xvfb-run -a npm test` on headless Linux with an isolated display for clipboard
tests). The suite type-checks, builds, runs mock and framed-transcript tests,
compiles `starlingd` and `starling`, and launches real Electron against a
temporary preview daemon to check events, commands, reconnection, clean exit,
and `axe-core` accessibility on all seven views.

Run `npm run test:desktop` for the standalone UI suite without Rust. Set
`STARLING_SHOTS=1` to write mock view screenshots into `/tmp`.

For manual accessibility verification, check keyboard navigation and screen
reader announcements with NVDA, JAWS, and Narrator on Windows, VoiceOver on
macOS, and Orca on Linux (focus after navigation, live-tail silence when
unfocused, edit and playback controls, permission denial, and insertion
evidence).
