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
  writes to the clipboard, and a microphone test is never stored.
- History searches the current page. To play a recording, `starlingd` writes a
  temporary WAV, which Electron main reads, deletes, and serves to the page from
  memory as `starling-take://history/<id>`.
- `starlingd` owns the tray icon, because Electron exits with its window. A
  second launch focuses the open window.

## Models and settings

- **Download** on the Models page, or on the card shown while no speech model is
  installed, fetches the pinned files from Hugging Face into the managed models
  directory. `starlingd` checks size and SHA-256, resumes after a pause or
  restart, and selects the model if none is usable yet. Silero VAD has no
  published checkpoint, so it can only be added from a file. **Remove** also
  deletes the GPU weight cache, which can be several times the model's size.
- **Dictation shortcut** depends on who owns the keys:

  | Session | Mechanism | Changed in |
  |---|---|---|
  | X11, Windows, macOS | Key grab | Starling |
  | Wayland with a GlobalShortcuts portal (KDE, GNOME 48+, Hyprland) | Portal | The desktop's dialog |
  | Other Wayland desktops (COSMIC) | X11 grab through XWayland, only while an X11 app is focused | Starling; or bind the command shown in Settings in the desktop's own shortcut settings |

  The portal needs a desktop entry, so `starlingd` writes a hidden
  `dev.starling.Starling.desktop` to the user's applications directory if none
  is installed. It does this only when the portal exists.
- **Microphone** lists PulseAudio and PipeWire sources, or ALSA devices without
  a sound server. Starling uses the system default while a chosen microphone is
  unplugged. If the first two seconds are completely silent, it warns that the
  microphone may be muted.
- **Language** is the language you speak, from those the selected model supports.
- **Recordings** can delete audio from History after a set time; the text stays.
  It can also save each finished recording as a 16 kHz WAV in a folder you
  choose. The cleanup never touches those copies.
- **Start Starling when I log in** starts `starlingd` without a window. It uses
  an XDG autostart entry on Linux, a LaunchAgent on macOS, and the user's `Run`
  registry key on Windows.
- **Tray icon** opens Starling, starts or stops dictation, and quits both
  processes. It works on Windows and on Linux desktops that show
  StatusNotifierItem icons (KDE and COSMIC do; GNOME needs an extension). macOS
  has no tray icon yet. Pass `--no-tray` to `starlingd` to turn it off.
- **Update notice**: packaged nightly builds ask GitHub whether a newer nightly
  exists and link to it. They never install it. Set `STARLING_UPDATE_CHECK=0` to
  turn the check off; other builds never check.

## Test

Close any running Starling Desktop window, then run `npm test` (or
`xvfb-run -a npm test` on headless Linux with an isolated display for clipboard
tests). The suite type-checks, builds, runs mock and framed-transcript tests,
compiles `starlingd` and `starling`, and launches real Electron against a
temporary preview daemon to check events, commands, reconnection, clean exit,
and `axe-core` accessibility on every view.

Run `npm run test:desktop` for the standalone UI suite without Rust. Set
`STARLING_SHOTS=1` to write mock view screenshots into `/tmp`.

For manual accessibility verification, check keyboard navigation and screen
reader announcements with NVDA, JAWS, and Narrator on Windows, VoiceOver on
macOS, and Orca on Linux (focus after navigation, live-tail silence when
unfocused, edit and playback controls, permission denial, and insertion
evidence).
