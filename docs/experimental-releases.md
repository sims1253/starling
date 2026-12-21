# Try the current master build

Open [Experimental releases](https://github.com/sims1253/starling/releases?q=experimental&expanded=true)
and pick the highest build number marked **Pre-release**. Download the file for
your machine from **Assets**. No GitHub account or compiler is needed.

Every push to `master` starts a build. A passing build publishes all packages
together; a failing build leaves earlier downloads intact. Builds can finish
out of order, so check the build number for the newest one.

## Choose your download

| Machine | Download |
| --- | --- |
| Linux desktop (CPU or Vulkan GPU) | `starling-gpui-linux-x64.tar.gz` |
| Windows desktop (CPU or Vulkan GPU) | `starling-gpui-windows-x64.zip` |
| NVIDIA RTX 5090 (CUDA) | Desktop archive + `starling-serve-<platform>-cuda` archive |
| Headless or scripted server | `starling-serve-<platform>-<backend>` (CPU, Vulkan, CUDA) |
| Android (arm64) | `starling-mobile-*.apk` |

Desktop archives ship CPU and Vulkan `starling-serve` binaries in `engines/`
and launch one as a local sidecar (Vulkan first when a Vulkan driver is
present, otherwise CPU). Experimental CUDA binaries target SM 120 (RTX 5090)
and stay a separate download; connect to them using **Manual server mode**.
Tagged stable releases keep wider CUDA targets.

## Linux desktop

Built on Ubuntu 24.04 (requires Ubuntu 24.04 or newer with Wayland or X11 and
a working PipeWire/PulseAudio microphone). Install the runtime libraries:

```bash
sudo apt install libasound2t64 libxcb1 libxkbcommon0 libxkbcommon-x11-0 \
  libwayland-client0 libvulkan1 libfontconfig1
```

1. Extract the archive and run `./starling-gpui`.
2. Pick a model in Settings. Downloads are verified and stored in
   `~/.local/share/starling-gpui/models/`.
3. Record a short take and use **Copy** to paste the transcript.

The bundled engines' prerequisites are listed in `engines/RUNTIME.md`.

## Windows desktop

1. Install the [Microsoft Visual C++ x64 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).
2. Extract the zip and run `starling-gpui.exe` (unsigned, so Windows may show a
   SmartScreen warning).
3. Pick a model in Settings (stored in `%APPDATA%\starling-gpui\models\`).

## Advanced: run your own server

To compare backends, run headless, or use CUDA, download a
`starling-serve-<platform>-<backend>` archive, install the prerequisites in its
`RUNTIME.md`, fetch a GGUF model from [`docs/models.md`](https://github.com/sims1253/starling/blob/master/docs/models.md),
and start the server:

```bash
./starling-serve-linux-vulkan --model cohere2 --gguf /path/to/model.gguf --port 8181
```

In the desktop app, open Settings → **Manual server mode** and point it at
`http://127.0.0.1:8181`. GPU drivers and CUDA runtime libraries are never
bundled.

## Android

Download and open the experimental APK on an arm64 Android phone (Android 8.0+
with ARMv8.2 dotprod/FP16). Allow installs from your browser or file manager
when prompted.

It installs as **Starling Experimental** (`dev.starling.mobile.experimental`)
beside the regular app, with its own settings and history. Future experimental
APKs update in place using the repository's persistent signing key.

Open the app and tap **Download recommended model** to fetch **Cohere
Transcribe 2.0 Nano** (371 MB). Transcription runs offline on the pure-Rust
engine (Vulkan/WGPU GPU with automatic NEON CPU fallback). Tap **Keep models
across reinstalls** to store models in `Starling/models` on shared storage.
To dictate into other apps, enable **Starling Experimental Voice Input** in
Android keyboard settings. See [`apps/mobile/README.md`](https://github.com/sims1253/starling/blob/master/apps/mobile/README.md)
for voice-keyboard and system-recognizer details.

## Updates and bug reports

Updates are manual: close the old desktop binary and extract the new archive
(data locations stay the same, so back up recordings before testing changes
you may roll back). On Android, installing an older version code requires
uninstalling first.

Every release carries `SHA256SUMS.txt` and `build-info.json` (commit, version,
build URL). Include the commit, OS, backend, model, and reproduction steps in
bug reports. CI verifies builds, unit tests, checksums, and server startup, not
GPU inference or microphone capture on your hardware.

## How publication works

`.github/workflows/release-experimental.yml` invokes the server, desktop
packaging, and Android workflows on the triggering commit and tags each run
`experimental-<run-number>-<commit>` (`--latest=false`). Desktop jobs bundle
the CPU and Vulkan server binaries from the same run. Android version codes use
seconds since 2020 UTC and require the four `STARLING_ANDROID_*` signing
secrets. To keep CI costs down, experimental releases skip macOS and ROCm,
build CUDA for SM 120 only, and publish one arm64 Android APK.
