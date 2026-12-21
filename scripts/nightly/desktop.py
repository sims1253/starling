"""Pack the installed Electron runtime, bundled UI and resident release binaries."""
import json
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "apps/desktop"
MODULES = UI / "node_modules"
ELECTRON = MODULES / "electron/dist"
WORKSPACE = ROOT / "apps/desktop-gpui"


def assemble(staging: Path, binaries: Path) -> Path:
    mac = sys.platform == "darwin"
    ext = ".exe" if sys.platform == "win32" else ""
    if mac:
        bundle = staging / "Starling.app"
        shutil.copytree(ELECTRON / "Electron.app", bundle, symlinks=True)
        resources = bundle / "Contents/Resources"
        plist = bundle / "Contents/Info.plist"
        info = plistlib.loads(plist.read_bytes())
        info.update(CFBundleName="Starling", CFBundleDisplayName="Starling",
                    CFBundleIdentifier="dev.starling.desktop",
                    NSMicrophoneUsageDescription="Starling uses your microphone for dictation.")
        plist.write_bytes(plistlib.dumps(info))
        for name in ("LICENSE", "LICENSES.chromium.html"):
            shutil.copy2(ELECTRON / name, resources / name)
    else:
        bundle = staging / "Starling"
        shutil.copytree(ELECTRON, bundle)
        (bundle / ("electron" + ext)).rename(bundle / ("Starling" + ext))
        resources = bundle / "resources"

    (resources / "default_app.asar").unlink(missing_ok=True)
    app = resources / "app"
    package = json.loads((UI / "package.json").read_text())
    for name in ("main.cjs", "preload.cjs", "renderer.js", "index.html", "style.css", "bird.webp", "3.wav"):
        if not (UI / "dist" / name).is_file():
            raise FileNotFoundError(name)
    shutil.copytree(UI / "dist", app / "dist")
    (app / "package.json").write_text(json.dumps({
        "name": "starling", "productName": "Starling", "version": package["version"], "main": package["main"],
    }))
    # starling-pill and starling-engine are linked into starlingd. Electron
    # looks up the daemon immediately below process.resourcesPath.
    for name in ("starlingd", "starling"):
        binary = resources / (name + ext)
        shutil.copy2(binaries / binary.name, binary)
        subprocess.run([binary, "--version"], check=True)

    notices = resources / "licenses"
    notices.mkdir()
    shutil.copy2(ROOT / "LICENSE", notices)
    (notices / "audio.txt").write_text(
        "History sample 3.wav: LibriSpeech 2086-149220-0033, unchanged.\n"
        "https://www.openslr.org/12 - CC BY 4.0 https://creativecommons.org/licenses/by/4.0/\n"
    )
    for name in ("effect", "@effect/ui", "@effect/ui-kit"):
        shutil.copy2(MODULES / name / "LICENSE", notices / (name.split("/")[-1] + ".txt"))
    shutil.copy2(MODULES / "effect/THIRD_PARTY_NOTICES.md", notices)
    subprocess.run([sys.executable, ROOT / "scripts/licenses/notices.py", "--root-crate",
                    "starling-resident", "--crates-only", "--out", notices / "rust.json"], check=True)
    if mac:
        subprocess.run(["codesign", "--force", "--sign", "-", bundle], check=True)
        subprocess.run(["codesign", "--verify", "--deep", "--strict", bundle], check=True)
    return bundle


def main():
    name = {
        ("linux", "x86_64"): "linux-x64",
        ("win32", "amd64"): "windows-x64",
        ("darwin", "arm64"): "macos-arm64",
    }[sys.platform, platform.machine().lower()]
    meta = subprocess.check_output(["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
                                   cwd=WORKSPACE)
    binaries = Path(json.loads(meta)["target_directory"]) / "release"
    out = ROOT / "dist" / ("starling-desktop-" + name)
    out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        bundle = assemble(Path(tmp), binaries)
        if sys.platform == "darwin":
            subprocess.run(["ditto", "-c", "-k", "--keepParent", bundle, out.with_suffix(".zip")], check=True)
        else:
            shutil.make_archive(str(out), "zip" if sys.platform == "win32" else "gztar", tmp, bundle.name)


if __name__ == "__main__":
    main()
