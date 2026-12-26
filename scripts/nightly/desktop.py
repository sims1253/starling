"""Pack the installed Electron runtime, bundled UI and resident release binaries."""
import json
import os
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "apps/desktop"
MODULES = UI / "node_modules"
ELECTRON = MODULES / "electron/dist"
WORKSPACE = ROOT / "apps/desktop-gpui"


MACHO_MAGICS = {
    b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",
    b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca",
}


def is_macho(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(4) in MACHO_MAGICS
    except OSError:
        return False


def adhoc_sign_macos(bundle: Path) -> None:
    """Ad-hoc sign nested Mach-O binaries, frameworks, helper apps, and the outer bundle inside-out."""
    def sign(target: Path) -> None:
        subprocess.run(["codesign", "--force", "--sign", "-", str(target)], check=True)

    for name in ("starlingd", "starling"):
        sign(bundle / "Contents/Resources" / name)

    frameworks = bundle / "Contents/Frameworks"
    if frameworks.is_dir():
        nested_files: list[Path] = []
        nested_bundles: list[Path] = []
        for path in frameworks.rglob("*"):
            if path.is_symlink():
                continue
            if path.is_dir() and path.suffix in (".framework", ".app"):
                nested_bundles.append(path)
            elif path.is_file() and (
                path.suffix in (".dylib", ".so")
                or (path.parent.name in ("Helpers", "Resources") and is_macho(path))
            ):
                nested_files.append(path)

        for target in sorted(nested_files, key=lambda p: (-len(p.parts), str(p))):
            sign(target)
        for target in sorted(
            nested_bundles,
            key=lambda p: (-len(p.parts), p.suffix != ".framework", str(p)),
        ):
            sign(target)

    sign(bundle)
    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(bundle)], check=True)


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
    manifest = {"name": "starling", "productName": "Starling", "version": package["version"], "main": package["main"]}
    # Lets a published nightly find newer ones: release.py puts this in their tags.
    if os.environ.get("GITHUB_WORKFLOW") == "Nightly apps":
        manifest["nightly"] = int(os.environ["GITHUB_RUN_ID"])
    (app / "package.json").write_text(json.dumps(manifest))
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
        adhoc_sign_macos(bundle)
    return bundle


def archive_bundle(bundle: Path, out: Path) -> None:
    """Package `bundle` into a platform archive using native/parallel tools when available."""
    if sys.platform == "darwin":
        subprocess.run(["ditto", "-c", "-k", "--keepParent", bundle, out.with_suffix(".zip")], check=True)
        return
    if sys.platform == "win32":
        archive_path = out.with_suffix(".zip")
        base_parent = bundle.parent
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
            for item in sorted(bundle.rglob("*")):
                arcname = item.relative_to(base_parent).as_posix()
                if item.is_dir():
                    zf.mkdir(arcname)
                else:
                    zf.write(item, arcname)
        return
    archive_path = out.with_suffix(".tar.gz")
    if shutil.which("pigz"):
        subprocess.run(["tar", "-I", "pigz", "-cf", str(archive_path), "-C", str(bundle.parent), bundle.name], check=True)
    elif shutil.which("tar"):
        subprocess.run(["tar", "-czf", str(archive_path), "-C", str(bundle.parent), bundle.name], check=True)
    else:
        shutil.make_archive(str(out), "gztar", bundle.parent, bundle.name)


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
        archive_bundle(bundle, out)


if __name__ == "__main__":
    main()
