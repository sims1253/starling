"""Exercise the change gate and publication order without a write token."""
import hashlib
import importlib.util
from pathlib import Path
import subprocess
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("nightly", ROOT / "scripts/nightly/release.py")
nightly = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nightly)

OLD = "a" * 40
NEW = "b" * 40
RELEASE = dict(tag_name="nightly-2026-01-01-32-1", published_at="2026-01-01", prerelease=True,
               draft=False, target_commitish=OLD)


@pytest.mark.parametrize("first, current, force, build", [
    (True, OLD, False, True),
    (False, OLD, False, False),
    (False, OLD, True, True),
    (False, NEW, False, True),
])
def test_gate(monkeypatch, tmp_path, first, current, force, build):
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("FORCE", str(force).lower())
    monkeypatch.setattr("sys.argv", ["release.py", "gate"])
    pages = [[dict(RELEASE, draft=True), dict(RELEASE, tag_name="v1.0")], [] if first else [RELEASE]]
    monkeypatch.setattr(nightly, "api", Mock(side_effect=[pages, {"object": {"sha": current}}]))
    nightly.main()
    assert output.read_text() == (f"sha={current}\nprevious={'' if first else OLD}\n" if build else "")


@pytest.fixture
def publish(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name, value in dict(GITHUB_REPOSITORY="owner/repo", GITHUB_RUN_ID="42", GITHUB_RUN_ATTEMPT="1",
                            SOURCE_SHA=NEW, PREVIOUS=OLD).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("sys.argv", ["release.py", "publish"])
    pages = [[RELEASE, dict(RELEASE, tag_name="nightly-manual"), dict(RELEASE, prerelease=False)]]
    changes = {"commits": [{"sha": NEW, "commit": {"message": "A fix\n\nDetails"}}]}
    monkeypatch.setattr(nightly, "api", Mock(side_effect=[pages, changes]))
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    Path("dist").mkdir()
    for name in nightly.ASSETS:
        Path("dist", name).write_bytes(b"payload")
    return run


def test_publish_before_pruning(publish):
    nightly.main()
    create, delete = [c.args[0] for c in publish.call_args_list]
    assert create[:3] == ["gh", "release", "create"]
    assert create[create.index("--target") + 1] == NEW
    assert "--prerelease" in create and "--latest=false" in create
    assert delete == ["gh", "release", "delete", RELEASE["tag_name"], "--cleanup-tag", "--yes"]
    notes = Path("notes.md").read_text()
    assert NEW in notes and f"{OLD}...{NEW}" in notes and "A fix" in notes
    for name in nightly.ASSETS:
        digest = Path("dist", name + ".sha256")
        assert digest in create and Path("dist", name) in create
        assert digest.read_text() == f"{hashlib.sha256(b'payload').hexdigest()}  {name}\n"


def test_upload_failure_preserves_previous_release(publish):
    publish.side_effect = subprocess.CalledProcessError(1, "gh")
    with pytest.raises(subprocess.CalledProcessError):
        nightly.main()
    assert publish.call_count == 1
    assert publish.call_args.args[0][2] == "create"


@pytest.mark.parametrize("failure", ["missing", "empty", "unexpected", "stale"])
def test_fail_closed_before_publishing(publish, monkeypatch, failure):
    apk = Path("dist/starling-mobile-arm64.apk")
    if failure == "missing":
        apk.unlink()
    elif failure == "empty":
        apk.write_bytes(b"")
    elif failure == "unexpected":
        Path("dist/unexpected").touch()
    else:
        monkeypatch.setenv("PREVIOUS", NEW)
    with pytest.raises(ValueError):
        nightly.main()
    publish.assert_not_called()


def test_macos_adhoc_sign_inside_out_order(monkeypatch, tmp_path):
    desk_spec = importlib.util.spec_from_file_location("nightly_desktop", ROOT / "scripts/nightly/desktop.py")
    desktop = importlib.util.module_from_spec(desk_spec)
    desk_spec.loader.exec_module(desktop)

    app = tmp_path / "Starling.app"
    (app / "Contents/Resources").mkdir(parents=True)
    for name in ("starlingd", "starling"):
        (app / "Contents/Resources" / name).write_bytes(b"\xcf\xfa\xed\xfe" + b"\0" * 12)

    efw = app / "Contents/Frameworks/Electron Framework.framework"
    ver = efw / "Versions/A"
    (ver / "Libraries").mkdir(parents=True)
    (ver / "Helpers").mkdir(parents=True)
    (ver / "Resources").mkdir(parents=True)
    dylib = ver / "Libraries/libffmpeg.dylib"
    dylib.write_bytes(b"\xcf\xfa\xed\xfe" + b"\0" * 12)
    crashpad = ver / "Helpers/chrome_crashpad_handler"
    crashpad.write_bytes(b"\xca\xfe\xba\xbf" + b"\0" * 12)  # 64-bit FAT Mach-O
    txt = ver / "Resources/note.txt"
    txt.write_text("not a binary")
    (efw / "Versions/Current").symlink_to("A")

    helper = app / "Contents/Frameworks/Electron Helper (Renderer).app"
    (helper / "Contents/MacOS").mkdir(parents=True)

    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    desktop.adhoc_sign_macos(app)

    assert calls[-1] == ["codesign", "--verify", "--deep", "--strict", str(app)]
    signed = [cmd[-1] for cmd in calls[:-1]]
    assert all(cmd[:4] == ["codesign", "--force", "--sign", "-"] for cmd in calls[:-1])
    assert str(txt) not in signed
    assert str(efw / "Versions/Current") not in signed
    assert signed.index(str(dylib)) < signed.index(str(efw))
    assert signed.index(str(crashpad)) < signed.index(str(efw))
    assert signed.index(str(efw)) < signed.index(str(helper))
    assert signed.index(str(helper)) < signed.index(str(app))
    assert signed[-1] == str(app)


def test_archive_bundle_linux_prefers_pigz_and_falls_back(monkeypatch, tmp_path):
    import tarfile

    desk_spec = importlib.util.spec_from_file_location("nightly_desktop", ROOT / "scripts/nightly/desktop.py")
    desktop = importlib.util.module_from_spec(desk_spec)
    desk_spec.loader.exec_module(desktop)

    bundle = tmp_path / "staging" / "Starling"
    (bundle / "resources").mkdir(parents=True)
    (bundle / "resources" / "hello.txt").write_text("ok")
    out = tmp_path / "dist" / "starling-desktop-linux-x64"
    out.parent.mkdir()
    monkeypatch.setattr(desktop.sys, "platform", "linux")

    # End-to-end real archive check on the host toolchain.
    desktop.archive_bundle(bundle, out)
    archive = out.with_suffix(".tar.gz")
    assert archive.is_file()
    with tarfile.open(archive, "r:gz") as tf:
        assert "Starling/resources/hello.txt" in tf.getnames()

    # Explicitly verify compressor preference: pigz -> tar -> shutil.make_archive.
    calls = []
    monkeypatch.setattr(desktop.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(desktop.shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("pigz", "tar") else None)
    desktop.archive_bundle(bundle, out)
    assert calls[-1] == ["tar", "-I", "pigz", "-cf", str(archive), "-C", str(bundle.parent), "Starling"]

    monkeypatch.setattr(desktop.shutil, "which", lambda name: "/usr/bin/tar" if name == "tar" else None)
    desktop.archive_bundle(bundle, out)
    assert calls[-1] == ["tar", "-czf", str(archive), "-C", str(bundle.parent), "Starling"]

    fallback = Mock()
    monkeypatch.setattr(desktop.shutil, "which", lambda name: None)
    monkeypatch.setattr(desktop.shutil, "make_archive", fallback)
    desktop.archive_bundle(bundle, out)
    fallback.assert_called_once_with(str(out), "gztar", bundle.parent, "Starling")


def test_archive_bundle_windows_creates_valid_zip(monkeypatch, tmp_path):
    import zipfile

    desk_spec = importlib.util.spec_from_file_location("nightly_desktop", ROOT / "scripts/nightly/desktop.py")
    desktop = importlib.util.module_from_spec(desk_spec)
    desk_spec.loader.exec_module(desktop)

    bundle = tmp_path / "staging" / "Starling"
    (bundle / "resources").mkdir(parents=True)
    (bundle / "resources" / "hello.txt").write_text("ok")
    out = tmp_path / "dist" / "starling-desktop-windows-x64"
    out.parent.mkdir()

    monkeypatch.setattr(desktop.sys, "platform", "win32")
    desktop.archive_bundle(bundle, out)

    archive = out.with_suffix(".zip")
    assert archive.is_file()
    with zipfile.ZipFile(archive, "r") as zf:
        assert "Starling/resources/hello.txt" in zf.namelist()
