"""Publish a complete nightly before removing any older nightly downloads."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ASSETS = {
    "starling-desktop-linux-x64.tar.gz",
    "starling-desktop-windows-x64.zip",
    "starling-desktop-macos-arm64.zip",
    "starling-mobile-arm64.apk",
    "starling-ios-simulator.zip",
}
TAG = re.compile(r"nightly-\d{4}-\d{2}-\d{2}-\d+-\d+")


def api(path, *options):
    return json.loads(subprocess.check_output(
        ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}", *options]))


def nightlies():
    # Ignore drafts left by failed uploads. A failed API request must fail the
    # run, never look like the first nightly.
    pages = api("releases?per_page=100", "--paginate", "--slurp")
    found = [r for page in pages for r in page if r["prerelease"] and not r["draft"]
             and TAG.fullmatch(r["tag_name"])]
    return sorted(found, key=lambda r: r["published_at"], reverse=True)


def checksums(directory):
    if {p.name for p in directory.iterdir()} != ASSETS:
        raise ValueError(f"Unexpected nightly assets in {directory}, expected {sorted(ASSETS)}")
    for name in sorted(ASSETS):
        path = directory / name
        if not path.is_file() or path.is_symlink() or not path.stat().st_size:
            raise ValueError(f"Invalid asset: {path}")
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        (directory / (name + ".sha256")).write_text(f"{digest}  {name}\n")


def notes(sha, previous):
    repo = os.environ["GITHUB_REPOSITORY"]
    changes = "First nightly."
    if previous == sha:
        changes = "Forced rebuild of the same commit."
    elif previous:
        span = f"{previous}...{sha}"
        comparison = api(f"compare/{span}?per_page=50")
        changes = f"[All changes since the previous nightly](https://github.com/{repo}/compare/{span})\n"
        for commit in comparison["commits"]:
            subject = commit["commit"]["message"].partition("\n")[0][:200]
            changes += f"\n- {commit['sha'][:10]} {subject}"
    return f"""Built from master at `{sha}`.

- **Desktop** — Extract and open Starling. The Electron UI starts the bundled Rust daemon with the recording pill. The `starling` CLI is next to `starlingd` under resources (Contents/Resources on macOS). These builds are not notarized.
- **Android** — Install the signed arm64 APK as Starling Experimental. It uses the on-device Rust engine.
- **iOS** — Unsigned Simulator app only. A device IPA requires Apple signing and provisioning.

## Changes

{changes}
"""


def main():
    releases = nightlies()
    # gh release create --target records the full SHA even after master moves.
    previous = releases[0]["target_commitish"] if releases else ""
    if releases and not re.fullmatch("[0-9a-f]{40}", previous):
        raise ValueError("Latest nightly did not record a commit SHA")
    if sys.argv[1] == "gate":
        current = api("git/ref/heads/master")["object"]["sha"]
        if not re.fullmatch("[0-9a-f]{40}", current):
            raise ValueError("Invalid master ref")
        build = current != previous or os.environ["FORCE"] == "true"
        print(f"master={current} previous={previous} build={build}")
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            if build:
                print(f"sha={current}\nprevious={previous}", file=out)
        return
    if sys.argv[1] != "publish" or previous != os.environ["PREVIOUS"]:
        raise ValueError("Nightly changed since the gate, refusing stale publication")
    sha = os.environ["SOURCE_SHA"]
    dist = Path("dist")
    checksums(dist)
    Path("notes.md").write_text(notes(sha, previous))
    date = datetime.now(timezone.utc).date()
    tag = f"nightly-{date}-{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    subprocess.run(["gh", "release", "create", tag, "--target", sha, "--prerelease", "--latest=false",
                    "--title", f"Starling Nightly {date}", "--notes-file", "notes.md", *sorted(dist.iterdir())],
                   check=True)
    for release in releases:
        subprocess.run(["gh", "release", "delete", release["tag_name"], "--cleanup-tag", "--yes"], check=True)


if __name__ == "__main__":
    main()
