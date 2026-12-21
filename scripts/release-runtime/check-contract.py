#!/usr/bin/env python3
"""Check CUDA and ROCm install pins and concrete runtime guidance against the release version."""
import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ".github/workflows/release-starling-serve.yml"
DOCS = ("docs/release-runtime.md", "docs/native-serving.md")
DOCKERFILE = "scripts/release-runtime/Dockerfile.cuda"
VULKAN_SDK_PINS = {
    "VULKAN_SDK_VERSION": re.compile(
        r"^\s+VULKAN_SDK_VERSION:\s*['\"]?(\d+(?:\.\d+)+)['\"]?\s*$", re.M),
    "VULKAN_SDK_SHA256": re.compile(
        r"^\s+VULKAN_SDK_SHA256:\s*['\"]?([0-9A-Fa-f]{64})['\"]?\s*$", re.M),
}


def vulkan_sdk_errors(workflow: str) -> list[str]:
    errors = []
    if "humbletim/install-vulkan-sdk" in re.sub(r"#[^\n]*", "", workflow):
        errors.append(f"{WORKFLOW}: use the pinned official Windows Vulkan SDK installer")
    for var, pattern in VULKAN_SDK_PINS.items():
        if len(pattern.findall(workflow)) != 1:
            errors.append(f"{WORKFLOW}: expected exactly one {var} env pin")
    return errors


HARDWARE_SECTION = "## Hardware verification"


def hardware_coverage_errors(release_runtime: str, release_workflow: str) -> list[str]:
    """Hardware coverage must stay explicit (#57).

    The runtime guide's Hardware verification ledger needs one row per
    artifact in its Prerequisites table, each starting "Verified" or
    "Not verified", every archive the release workflow uploads must appear
    in both tables, and the release body must name exactly the
    "Not verified" artifacts in its "Not verified on hardware:" line (the
    literal word "none" once everything is verified), so a new artifact
    cannot ship without a coverage statement and the release notes cannot
    drop an unverified one.
    """
    errors = []
    table = re.search(r"^## Prerequisites\n(.*?)(?=\n## |\Z)", release_runtime, re.S | re.M)
    prerequisites = re.findall(r"^\| `([a-z0-9-]+)` \|", table.group(1) if table else "", re.M)
    if not prerequisites:
        errors.append(f"{DOCS[0]}: expected artifact rows in the Prerequisites table")
    # The release job's upload list is what users can actually download, so
    # an archive added there without Prerequisites/ledger rows would slip
    # through the table-to-table comparison above (Greptile, PR #396).
    uploaded = sorted(set(re.findall(
        r"^\s*(?:artifacts/\S+/)?starling-serve-([a-z0-9-]+)\.(?:tar\.gz|zip)\s*$",
        release_workflow, re.M)))
    if uploaded != sorted(set(prerequisites)):
        errors.append(
            f"{WORKFLOW}: every uploaded starling-serve archive needs a Prerequisites "
            f"row and a {HARDWARE_SECTION} row; uploaded={uploaded} "
            f"documented={sorted(set(prerequisites))}")
    section = re.search(re.escape(HARDWARE_SECTION) + r"\n(.*?)(?=\n## |\Z)", release_runtime, re.S)
    if not section:
        errors.append(f"{DOCS[0]}: expected a {HARDWARE_SECTION!r} section")
        return errors
    rows = re.findall(r"^\| `([a-z0-9-]+)` \| ([^|]*) \|", section.group(1), re.M)
    ledger = [name for name, _ in rows]
    if sorted(ledger) != sorted(prerequisites) or len(set(ledger)) != len(ledger):
        errors.append(
            f"{DOCS[0]}: the Hardware verification ledger must have exactly one row per "
            f"artifact in the Prerequisites table; prerequisites={prerequisites} ledger={ledger}")
    unverified = []
    for name, status in rows:
        if status.startswith("Not verified"):
            unverified.append(name)
        elif not status.startswith("Verified"):
            errors.append(
                f"{DOCS[0]}: Hardware verification status for `{name}` must start with "
                f"\"Verified\" or \"Not verified\"; found {status!r}")
    # One backtick name, then ", `name`" repetitions: separators sit between
    # items, so a dangling ", ." cannot parse as a list. "none" is the
    # legitimate fully-verified form of the line.
    found = re.findall(
        r"Not verified on hardware: (`[a-z0-9-]+`(?:, `[a-z0-9-]+`)*|none)\.",
        release_workflow)
    if len(found) != 1:
        errors.append(f"{WORKFLOW}: the release body must state \"Not verified on hardware: "
                      "`artifact`, ...\" (or \"none\") exactly once")
    elif sorted(re.findall(r"`([a-z0-9-]+)`", found[0])) != sorted(unverified):
        errors.append(
            f"{WORKFLOW}: the release body's \"Not verified on hardware\" list must match the "
            f"ledger's Not verified rows; release body={re.findall(r'`([a-z0-9-]+)`', found[0])} "
            f"ledger={unverified}")
    return errors


def check(workflow: str, docs: dict[str, str], executing_cuda_version: str | None = None,
          dockerfile: str = "") -> list[str]:
    errors = []
    versions = re.findall(r"^  CUDA_VERSION: ['\"]?(\d+\.\d+\.\d+)['\"]?\s*$", workflow, re.M)
    if len(versions) != 1:
        return [f"{WORKFLOW}: expected one CUDA_VERSION major.minor.patch in workflow env"]
    if executing_cuda_version is not None and executing_cuda_version != versions[0]:
        errors.append(
            f"Executing workflow CUDA_VERSION={executing_cuda_version!r} differs from "
            f"the checked-out release CUDA_VERSION={versions[0]!r}. "
            "Dispatch from a workflow ref with the same CUDA_VERSION as the release tag."
        )
    series = versions[0].rsplit(".", 1)[0]

    # Linux installs a series metapackage; Windows pins the toolkit patch.
    # Require both install sites to use the shared version, not a second pin.
    for required in (
        'cuda_series="${CUDA_VERSION%.*}"',
        'sudo apt-get install -y "cuda-toolkit-${cuda_series//./-}"',
        'cuda: ${{ env.CUDA_VERSION }}',
    ):
        if workflow.count(required) != 1:
            errors.append(f"{WORKFLOW}: expected one shared-version install expression: {required}")

    references = [
        (WORKFLOW, workflow, r"CUDA requires the (\d+\.\d+)(?:\s|$)", "release body"),
        (DOCS[0], docs[DOCS[0]], r"^\| `linux-cuda` \|.*?CUDA (\d+\.\d+) runtime", "Linux prerequisites"),
        (DOCS[0], docs[DOCS[0]], r"^\| `windows-cuda` \|.*?CUDA (\d+\.\d+) runtime", "Windows prerequisites"),
        (DOCS[1], docs[DOCS[1]], r"The workflow builds with CUDA (\d+\.\d+)\.", "serving guide"),
    ]
    for path, text, pattern, label in references:
        found = re.findall(pattern, text, re.M)
        if found != [series]:
            errors.append(f"{path}: {label} must state CUDA {series} once; found {found}")

    # The runtime-check image installs the CUDA series' runtime packages by
    # name; a series bump that skips it would keep validating the old
    # runtime (within a major the sonames still resolve), so the pin is
    # gated here like the ROCm repository (pullfrog review of #185).
    if dockerfile != "":
        series_dashed = series.replace(".", "-")
        for package in (f"cuda-cudart-{series_dashed}", f"libcublas-{series_dashed}"):
            if dockerfile.count(package) != 1:
                errors.append(
                    f"{DOCKERFILE}: expected exactly one {package} install "
                    f"matching CUDA {series}"
                )

        # The linux-cuda runner (workflow env) and this image both install the
        # userspace driver library by name so the binary's libcuda.so.1
        # resolves on GPU-less machines. Driver branches do not follow CUDA
        # versions, so the two pins cannot be derived — they must simply agree.
        workflow_driver = re.findall(r"^  CUDA_DRIVER_PACKAGE: (libnvidia-compute-\d+)", workflow, re.M)
        dockerfile_driver = re.findall(r"(libnvidia-compute-\d+)", dockerfile)
        if len(workflow_driver) != 1 or dockerfile_driver != workflow_driver:
            errors.append(
                f"{WORKFLOW}: CUDA_DRIVER_PACKAGE must be pinned exactly once and "
                f"match {DOCKERFILE}'s libnvidia-compute install; "
                f"workflow={workflow_driver} dockerfile={dockerfile_driver}"
            )

    # The ROCm release is an exact versioned apt repository, not a series:
    # the install URL is the single source of truth and the docs restate it.
    rocm_pins = re.findall(r"rocm/apt/(\d+\.\d+(?:\.\d+)?)", workflow)
    if len(rocm_pins) != 1:
        errors.append(f"{WORKFLOW}: expected one pinned rocm/apt/<version> repository URL")
        return errors
    rocm = rocm_pins[0]

    rocm_references = [
        (WORKFLOW, workflow, r"ROCm requires the (\d+\.\d+(?:\.\d+)?) HIP/BLAS runtime", "release body"),
        (DOCS[0], docs[DOCS[0]], r"^\| `linux-rocm` \|.*?ROCm (\d+\.\d+(?:\.\d+)?)", "Linux prerequisites"),
        (DOCS[0], docs[DOCS[0]], r"rocm/apt/(\d+\.\d+(?:\.\d+)?)", "pinned repository"),
        (DOCS[1], docs[DOCS[1]], r"The workflow builds with ROCm (\d+\.\d+(?:\.\d+)?)\.", "serving guide"),
    ]
    for path, text, pattern, label in rocm_references:
        found = re.findall(pattern, text, re.M)
        if found != [rocm]:
            errors.append(f"{path}: {label} must state ROCm {rocm} once; found {found}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executing-cuda-version",
                        help="CUDA_VERSION from the executing release workflow; "
                             "must match the checked-out release tag")
    args = parser.parse_args()
    workflow_text = (ROOT / WORKFLOW).read_text(encoding="utf-8")
    errors = check(workflow_text,
                   {name: (ROOT / name).read_text(encoding="utf-8") for name in DOCS},
                   args.executing_cuda_version,
                   (ROOT / DOCKERFILE).read_text(encoding="utf-8"))
    errors += vulkan_sdk_errors(workflow_text)
    errors += hardware_coverage_errors(
        (ROOT / DOCS[0]).read_text(encoding="utf-8"), workflow_text)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("CUDA and ROCm installers and runtime guidance agree; "
          "Windows Vulkan SDK installer pinned; "
          "hardware coverage is explicit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
