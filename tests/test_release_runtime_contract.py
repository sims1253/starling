"""Release documentation must agree with the CUDA and ROCm installer configurations."""
import importlib.util
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("release_contract", ROOT / "scripts/release-runtime/check-contract.py")
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)


def inputs():
    return ((ROOT / contract.WORKFLOW).read_text(encoding="utf-8"),
            {name: (ROOT / name).read_text(encoding="utf-8") for name in contract.DOCS},
            (ROOT / contract.DOCKERFILE).read_text(encoding="utf-8"))


@pytest.mark.parametrize("var", sorted(contract.VULKAN_SDK_PINS))
def test_requires_windows_vulkan_installer_pins(var):
    workflow, _, _ = inputs()
    assert not contract.vulkan_sdk_errors(workflow)
    changed = re.sub(rf"^\s+{var}:.*$", "", workflow, flags=re.M)
    assert any(var in error for error in contract.vulkan_sdk_errors(changed))


def test_rejects_humbletim_vulkan_action():
    workflow, _, _ = inputs()
    assert contract.vulkan_sdk_errors(workflow + "\n      - uses: humbletim/install-vulkan-sdk@v1.2\n")


def test_release_preflight(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["check-contract.py"])
    assert contract.main() == 0
    assert "hardware coverage is explicit" in capsys.readouterr().out


def coverage_inputs():
    workflow, docs, _ = inputs()
    return docs[contract.DOCS[0]], workflow


def test_current_hardware_coverage_contract():
    assert contract.hardware_coverage_errors(*coverage_inputs()) == []


def ledger_row(release_runtime, artifact):
    section = release_runtime.split(contract.HARDWARE_SECTION, 1)[1]
    return re.search(rf"^\| `{artifact}` \|.*$", section, re.M).group(0)


@pytest.mark.parametrize("mutate", [
    "drop-row", "duplicate-row", "vague-status", "unlisted-unverified",
    "listed-verified", "no-release-line", "no-section",
])
def test_rejects_implicit_hardware_coverage(mutate):
    release_runtime, workflow = coverage_inputs()
    unverified = re.search(r"Not verified on hardware: ([^\n]*)\.", workflow).group(1)
    first = re.findall(r"`([a-z0-9-]+)`", unverified)[0]
    rocm = ledger_row(release_runtime, first)
    cuda = ledger_row(release_runtime, "linux-cuda")
    if mutate == "drop-row":
        release_runtime = release_runtime.replace(rocm + "\n", "")
    elif mutate == "duplicate-row":
        release_runtime = release_runtime.replace(cuda, cuda + "\n" + cuda)
    elif mutate == "vague-status":
        release_runtime = release_runtime.replace(cuda, cuda.replace("| Verified", "| Probably works", 1))
    elif mutate == "unlisted-unverified":
        release_runtime = release_runtime.replace(cuda, cuda.replace("| Verified", "| Not verified", 1))
    elif mutate == "listed-verified":
        workflow = workflow.replace(unverified, unverified + ", `linux-cuda`")
    elif mutate == "no-release-line":
        workflow = workflow.replace("Not verified on hardware: ", "Untested: ")
    elif mutate == "no-section":
        release_runtime = release_runtime.replace(contract.HARDWARE_SECTION, "## Hardware notes")
    assert contract.hardware_coverage_errors(release_runtime, workflow)


def test_rejects_archive_added_to_upload_list_without_coverage():
    # Greptile, PR #396: an archive added to the release upload list but
    # missing from both tables used to slip through the ledger comparison.
    release_runtime, workflow = coverage_inputs()
    anchor = "artifacts/starling-serve-macos-cpu/starling-serve-macos-cpu.tar.gz\n"
    assert anchor in workflow
    workflow = workflow.replace(
        anchor,
        anchor + "            artifacts/starling-serve-linux-xpu/"
                 "starling-serve-linux-xpu.tar.gz\n")
    errors = contract.hardware_coverage_errors(release_runtime, workflow)
    assert any("linux-xpu" in error and "uploaded=" in error for error in errors)


def test_new_archive_with_full_coverage_passes():
    # The mirror of the Greptile case: adding the archive to the upload list
    # AND the prerequisites table, the ledger, and the release-body list must
    # satisfy the contract.
    release_runtime, workflow = coverage_inputs()
    upload_anchor = "artifacts/starling-serve-macos-cpu/starling-serve-macos-cpu.tar.gz\n"
    workflow = workflow.replace(
        upload_anchor,
        upload_anchor + "            artifacts/starling-serve-linux-xpu/"
                         "starling-serve-linux-xpu.tar.gz\n")
    workflow = workflow.replace(
        "Not verified on hardware: `linux-rocm`, `macos-metal`, `macos-cpu`.",
        "Not verified on hardware: `linux-rocm`, `macos-metal`, `macos-cpu`, `linux-xpu`.")
    prerequisites_anchor = "| `macos-cpu` |"
    row = next(line for line in release_runtime.splitlines() if line.startswith(prerequisites_anchor))
    release_runtime = release_runtime.replace(
        row, row + "\n| `linux-xpu` | placeholder prerequisites | placeholder coverage |")
    ledger_anchor = "| `macos-cpu` |"
    ledger_row = next(line for line in release_runtime.split(contract.HARDWARE_SECTION, 1)[1].splitlines()
                      if line.startswith(ledger_anchor))
    release_runtime = release_runtime.replace(
        ledger_row, ledger_row + "\n| `linux-xpu` | Not verified | none | everything |")
    assert contract.hardware_coverage_errors(release_runtime, workflow) == []


def test_rejects_dangling_separator_in_not_verified_list():
    # "... `macos-cpu`, ." must not parse as a list: the separator belongs
    # between two items (OpenCodeReview, PR #396).
    release_runtime, workflow = coverage_inputs()
    workflow = workflow.replace("`macos-cpu`.", "`macos-cpu`, .")
    errors = contract.hardware_coverage_errors(release_runtime, workflow)
    assert any("exactly once" in error for error in errors)


def test_all_verified_release_says_none_and_passes():
    # A fully verified ledger is a legitimate future state; the release body
    # then says "Not verified on hardware: none." (OpenCodeReview, PR #396).
    release_runtime, workflow = coverage_inputs()
    release_runtime = release_runtime.replace("| Not verified", "| Verified")
    workflow = workflow.replace(
        "Not verified on hardware: `linux-rocm`, `macos-metal`, `macos-cpu`.",
        "Not verified on hardware: none.")
    assert contract.hardware_coverage_errors(release_runtime, workflow) == []


def test_none_line_with_unverified_ledger_fails():
    # "none" is only valid once the ledger has no Not verified rows left.
    release_runtime, workflow = coverage_inputs()
    workflow = workflow.replace(
        "Not verified on hardware: `linux-rocm`, `macos-metal`, `macos-cpu`.",
        "Not verified on hardware: none.")
    assert any("must match" in error for error in
               contract.hardware_coverage_errors(release_runtime, workflow))


def test_current_release_contract():
    workflow, docs, dockerfile = inputs()
    assert contract.check(workflow, docs, dockerfile=dockerfile) == []


@pytest.mark.parametrize("path, old, new", [
    (contract.WORKFLOW, "CUDA_VERSION: '@VERSION@'", "CUDA_VERSION: '@BAD_VERSION@'"),
    (contract.WORKFLOW, 'cuda_series="${CUDA_VERSION%.*}"', 'cuda_series="@BAD_SERIES@"'),
    (contract.WORKFLOW, '"cuda-toolkit-${cuda_series//./-}"', 'cuda-toolkit-@BAD_PACKAGE@'),
    (contract.WORKFLOW, 'cuda: ${{ env.CUDA_VERSION }}', "cuda: '@BAD_VERSION@'"),
    (contract.WORKFLOW, 'CUDA requires the @SERIES@', 'CUDA requires the @BAD_SERIES@'),
    (contract.DOCS[0], 'CUDA @SERIES@ runtime and cuBLAS libraries', 'CUDA @BAD_SERIES@ runtime and cuBLAS libraries'),
    (contract.DOCS[0], "CUDA @SERIES@ runtime's cuBLAS DLLs", "CUDA @BAD_SERIES@ runtime's cuBLAS DLLs"),
    (contract.DOCS[1], 'The workflow builds with CUDA @SERIES@.', 'The workflow builds with CUDA @BAD_SERIES@.'),
    (contract.DOCKERFILE, 'cuda-cudart-@SERIES_DASHED@ libcublas-@SERIES_DASHED@', 'cuda-cudart-@BAD_DASHED@ libcublas-@BAD_DASHED@'),
])
def test_rejects_independent_version_drift(path, old, new):
    workflow, docs, dockerfile = inputs()
    version = re.search(r"CUDA_VERSION: '([^']+)'", workflow).group(1)
    old = old.replace("@VERSION@", version).replace("@SERIES@", version.rsplit(".", 1)[0])
    bad_series = f"{int(version.split('.')[0]) + 1}.0"
    dashed = version.rsplit(".", 1)[0].replace(".", "-")
    old = old.replace("@SERIES_DASHED@", dashed)
    new = (new.replace("@BAD_VERSION@", bad_series + ".0")
              .replace("@BAD_SERIES@", bad_series)
              .replace("@BAD_PACKAGE@", bad_series.replace(".", "-"))
              .replace("@BAD_DASHED@", bad_series.replace(".", "-")))
    text = {contract.WORKFLOW: workflow, **docs, contract.DOCKERFILE: dockerfile}[path]
    assert old in text
    changed = text.replace(old, new)
    if path == contract.WORKFLOW:
        workflow = changed
    elif path == contract.DOCKERFILE:
        dockerfile = changed
    else:
        docs[path] = changed
    assert contract.check(workflow, docs, dockerfile=dockerfile)


@pytest.mark.parametrize("path, old, new", [
    (contract.WORKFLOW, 'ROCm requires the @ROCM@ HIP/BLAS runtime', 'ROCm requires the @BAD_ROCM@ HIP/BLAS runtime'),
    (contract.WORKFLOW, 'rocm/apt/@ROCM@', 'rocm/apt/@BAD_ROCM@'),
    (contract.DOCS[0], 'ROCm @ROCM@ HIP runtime', 'ROCm @BAD_ROCM@ HIP runtime'),
    (contract.DOCS[0], 'rocm/apt/@ROCM@', 'rocm/apt/@BAD_ROCM@'),
    (contract.DOCS[1], 'The workflow builds with ROCm @ROCM@.', 'The workflow builds with ROCm @BAD_ROCM@.'),
])
def test_rejects_independent_rocm_version_drift(path, old, new):
    workflow, docs, dockerfile = inputs()
    rocm = re.search(r"rocm/apt/(\d+\.\d+(?:\.\d+)?)", workflow).group(1)
    old = old.replace("@ROCM@", rocm)
    parts = [int(p) + (i == 0) for i, p in enumerate(rocm.split("."))]
    bad_rocm = ".".join(str(p) for p in parts)
    new = new.replace("@BAD_ROCM@", bad_rocm)
    text = workflow if path == contract.WORKFLOW else docs[path]
    assert old in text
    changed = text.replace(old, new)
    if path == contract.WORKFLOW:
        workflow = changed
    else:
        docs[path] = changed
    assert contract.check(workflow, docs, dockerfile=dockerfile)


def test_coordinated_version_update_passes():
    workflow, docs, dockerfile = inputs()
    version = re.search(r"CUDA_VERSION: '([^']+)'", workflow).group(1)
    series = version.rsplit(".", 1)[0]
    bad_series = '99.1'
    workflow = workflow.replace(version, '99.1.2').replace(series, bad_series)
    docs = {name: text.replace(series, bad_series) for name, text in docs.items()}
    dockerfile = dockerfile.replace(series.replace(".", "-"),
                                    bad_series.replace(".", "-"))
    assert contract.check(workflow, docs, dockerfile=dockerfile) == []


@pytest.mark.parametrize("patch_offset", [0, 1])
def test_release_preflight_checks_executing_workflow_version(monkeypatch, capsys, patch_offset):
    workflow, _, _ = inputs()
    version = re.search(r"CUDA_VERSION: '([^']+)'", workflow).group(1)
    major, minor, patch = version.split(".")
    executing = f"{major}.{minor}.{int(patch) + patch_offset}"
    monkeypatch.setattr("sys.argv", ["check-contract.py", "--executing-cuda-version", executing])
    result = contract.main()
    captured = capsys.readouterr()
    if patch_offset:
        assert result == 1
        assert f"Executing workflow CUDA_VERSION={executing!r}" in captured.err
        assert f"checked-out release CUDA_VERSION={version!r}" in captured.err
        assert "Dispatch from a workflow ref" in captured.err
    else:
        assert result == 0
        assert captured.err == ""
