# Dependency policy

Starling builds across six ecosystems plus GitHub Actions. Any PR that edits a
manifest, lockfile, submodule pin, vendored header, or CI tool install must
note what changed and why in the PR description.

## Ecosystems and CI gates

| Surface | Manifest | Lockfile / pin | CI gate |
| --- | --- | --- | --- |
| Pure-Rust engine | `crates/engine/Cargo.toml`, `crates/engine-jni/Cargo.toml` | `Cargo.lock` (both crates) | `engine-rust.yml`, Android jobs |
| Desktop Rust workspace | `apps/desktop-gpui/Cargo.toml` | `apps/desktop-gpui/Cargo.lock` | `desktop-gpui-rust.yml` |
| Desktop Electron UI | `apps/desktop/package.json` | `apps/desktop/package-lock.json` | `desktop-electron.yml` |
| Android app | `apps/mobile/app/build.gradle.kts` | Direct versions + Gradle wrapper (`apps/mobile/gradle/wrapper/`) | `apps.yml`, `android-emulator.yml` |
| Native C++/GGML | `backends/native/CMakeLists.txt`, `third_party/` | `third_party/ggml` submodule + `ggml-patches/`, vendored `dr_wav.h` & `httplib.h` | `ci-starling-serve.yml`, `apps.yml` |
| iOS app | `apps/ios/Package.swift` | Zero external packages | `apps.yml` (`ios`) |
| Python tools & quants | `pyproject.toml`, `quants/pyproject.toml` | `uv.lock`, `quants/uv.lock` | `apps.yml` (`uv lock --check`), `test.yml` |
| GitHub Actions | `.github/workflows/*.yml` | 40-char commit SHA pins | Weekly Dependabot |

No Starling CMake file uses `FetchContent`, `ExternalProject`, or
`file(DOWNLOAD)`.

## Rules for dependency changes

1. **Regenerate lockfiles in the same PR.** Never hand-edit lockfiles:
   - Rust: `cargo update` / `cargo check --locked`
   - npm (`apps/desktop`): `npm install` (commit `package-lock.json`)
   - Python: `uv lock` and `uv lock --project quants`, then verify with `uv lock --check`
   - Vendored C++ headers: preserve version macros and re-apply `[starling]` hunks in `third_party/httplib.h`
   - `third_party/ggml`: update the submodule pointer and verify `scripts/apply_ggml_patches.sh`
2. **Keep third-party notices green.** Desktop (`scripts/licenses/notices.py`)
   and Android (`ThirdPartyNoticesTask` in `apps/mobile/app/build.gradle.kts`)
   generate shipped license notices from the dependency graph and
   `licenses/components.json`. Any new crate or Maven artifact whose license is
   missing from `licenses/spdx/` or `licenses/android-dependencies.json` fails
   CI until reviewed and added.
3. **State why.** Link release notes or security advisories (CVE/GHSA) for
   direct dependency bumps. Transitive churn from routine lockfile regeneration
   needs no per-package note.
4. **Triage Socket security reports.** Review added or changed direct
   dependencies flagged by Socket. Block on unexpected install scripts,
   incompatible licenses, or known vulnerabilities with an available fix. Trust
   the lockfile diff if the bot comment disagrees.

## Active exceptions

| Exception | Reason | Removal condition |
| --- | --- | --- |
| Vendored `xattr 0.2.3` patch (`apps/desktop-gpui/vendor/xattr/`) | `zed-async-tar` requires `xattr ^0.2`, whose `ENOATTR` alias broke on `libc >= 0.2.190` | Remove once the archive dependency accepts a maintained `xattr` release |
| Floating `>=` ranges in root `pyproject.toml` | Dev/conversion tooling only, off the runtime path; `uv.lock` pins exact versions | Pin if a tool requires bounds tighter than `uv.lock` |
| No Gradle lockfile in `apps/mobile` | Direct versions are pinned in `build.gradle.kts`; transitive locking is pending | Enable Gradle `dependencyLocking` in a dedicated PR |
