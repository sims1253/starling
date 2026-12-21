//! Child-process GPU adapter probing so flaky Vulkan/CUDA/Metal drivers can
//! never crash or wedge the always-on `starlingd` daemon.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use starling_engine::backend::try_default_gpu;

use crate::models::backend_kind_str;

/// Default hard timeout for the short-lived `--probe-gpu` child process.
pub const DEFAULT_GPU_PROBE_TIMEOUT: Duration = Duration::from_secs(8);

/// Result emitted by `starlingd --probe-gpu` and consumed by the parent daemon.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuProbeReport {
    pub available: bool,
    pub backend: String,
    pub device: Option<String>,
    pub error: Option<String>,
}

impl GpuProbeReport {
    pub fn fallback(reason: impl Into<String>) -> Self {
        Self {
            available: false,
            backend: "cpu-simd".to_string(),
            device: None,
            error: Some(reason.into()),
        }
    }
}

/// Runs the CubeCL GPU probe in the current process (called only inside the
/// short-lived `starlingd --probe-gpu` child process).
pub fn run_in_process_probe() -> GpuProbeReport {
    let result = std::panic::catch_unwind(try_default_gpu);
    match result {
        Ok(Some(backend)) => GpuProbeReport {
            available: true,
            backend: backend_kind_str(backend.kind()).to_string(),
            device: Some(backend.device_name().to_string()),
            error: None,
        },
        Ok(None) => GpuProbeReport {
            available: false,
            backend: "cpu-simd".to_string(),
            device: None,
            error: None,
        },
        Err(_) => GpuProbeReport::fallback("GPU probe panicked during runtime initialization"),
    }
}

/// Parses JSON output from `exe --probe-gpu`, scanning from the last non-empty
/// line so noisy GPU driver banners printed to stdout cannot break parsing.
pub fn parse_probe_output(stdout: &str) -> GpuProbeReport {
    for line in stdout.lines().rev() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(report) = serde_json::from_str::<GpuProbeReport>(trimmed) {
            return report;
        }
    }
    GpuProbeReport::fallback("GPU probe produced no valid JSON report")
}

/// Executes `exe --probe-gpu` with a strict deadline, killing and reaping the
/// child on timeout and falling back cleanly to CPU SIMD on any crash/error.
pub fn probe_gpu_subprocess(exe: &Path, timeout: Duration) -> GpuProbeReport {
    let mut child = match Command::new(exe)
        .arg("--probe-gpu")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(err) => {
            return GpuProbeReport::fallback(format!("failed to spawn GPU probe: {err}"));
        }
    };

    let stdout_pipe = child.stdout.take();
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut out) = stdout_pipe {
            let _ = out.by_ref().take(64 * 1024).read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Ok(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = reader.join();
                    return GpuProbeReport::fallback(format!(
                        "GPU probe timed out after {:.1}s",
                        timeout.as_secs_f64()
                    ));
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(err) => break Err(err),
        }
    };

    let stdout = reader.join().unwrap_or_default();
    match status {
        Ok(st) if st.success() => parse_probe_output(&stdout),
        Ok(st) => GpuProbeReport::fallback(format!("GPU probe exited abnormally ({st})")),
        Err(err) => GpuProbeReport::fallback(format!("GPU probe wait failed: {err}")),
    }
}

/// Cached once-per-process subprocess GPU probe result for `starlingd`.
///
/// Only spawns `--probe-gpu` when the current binary is `starlingd` itself so
/// `cargo test` harnesses never re-invoke themselves with an unknown CLI flag.
pub fn cached_gpu_probe() -> &'static GpuProbeReport {
    static CACHED: OnceLock<GpuProbeReport> = OnceLock::new();
    CACHED.get_or_init(|| {
        let Ok(exe) = std::env::current_exe() else {
            return GpuProbeReport::fallback("unable to locate starlingd executable for GPU probe");
        };
        let is_starlingd = exe
            .file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s == "starlingd");
        if is_starlingd {
            probe_gpu_subprocess(&exe, DEFAULT_GPU_PROBE_TIMEOUT)
        } else {
            run_in_process_probe()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_probe_json_ignoring_driver_banners() {
        let out = "MESA-INTEL: warning line\n{\"available\":true,\"backend\":\"cubecl-wgpu\",\"device\":\"Test GPU\",\"error\":null}\n";
        let report = parse_probe_output(out);
        assert!(report.available);
        assert_eq!(report.backend, "cubecl-wgpu");
        assert_eq!(report.device.as_deref(), Some("Test GPU"));
        assert!(report.error.is_none());

        let bad = parse_probe_output("segfault noise\n");
        assert!(!bad.available);
        assert_eq!(bad.backend, "cpu-simd");
        assert!(bad.error.is_some());
    }

    #[cfg(unix)]
    #[test]
    fn subprocess_probe_handles_ok_crash_and_timeout() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let make_script = |name: &str, body: &str| {
            let p = dir.path().join(name);
            std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
            let mut perms = std::fs::metadata(&p).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&p, perms).unwrap();
            p
        };

        let ok_bin = make_script(
            "ok.sh",
            "printf '%s\\n' '{\"available\":true,\"backend\":\"cubecl-wgpu\",\"device\":\"Mock GPU\",\"error\":null}'",
        );
        let ok = probe_gpu_subprocess(&ok_bin, Duration::from_secs(2));
        assert!(ok.available);
        assert_eq!(ok.device.as_deref(), Some("Mock GPU"));

        let crash_bin = make_script("crash.sh", "exit 139");
        let crash = probe_gpu_subprocess(&crash_bin, Duration::from_secs(2));
        assert!(!crash.available);
        assert_eq!(crash.backend, "cpu-simd");
        assert!(crash.error.unwrap_or_default().contains("139"));

        let hang_bin = make_script("hang.sh", "sleep 10");
        let hang = probe_gpu_subprocess(&hang_bin, Duration::from_millis(120));
        assert!(!hang.available);
        assert_eq!(hang.backend, "cpu-simd");
        assert!(hang.error.unwrap_or_default().contains("timed out"));

        let junk_bin = make_script("junk.sh", "echo not-json");
        let junk = probe_gpu_subprocess(&junk_bin, Duration::from_secs(2));
        assert!(!junk.available);
        assert_eq!(junk.backend, "cpu-simd");
    }
}
