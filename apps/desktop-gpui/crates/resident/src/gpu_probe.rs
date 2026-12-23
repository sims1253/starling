//! Child-process GPU adapter probing so flaky Vulkan/CUDA/Metal drivers can
//! never crash or wedge the always-on `starlingd` daemon.
//!
//! Spawns `starlingd --probe-gpu [--backend <name>]` in its own process group
//! on Unix, collects stdout non-blockingly into a rolling 64 KiB tail buffer
//! (immune to inherited-pipe hangs and >64 KiB driver log spam), kills the
//! entire process group on timeout, and falls back cleanly on any failure.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use starling_engine::backend::{
    cpu_device_info, create_backend_for_device, enumerate_gpu_devices, try_default_gpu,
    ComputeDeviceInfo,
};

use crate::models::{backend_kind_str, BackendPreference};
use crate::protocol::ComputeDeviceDto;

/// Default hard timeout for the short-lived `--probe-gpu` child process.
pub const DEFAULT_GPU_PROBE_TIMEOUT: Duration = Duration::from_secs(8);
const MAX_PROBE_TAIL_BYTES: usize = 64 * 1024;

/// Result emitted by `starlingd --probe-gpu` and consumed by the parent daemon.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuProbeReport {
    pub available: bool,
    pub backend: String,
    pub device: Option<String>,
    pub error: Option<String>,
    #[serde(default)]
    pub transient: bool,
    /// Hardware GPU adapters discovered during the isolated probe.
    #[serde(default)]
    pub devices: Vec<ComputeDeviceDto>,
}

impl GpuProbeReport {
    pub fn fallback(reason: impl Into<String>) -> Self {
        Self {
            available: false,
            backend: "cpu-simd".to_string(),
            device: None,
            error: Some(reason.into()),
            transient: false,
            devices: Vec::new(),
        }
    }

    pub fn timeout(reason: impl Into<String>) -> Self {
        Self {
            available: false,
            backend: "cpu-simd".to_string(),
            device: None,
            error: Some(reason.into()),
            transient: true,
            devices: Vec::new(),
        }
    }
}

fn to_dto(info: ComputeDeviceInfo) -> ComputeDeviceDto {
    ComputeDeviceDto {
        id: info.id,
        label: info.label,
        backend: backend_kind_str(info.backend).to_string(),
        kind: info.kind,
    }
}

/// Runs the CubeCL GPU probe in the current process (called only inside the
/// short-lived `starlingd --probe-gpu` child process).
pub fn run_in_process_probe(backend_filter: Option<&BackendPreference>) -> GpuProbeReport {
    let result = std::panic::catch_unwind(|| match backend_filter {
        Some(pref) if !pref.is_auto() => create_backend_for_device(pref.as_str())
            .map(|b| (Some(b), Vec::new()))
            .map_err(|e| format!("{e}")),
        _ => {
            let devices: Vec<ComputeDeviceDto> = enumerate_gpu_devices()
                .into_iter()
                .map(to_dto)
                .collect();
            Ok((try_default_gpu(), devices))
        }
    });
    match result {
        Ok(Ok((Some(backend), devices))) => GpuProbeReport {
            available: true,
            backend: backend_kind_str(backend.kind()).to_string(),
            device: Some(backend.device_name().to_string()),
            error: None,
            transient: false,
            devices,
        },
        Ok(Ok((None, devices))) => GpuProbeReport {
            available: false,
            backend: "cpu-simd".to_string(),
            device: None,
            error: None,
            transient: false,
            devices,
        },
        Ok(Err(err)) => GpuProbeReport::fallback(err),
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

fn append_rolling_tail(buf: &mut Vec<u8>, chunk: &[u8]) {
    if chunk.len() >= MAX_PROBE_TAIL_BYTES {
        buf.clear();
        buf.extend_from_slice(&chunk[chunk.len() - MAX_PROBE_TAIL_BYTES..]);
        return;
    }
    let excess = (buf.len() + chunk.len()).saturating_sub(MAX_PROBE_TAIL_BYTES);
    if excess > 0 {
        buf.drain(0..excess);
    }
    buf.extend_from_slice(chunk);
}

/// Executes `exe --probe-gpu [--backend <pref>]` with a strict hard deadline.
///
/// Uses non-blocking pipe reads into a rolling 64 KiB tail buffer and kills
/// the entire process group on timeout so inherited stdout handles in
/// descendant processes can never hang the daemon.
pub fn probe_gpu_subprocess(exe: &Path, timeout: Duration) -> GpuProbeReport {
    probe_gpu_subprocess_for(exe, None, timeout)
}

/// Same as [`probe_gpu_subprocess`], probing a specific requested backend.
pub fn probe_gpu_subprocess_for(
    exe: &Path,
    backend_pref: Option<&BackendPreference>,
    timeout: Duration,
) -> GpuProbeReport {
    let mut cmd = Command::new(exe);
    cmd.arg("--probe-gpu");
    if let Some(pref) = backend_pref {
        cmd.arg("--backend").arg(pref.as_str());
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            return GpuProbeReport::fallback(format!("failed to spawn GPU probe: {err}"));
        }
    };

    let deadline = Instant::now() + timeout;

    #[cfg(unix)]
    let (status, tail) = {
        let mut stdout_pipe = child.stdout.take();
        if let Some(ref f) = stdout_pipe {
            use std::os::unix::io::AsRawFd;
            unsafe {
                let flags = libc::fcntl(f.as_raw_fd(), libc::F_GETFL);
                if flags >= 0 {
                    let _ = libc::fcntl(f.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK);
                }
            }
        }

        let mut tail = Vec::new();
        let mut chunk = [0u8; 4096];

        let mut drain_available =
            |pipe: &mut Option<std::process::ChildStdout>, buf: &mut Vec<u8>| {
                if let Some(out) = pipe.as_mut() {
                    loop {
                        match out.read(&mut chunk) {
                            Ok(0) => {
                                *pipe = None;
                                break;
                            }
                            Ok(n) => append_rolling_tail(buf, &chunk[..n]),
                            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                            Err(_) => {
                                *pipe = None;
                                break;
                            }
                        }
                    }
                }
            };

        let kill_group = |child: &mut std::process::Child| {
            unsafe {
                let _ = libc::kill(-(child.id() as i32), libc::SIGKILL);
            }
            let _ = child.kill();
            let _ = child.wait();
        };

        let status = loop {
            drain_available(&mut stdout_pipe, &mut tail);
            match child.try_wait() {
                Ok(Some(st)) => {
                    // One final non-blocking drain after child exit (never waits on
                    // inherited stdout held open by background descendants!).
                    drain_available(&mut stdout_pipe, &mut tail);
                    break Ok(st);
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        kill_group(&mut child);
                        return GpuProbeReport::timeout(format!(
                            "GPU probe timed out after {:.1}s",
                            timeout.as_secs_f64()
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(err) => {
                    kill_group(&mut child);
                    break Err(err);
                }
            }
        };
        (status, tail)
    };

    #[cfg(not(unix))]
    let (status, tail) = {
        use std::sync::Arc;
        // Anonymous pipes on Windows are blocking, so drain stdout on a
        // dedicated reader thread to keep the timeout loop non-blocking.
        let shared_tail = Arc::new(Mutex::new(Vec::new()));
        let reader_tail = Arc::clone(&shared_tail);
        let reader = child.stdout.take().and_then(|mut out| {
            std::thread::Builder::new()
                .name("starling-gpu-probe-read".into())
                .spawn(move || {
                    let mut chunk = [0u8; 4096];
                    loop {
                        match out.read(&mut chunk) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                let mut buf =
                                    reader_tail.lock().unwrap_or_else(PoisonError::into_inner);
                                append_rolling_tail(&mut buf, &chunk[..n]);
                            }
                        }
                    }
                })
                .ok()
        });

        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => {
                    if let Some(handle) = reader {
                        let drain_deadline = Instant::now() + Duration::from_millis(250);
                        while !handle.is_finished() && Instant::now() < drain_deadline {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        if handle.is_finished() {
                            let _ = handle.join();
                        }
                    }
                    break Ok(st);
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        return GpuProbeReport::timeout(format!(
                            "GPU probe timed out after {:.1}s",
                            timeout.as_secs_f64()
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(err) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Err(err);
                }
            }
        };
        let tail = shared_tail
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        (status, tail)
    };

    let stdout = String::from_utf8_lossy(&tail);
    match status {
        Ok(st) if st.success() => parse_probe_output(&stdout),
        Ok(st) => GpuProbeReport::fallback(format!("GPU probe exited abnormally ({st})")),
        Err(err) => GpuProbeReport::fallback(format!("GPU probe wait failed: {err}")),
    }
}

static AUTO_CACHE: Mutex<Option<GpuProbeReport>> = Mutex::new(None);

fn run_isolated_probe(backend_pref: &BackendPreference) -> GpuProbeReport {
    #[cfg(test)]
    {
        run_in_process_probe(Some(backend_pref))
    }
    #[cfg(not(test))]
    {
        match std::env::current_exe() {
            Ok(exe) => probe_gpu_subprocess_for(&exe, Some(backend_pref), DEFAULT_GPU_PROBE_TIMEOUT),
            Err(err) => GpuProbeReport::fallback(format!(
                "unable to locate executable for isolated GPU probe: {err}"
            )),
        }
    }
}

/// Probes `backend_pref` (default `Auto`) via the isolated `--probe-gpu` child
/// process, failing closed to CPU SIMD if the executable cannot be re-exec'd.
///
/// Definitive results for `Auto` are cached for the daemon lifetime; transient
/// timeouts are retried on subsequent checks.
pub fn probe_gpu_cached(backend_pref: &BackendPreference) -> GpuProbeReport {
    if backend_pref.is_auto() {
        let guard = AUTO_CACHE.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(ref cached) = *guard {
            if !cached.transient {
                return cached.clone();
            }
        }
    }

    let report = run_isolated_probe(backend_pref);

    if backend_pref.is_auto() && !report.transient {
        let mut guard = AUTO_CACHE.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = Some(report.clone());
    }
    report
}

/// Runs a fresh isolated `Auto` GPU probe, bypassing any cached result and
/// updating the cache when the probe returns a definitive result.
pub fn probe_gpu_fresh() -> GpuProbeReport {
    let report = run_isolated_probe(&BackendPreference::Auto);
    if !report.transient {
        let mut guard = AUTO_CACHE.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = Some(report.clone());
    }
    report
}

/// Convenience wrapper returning the cached `Auto` probe report.
pub fn cached_gpu_probe() -> GpuProbeReport {
    probe_gpu_cached(&BackendPreference::Auto)
}

fn devices_from_probe(probe: GpuProbeReport) -> Vec<ComputeDeviceDto> {
    let mut devices = probe.devices;
    if probe.available && devices.is_empty() && probe.backend != "cpu-simd" {
        devices.push(ComputeDeviceDto {
            id: probe.backend.clone(),
            label: probe
                .device
                .unwrap_or_else(|| format!("GPU ({})", probe.backend)),
            backend: probe.backend,
            kind: "gpu".to_string(),
        });
    }
    devices.push(to_dto(cpu_device_info()));
    devices
}

/// Returns selectable compute devices from the cached probe (plus CPU SIMD).
pub fn cached_compute_devices() -> Vec<ComputeDeviceDto> {
    devices_from_probe(cached_gpu_probe())
}

/// Re-probes hardware GPUs in the isolated child process, updates the daemon's
/// probe cache, and returns the fresh list of selectable compute devices.
pub fn refresh_compute_devices() -> Vec<ComputeDeviceDto> {
    devices_from_probe(probe_gpu_fresh())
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

    #[test]
    fn rolling_tail_preserves_trailing_json_past_64k() {
        let mut buf = Vec::new();
        let noise = vec![b'x'; MAX_PROBE_TAIL_BYTES * 2];
        append_rolling_tail(&mut buf, &noise);
        let line = b"\n{\"available\":true,\"backend\":\"cubecl-wgpu\",\"device\":\"Tail GPU\",\"error\":null}\n";
        append_rolling_tail(&mut buf, line);
        assert!(buf.len() <= MAX_PROBE_TAIL_BYTES);
        let report = parse_probe_output(&String::from_utf8_lossy(&buf));
        assert!(report.available);
        assert_eq!(report.device.as_deref(), Some("Tail GPU"));
    }

    #[cfg(unix)]
    #[test]
    fn subprocess_probe_handles_ok_crash_timeout_and_inherited_stdout() {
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

        // Inherited stdout pipe held open by a background descendant MUST NOT hang past timeout.
        let hang_bin = make_script("hang.sh", "sleep 10 &\nwait");
        let t0 = Instant::now();
        let hang = probe_gpu_subprocess(&hang_bin, Duration::from_millis(150));
        let elapsed = t0.elapsed();
        assert!(!hang.available);
        assert!(hang.transient);
        assert!(hang.error.unwrap_or_default().contains("timed out"));
        assert!(elapsed < Duration::from_millis(1500), "probe hung for {elapsed:?}");

        // Child exits quickly after spawning background process holding stdout open.
        let exit_descendant = make_script(
            "exit_desc.sh",
            "sleep 10 &\nprintf '%s\\n' '{\"available\":true,\"backend\":\"cubecl-wgpu\",\"device\":\"Fast GPU\",\"error\":null}'\nexit 0",
        );
        let t1 = Instant::now();
        let fast = probe_gpu_subprocess(&exit_descendant, Duration::from_secs(2));
        let elapsed_fast = t1.elapsed();
        assert!(fast.available);
        assert_eq!(fast.device.as_deref(), Some("Fast GPU"));
        assert!(elapsed_fast < Duration::from_millis(1000), "exit with descendant hung for {elapsed_fast:?}");

        let junk_bin = make_script("junk.sh", "echo not-json");
        let junk = probe_gpu_subprocess(&junk_bin, Duration::from_secs(2));
        assert!(!junk.available);
        assert_eq!(junk.backend, "cpu-simd");
    }
}
