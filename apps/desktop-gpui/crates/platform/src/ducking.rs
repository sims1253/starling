//! dB-space smootherstep media ducking with manual-override detection,
//! serialized rapid-take coordination, and crash recovery (`duck-restore.json`).
//!
//! When recording starts (opt-in via `duckMediaDuringRecording`), active
//! non-Starling media streams are attenuated by `-15 dB` (configurable) along
//! a Ken Perlin smootherstep S-curve (`6t^5 - 15t^4 + 10t^3`), ramping down in
//! ~0.3 s and back up in ~1.2 s.
//!
//! PulseAudio / PipeWire `pa_volume_t` is cubic in amplitude
//! (`linear = (vol / 65536)^3`, i.e. `dB = 60 * log10(vol / 65536)`), so a
//! `db` attenuation scales raw `pa_volume_t` by `10^(db / 60)`.
//!
//! If the user adjusts a stream's volume manually mid-dictation, Starling
//! stops modifying that stream so the user's change always wins. Original
//! volumes and stream identity are persisted atomically to
//! `<data_dir>/duck-restore.json` so a daemon crash recovers media volumes
//! cleanly on the next startup. Unresolved entries are retained when the mixer
//! is unavailable or a read/write fails.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// Default attenuation in decibels (negative value lowers media volume).
pub const DEFAULT_DUCK_DB: f32 = -15.0;
/// Ramp-down duration when recording starts.
pub const DUCK_DOWN_DURATION: Duration = Duration::from_millis(300);
/// Ramp-up duration when recording stops/cancels.
pub const DUCK_UP_DURATION: Duration = Duration::from_millis(1200);
/// PulseAudio / PipeWire nominal 0 dB integer volume (100%).
pub const PA_VOLUME_NORM: u32 = 65_536;
/// Crash-recovery state file stored inside the resident data directory.
pub const DUCK_RESTORE_FILENAME: &str = "duck-restore.json";

/// Minimum per-channel difference treated as a manual user volume change
/// (~0.1% of nominal volume, tolerates PulseAudio rounding).
const USER_CHANGE_TOLERANCE: u32 = 64;
const RAMP_STEP_INTERVAL: Duration = Duration::from_millis(20);
const PACTL_TIMEOUT: Duration = Duration::from_millis(500);
const RESTORE_FORMAT_VERSION: u32 = 2;

static TMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// Ken Perlin smootherstep S-curve: `6t^5 - 15t^4 + 10t^3` for `t` clamped to `[0, 1]`.
#[inline]
pub fn smootherstep(t: f64) -> f64 {
    let x = t.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

/// Converts decibels to linear amplitude multiplier (`10^(db / 20)`).
#[inline]
pub fn db_to_linear(db: f64) -> f64 {
    10.0f64.powf(db / 20.0)
}

/// Converts decibels to a PulseAudio/PipeWire cubic `pa_volume_t` multiplier
/// (`10^(db / 60)`, matching `pa_sw_volume_from_dB`).
#[inline]
pub fn db_to_pa_factor(db: f64) -> f64 {
    10.0f64.powf(db / 60.0)
}

/// Scales a raw PulseAudio/PipeWire `pa_volume_t` channel value by
/// `attenuation_db` using PulseAudio's cubic dB curve (`10^(db / 60)`).
#[inline]
pub fn scale_pa_volume(original: u32, attenuation_db: f64) -> u32 {
    let scaled = (original as f64 * db_to_pa_factor(attenuation_db)).round();
    scaled.clamp(0.0, u32::MAX as f64) as u32
}

/// Computes the attenuated channel volumes for progress `t in [0, 1]` along the
/// smootherstep curve from `0 dB` to `target_db`.
pub fn duck_curve_volumes(original: &[u32], target_db: f64, t: f64) -> Vec<u32> {
    let db = target_db * smootherstep(t);
    original.iter().map(|&v| scale_pa_volume(v, db)).collect()
}

/// One active playback stream reported by the OS mixer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaStream {
    pub id: u32,
    pub name: String,
    pub app_name: String,
    pub binary: String,
    pub muted: bool,
    pub channel_volumes: Vec<u32>,
}

impl MediaStream {
    /// Returns `true` if this stream appears to belong to Starling itself.
    pub fn is_starling(&self) -> bool {
        let matches = |s: &str| s.to_ascii_lowercase().contains("starling");
        matches(&self.app_name) || matches(&self.binary) || matches(&self.name)
    }

    /// Stable human/app identity used alongside numeric stream ID during crash recovery
    /// to avoid restoring an unrelated process that reused a sink-input index.
    pub fn identity_key(&self) -> String {
        let app = self.app_name.trim().to_ascii_lowercase();
        let bin = self.binary.trim().to_ascii_lowercase();
        if !app.is_empty() || !bin.is_empty() {
            format!("{app}|{bin}")
        } else {
            self.name.trim().to_ascii_lowercase()
        }
    }

    /// Human-readable display label.
    pub fn display_name(&self) -> String {
        if !self.app_name.is_empty() {
            self.app_name.clone()
        } else if !self.binary.is_empty() {
            self.binary.clone()
        } else {
            self.name.clone()
        }
    }
}

/// Pluggable mixer abstraction (production uses `PactlMixer` on Linux;
/// tests inject a deterministic in-memory mixer).
pub trait AudioMixer: Send + Sync {
    fn list_streams(&self) -> Result<Vec<MediaStream>, String>;
    fn set_stream_volume(&self, id: u32, channel_volumes: &[u32]) -> Result<(), String>;
    fn is_available(&self) -> bool;
}

/// Graceful no-op mixer for platforms or environments without PipeWire/PulseAudio.
#[derive(Default)]
pub struct NoopMixer;

impl AudioMixer for NoopMixer {
    fn list_streams(&self) -> Result<Vec<MediaStream>, String> {
        Ok(Vec::new())
    }

    fn set_stream_volume(&self, _id: u32, _channel_volumes: &[u32]) -> Result<(), String> {
        Ok(())
    }

    fn is_available(&self) -> bool {
        false
    }
}

/// Returns the default platform mixer (`PactlMixer` on Linux when `pactl` is
/// reachable, otherwise `NoopMixer`).
pub fn default_mixer() -> Arc<dyn AudioMixer> {
    #[cfg(target_os = "linux")]
    {
        let mixer = PactlMixer::new();
        if mixer.is_available() {
            return Arc::new(mixer);
        }
    }
    Arc::new(NoopMixer)
}

#[cfg(target_os = "linux")]
fn run_pactl_bounded(mut cmd: std::process::Command, timeout: Duration) -> Result<Vec<u8>, String> {
    use std::io::Read;
    use std::process::Stdio;

    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let mut child = cmd.spawn().map_err(|e| format!("failed to run pactl: {e}"))?;
    let mut stdout_pipe = child.stdout.take();
    #[cfg(unix)]
    if let Some(ref f) = stdout_pipe {
        use std::os::unix::io::AsRawFd;
        unsafe {
            let flags = libc::fcntl(f.as_raw_fd(), libc::F_GETFL);
            if flags >= 0 {
                let _ = libc::fcntl(f.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK);
            }
        }
    }

    let deadline = Instant::now() + timeout;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut eof = stdout_pipe.is_none();
    const MAX_OUT: usize = 512 * 1024;

    loop {
        if let Some(ref mut out) = stdout_pipe {
            loop {
                match out.read(&mut chunk) {
                    Ok(0) => {
                        eof = true;
                        break;
                    }
                    Ok(n) => {
                        if buf.len() + n <= MAX_OUT {
                            buf.extend_from_slice(&chunk[..n]);
                        } else {
                            break;
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(_) => {
                        eof = true;
                        break;
                    }
                }
            }
        }

        match child.try_wait() {
            Ok(Some(status)) => {
                if !eof {
                    if let Some(ref mut out) = stdout_pipe {
                        while let Ok(n) = out.read(&mut chunk) {
                            if n == 0 || buf.len() + n > MAX_OUT {
                                break;
                            }
                            buf.extend_from_slice(&chunk[..n]);
                        }
                    }
                }
                return if status.success() {
                    Ok(buf)
                } else {
                    Err(format!("pactl exited with {status}"))
                };
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    #[cfg(unix)]
                    unsafe {
                        let _ = libc::kill(-(child.id() as i32), libc::SIGKILL);
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("pactl timed out after {}ms", timeout.as_millis()));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(err) => return Err(format!("pactl wait failed: {err}")),
        }
    }
}

/// Linux PipeWire/PulseAudio mixer backed by bounded `pactl` invocations.
#[cfg(target_os = "linux")]
pub struct PactlMixer {
    available: bool,
}

#[cfg(target_os = "linux")]
impl Default for PactlMixer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_os = "linux")]
impl PactlMixer {
    pub fn new() -> Self {
        let mut cmd = std::process::Command::new("pactl");
        cmd.arg("--version");
        let available = run_pactl_bounded(cmd, PACTL_TIMEOUT).is_ok();
        Self { available }
    }
}

#[cfg(target_os = "linux")]
impl AudioMixer for PactlMixer {
    fn list_streams(&self) -> Result<Vec<MediaStream>, String> {
        if !self.available {
            return Err("pactl unavailable".to_string());
        }
        let mut cmd = std::process::Command::new("pactl");
        cmd.args(["-f", "json", "list", "sink-inputs"]);
        let out = run_pactl_bounded(cmd, PACTL_TIMEOUT)?;
        parse_pactl_sink_inputs(&out)
    }

    fn set_stream_volume(&self, id: u32, channel_volumes: &[u32]) -> Result<(), String> {
        if !self.available {
            return Err("pactl unavailable".to_string());
        }
        if channel_volumes.is_empty() {
            return Ok(());
        }
        let mut cmd = std::process::Command::new("pactl");
        cmd.arg("set-sink-input-volume").arg(id.to_string());
        for &v in channel_volumes {
            cmd.arg(v.to_string());
        }
        run_pactl_bounded(cmd, PACTL_TIMEOUT)?;
        Ok(())
    }

    fn is_available(&self) -> bool {
        self.available
    }
}

/// Parses JSON output from `pactl -f json list sink-inputs` preserving channel
/// map order.
pub fn parse_pactl_sink_inputs(json_bytes: &[u8]) -> Result<Vec<MediaStream>, String> {
    let items: Vec<serde_json::Value> = serde_json::from_slice(json_bytes)
        .map_err(|e| format!("invalid pactl JSON: {e}"))?;
    let mut streams = Vec::new();
    for item in items {
        let Some(id) = item
            .get("index")
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok())
        else {
            continue;
        };
        let muted = item.get("mute").and_then(|v| v.as_bool()).unwrap_or(false);
        let props = item.get("properties");
        let app_name = props
            .and_then(|p| p.get("application.name"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let binary = props
            .and_then(|p| p.get("application.process.binary"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let name = props
            .and_then(|p| p.get("media.name"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let Some(vol_obj) = item.get("volume").and_then(|v| v.as_object()) else {
            continue;
        };
        let mut channel_volumes = Vec::new();
        if let Some(ch_map) = item.get("channel_map").and_then(|v| v.as_str()) {
            for ch in ch_map.split(',').map(str::trim).filter(|c| !c.is_empty()) {
                if let Some(val) = vol_obj
                    .get(ch)
                    .and_then(|c| c.get("value"))
                    .and_then(|v| v.as_u64())
                    .and_then(|v| u32::try_from(v).ok())
                {
                    channel_volumes.push(val);
                }
            }
        }
        if channel_volumes.is_empty() {
            for ch in vol_obj.values() {
                if let Some(val) = ch
                    .get("value")
                    .and_then(|v| v.as_u64())
                    .and_then(|v| u32::try_from(v).ok())
                {
                    channel_volumes.push(val);
                }
            }
        }
        if channel_volumes.is_empty() {
            continue;
        }
        streams.push(MediaStream {
            id,
            name,
            app_name,
            binary,
            muted,
            channel_volumes,
        });
    }
    Ok(streams)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedDuckStream {
    id: u32,
    name: String,
    #[serde(default)]
    identity: String,
    original_volumes: Vec<u32>,
    last_written_volumes: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DuckRestoreState {
    version: u32,
    streams: Vec<PersistedDuckStream>,
}

fn volumes_close(a: &[u32], b: &[u32], tol: u32) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(&x, &y)| x.abs_diff(y) <= tol)
}

fn restore_path(data_dir: &Path) -> PathBuf {
    data_dir.join(DUCK_RESTORE_FILENAME)
}

fn save_restore_state(data_dir: &Path, state: &DuckRestoreState, sync: bool) -> Result<(), String> {
    if state.streams.is_empty() {
        let _ = std::fs::remove_file(restore_path(data_dir));
        return Ok(());
    }
    std::fs::create_dir_all(data_dir)
        .map_err(|e| format!("failed to create {}: {e}", data_dir.display()))?;
    let path = restore_path(data_dir);
    let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp = data_dir.join(format!(
        "{DUCK_RESTORE_FILENAME}.{}.{nonce}.tmp",
        std::process::id()
    ));
    let bytes = serde_json::to_vec_pretty(state)
        .map_err(|e| format!("failed to serialize duck restore state: {e}"))?;
    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        f.write_all(&bytes)?;
        if sync {
            f.sync_all()?;
        }
        drop(f);
        std::fs::rename(&tmp, &path)?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("failed to persist {}: {err}", path.display()));
    }
    Ok(())
}

/// Recovers any media volumes left attenuated by a previous `starlingd` crash.
///
/// Only restores streams matching both numeric `id` and app `identity` whose
/// current volume still matches `last_written_volumes` (preserving manual user
/// changes and avoiding clobbering reused IDs). Unresolved entries are **kept**
/// in `duck-restore.json` when the mixer is unavailable, listing fails, or a
/// volume write fails.
pub fn recover_ducking(data_dir: &Path, mixer: &dyn AudioMixer) -> usize {
    let path = restore_path(data_dir);
    let Ok(bytes) = std::fs::read(&path) else {
        return 0;
    };
    let parsed: DuckRestoreState = match serde_json::from_slice::<DuckRestoreState>(&bytes) {
        Ok(s) if s.version == RESTORE_FORMAT_VERSION => s,
        _ => {
            // Unrecognized/corrupt schema: remove so startup doesn't loop on garbage.
            let _ = std::fs::remove_file(&path);
            return 0;
        }
    };
    if !mixer.is_available() {
        // Keep recovery journal intact until a mixer becomes available.
        return 0;
    }
    let Ok(live) = mixer.list_streams() else {
        // Keep recovery journal intact for retry on transient listing failure.
        return 0;
    };

    let mut restored = 0usize;
    let mut unresolved: Vec<PersistedDuckStream> = Vec::new();
    for entry in parsed.streams {
        let Some(stream) = live.iter().find(|s| s.id == entry.id) else {
            // Confirmed absent from live stream list — drop.
            continue;
        };
        if !entry.identity.is_empty() && stream.identity_key() != entry.identity {
            // Reused numeric ID belongs to a different application — drop.
            continue;
        }
        if !volumes_close(
            &stream.channel_volumes,
            &entry.last_written_volumes,
            USER_CHANGE_TOLERANCE,
        ) {
            // User changed volume manually — preserve user choice and drop.
            continue;
        }
        if stream.channel_volumes == entry.original_volumes {
            continue;
        }
        match mixer.set_stream_volume(entry.id, &entry.original_volumes) {
            Ok(()) => restored += 1,
            Err(_) => unresolved.push(entry),
        }
    }

    if unresolved.is_empty() {
        let _ = std::fs::remove_file(&path);
    } else {
        let _ = save_restore_state(
            data_dir,
            &DuckRestoreState {
                version: RESTORE_FORMAT_VERSION,
                streams: unresolved,
            },
            true,
        );
    }
    restored
}

#[derive(Clone)]
struct TrackedStream {
    id: u32,
    name: String,
    identity: String,
    original_volumes: Vec<u32>,
    last_written_volumes: Vec<u32>,
    user_adjusted: bool,
    gone: bool,
    restore_failed: bool,
}

impl TrackedStream {
    fn needs_restore(&self) -> bool {
        !self.user_adjusted && !self.gone && self.last_written_volumes != self.original_volumes
    }

    fn to_persisted(&self) -> Option<PersistedDuckStream> {
        if self.user_adjusted || self.gone {
            return None;
        }
        if self.last_written_volumes == self.original_volumes && !self.restore_failed {
            return None;
        }
        Some(PersistedDuckStream {
            id: self.id,
            name: self.name.clone(),
            identity: self.identity.clone(),
            original_volumes: self.original_volumes.clone(),
            last_written_volumes: self.last_written_volumes.clone(),
        })
    }
}

struct DuckState {
    streams: Vec<TrackedStream>,
    current_db: f64,
    active_ramp: Option<(Arc<AtomicBool>, JoinHandle<()>)>,
}

/// Daemon-owned serialized controller for media ducking.
///
/// Prevents overlapping ramp-down/ramp-up workers across back-to-back takes:
/// starting a new take cancels any in-flight restore ramp and retains the
/// surviving `original_volumes` baseline so playback is never permanently lowered.
pub struct DuckController {
    data_dir: PathBuf,
    mixer: Arc<dyn AudioMixer>,
    down_duration: Duration,
    up_duration: Duration,
    inner: Arc<Mutex<DuckState>>,
}

impl DuckController {
    pub fn new(data_dir: PathBuf, mixer: Arc<dyn AudioMixer>) -> Self {
        Self::with_durations(data_dir, mixer, DUCK_DOWN_DURATION, DUCK_UP_DURATION)
    }

    pub fn with_durations(
        data_dir: PathBuf,
        mixer: Arc<dyn AudioMixer>,
        down_duration: Duration,
        up_duration: Duration,
    ) -> Self {
        Self {
            data_dir,
            mixer,
            down_duration,
            up_duration,
            inner: Arc::new(Mutex::new(DuckState {
                streams: Vec::new(),
                current_db: 0.0,
                active_ramp: None,
            })),
        }
    }

    fn cancel_and_join_ramp(&self) {
        let ramp = {
            let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some((stop, handle)) = st.active_ramp.take() {
                stop.store(true, Ordering::SeqCst);
                Some(handle)
            } else {
                None
            }
        };
        if let Some(handle) = ramp {
            let _ = handle.join();
        }
    }

    /// Starts (or seamlessly continues) ducking active non-Starling media streams.
    pub fn begin_take(&self, attenuation_db: f32) {
        let target_db = if attenuation_db.is_finite() {
            (attenuation_db as f64).min(0.0)
        } else {
            DEFAULT_DUCK_DB as f64
        };
        if target_db >= -0.05 || !self.mixer.is_available() {
            return;
        }
        // Cancel and join any previous ramp-up FIRST so we never race or overwrite baselines.
        self.cancel_and_join_ramp();

        let Ok(live) = self.mixer.list_streams() else {
            return;
        };

        let start_db = {
            let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            // Retain existing baseline for streams still alive & not user-adjusted.
            let mut next_streams: Vec<TrackedStream> = Vec::new();
            for prev in st.streams.drain(..) {
                if prev.user_adjusted || prev.gone {
                    continue;
                }
                if let Some(cur) = live.iter().find(|s| s.id == prev.id) {
                    if cur.identity_key() == prev.identity
                        && volumes_close(
                            &cur.channel_volumes,
                            &prev.last_written_volumes,
                            USER_CHANGE_TOLERANCE,
                        )
                    {
                        next_streams.push(TrackedStream {
                            restore_failed: false,
                            ..prev
                        });
                    }
                }
            }
            for s in live {
                if s.muted || s.is_starling() || s.channel_volumes.is_empty() {
                    continue;
                }
                if next_streams.iter().any(|t| t.id == s.id) {
                    continue;
                }
                next_streams.push(TrackedStream {
                    id: s.id,
                    name: s.display_name(),
                    identity: s.identity_key(),
                    last_written_volumes: s.channel_volumes.clone(),
                    original_volumes: s.channel_volumes,
                    user_adjusted: false,
                    gone: false,
                    restore_failed: false,
                });
            }
            let start = if st.streams.is_empty() && next_streams.iter().all(|s| s.last_written_volumes == s.original_volumes) {
                0.0
            } else {
                st.current_db
            };
            st.streams = next_streams;
            st.current_db = start;
            if st.streams.is_empty() {
                return;
            }
            let persisted = build_restore_state(&st.streams);
            if !persisted.streams.is_empty() {
                let _ = save_restore_state(&self.data_dir, &persisted, true);
            }
            start
        };

        let stop = Arc::new(AtomicBool::new(false));
        let stop_t = stop.clone();
        let data_dir = self.data_dir.clone();
        let mixer = self.mixer.clone();
        let inner = self.inner.clone();
        let down = self.down_duration;
        let handle = std::thread::Builder::new()
            .name("starling-media-duck-down".into())
            .spawn(move || {
                ramp_volumes(&data_dir, mixer.as_ref(), &inner, start_db, target_db, down, Some(&stop_t), false);
            });
        if let Ok(h) = handle {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .active_ramp = Some((stop, h));
        }
    }

    /// Smoothly ramps surviving tracked streams back to their original volumes.
    pub fn end_take(&self) {
        self.cancel_and_join_ramp();
        let (start_db, has_work) = {
            let st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            let needs = st.streams.iter().any(TrackedStream::needs_restore);
            (st.current_db, needs)
        };
        if !has_work {
            let mut st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if !st.streams.is_empty() {
                let persisted = build_restore_state(&st.streams);
                if persisted.streams.is_empty() {
                    let _ = std::fs::remove_file(restore_path(&self.data_dir));
                } else {
                    let _ = save_restore_state(&self.data_dir, &persisted, true);
                }
                st.streams.clear();
                st.current_db = 0.0;
            }
            return;
        }

        let stop = Arc::new(AtomicBool::new(false));
        let stop_t = stop.clone();
        let data_dir = self.data_dir.clone();
        let mixer = self.mixer.clone();
        let inner = self.inner.clone();
        let up = self.up_duration;
        let handle = std::thread::Builder::new()
            .name("starling-media-duck-up".into())
            .spawn(move || {
                ramp_volumes(&data_dir, mixer.as_ref(), &inner, start_db, 0.0, up, Some(&stop_t), true);
            });
        if let Ok(h) = handle {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .active_ramp = Some((stop, h));
        }
    }

    /// Synchronously finishes any in-flight ramp / restores surviving streams on daemon shutdown.
    pub fn shutdown_join(&self) {
        self.cancel_and_join_ramp();
        let (start_db, needs) = {
            let st = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            (st.current_db, st.streams.iter().any(TrackedStream::needs_restore))
        };
        if needs {
            ramp_volumes(
                &self.data_dir,
                self.mixer.as_ref(),
                &self.inner,
                start_db,
                0.0,
                Duration::ZERO,
                None,
                true,
            );
        }
    }

    /// Returns count of currently tracked streams (for diagnostics/tests).
    pub fn tracked_stream_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .streams
            .len()
    }
}

impl Drop for DuckController {
    fn drop(&mut self) {
        self.cancel_and_join_ramp();
    }
}

fn build_restore_state(streams: &[TrackedStream]) -> DuckRestoreState {
    DuckRestoreState {
        version: RESTORE_FORMAT_VERSION,
        streams: streams.iter().filter_map(TrackedStream::to_persisted).collect(),
    }
}

#[allow(clippy::too_many_arguments)]
fn ramp_volumes(
    data_dir: &Path,
    mixer: &dyn AudioMixer,
    inner: &Mutex<DuckState>,
    from_db: f64,
    to_db: f64,
    duration: Duration,
    cancel: Option<&AtomicBool>,
    is_restore: bool,
) {
    let started = Instant::now();
    let mut read_failed = false;

    loop {
        if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
            break;
        }
        let elapsed = started.elapsed();
        let t = if duration.is_zero() || elapsed >= duration {
            1.0
        } else {
            (elapsed.as_secs_f64() / duration.as_secs_f64()).clamp(0.0, 1.0)
        };
        let db = from_db + (to_db - from_db) * smootherstep(t);

        let Ok(live) = mixer.list_streams() else {
            // Preserve recovery state on transient listing failure.
            read_failed = true;
            break;
        };

        let mut updates: Vec<(u32, Vec<u32>)> = Vec::new();
        {
            let mut st = inner.lock().unwrap_or_else(PoisonError::into_inner);
            for s in &mut st.streams {
                if s.user_adjusted || s.gone {
                    continue;
                }
                let Some(cur) = live.iter().find(|l| l.id == s.id) else {
                    s.gone = true;
                    continue;
                };
                if cur.identity_key() != s.identity {
                    s.gone = true;
                    continue;
                }
                if !volumes_close(
                    &cur.channel_volumes,
                    &s.last_written_volumes,
                    USER_CHANGE_TOLERANCE,
                ) {
                    s.user_adjusted = true;
                    continue;
                }
                let next_vols: Vec<u32> = if is_restore && t >= 1.0 {
                    s.original_volumes.clone()
                } else {
                    s.original_volumes
                        .iter()
                        .map(|&v| scale_pa_volume(v, db))
                        .collect()
                };
                if next_vols != s.last_written_volumes {
                    updates.push((s.id, next_vols));
                }
            }
            st.current_db = db;
        }

        for (id, vols) in updates {
            match mixer.set_stream_volume(id, &vols) {
                Ok(()) => {
                    let mut st = inner.lock().unwrap_or_else(PoisonError::into_inner);
                    if let Some(s) = st.streams.iter_mut().find(|x| x.id == id) {
                        s.last_written_volumes = vols;
                        s.restore_failed = false;
                    }
                }
                Err(_) => {
                    let mut st = inner.lock().unwrap_or_else(PoisonError::into_inner);
                    if let Some(s) = st.streams.iter_mut().find(|x| x.id == id) {
                        s.restore_failed = true;
                    }
                }
            }
        }

        // Persist without fsync on intermediate animation ticks; sync at end.
        let snapshot = {
            let st = inner.lock().unwrap_or_else(PoisonError::into_inner);
            build_restore_state(&st.streams)
        };
        if !snapshot.streams.is_empty() {
            let _ = save_restore_state(data_dir, &snapshot, t >= 1.0);
        }

        if t >= 1.0 {
            break;
        }
        std::thread::sleep(RAMP_STEP_INTERVAL);
    }

    if is_restore && !cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
        let mut st = inner.lock().unwrap_or_else(PoisonError::into_inner);
        if read_failed {
            // Keep persisted duck-restore.json untouched for next startup retry.
            let persisted = build_restore_state(&st.streams);
            if !persisted.streams.is_empty() {
                let _ = save_restore_state(data_dir, &persisted, true);
            }
            return;
        }
        let persisted = build_restore_state(&st.streams);
        if persisted.streams.is_empty() {
            let _ = std::fs::remove_file(restore_path(data_dir));
            st.streams.clear();
            st.current_db = 0.0;
        } else {
            let _ = save_restore_state(data_dir, &persisted, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct FakeMixer {
        streams: Mutex<HashMap<u32, MediaStream>>,
        fail_list: AtomicBool,
        fail_set: AtomicBool,
    }

    impl FakeMixer {
        fn new(initial: Vec<MediaStream>) -> Self {
            let map = initial.into_iter().map(|s| (s.id, s)).collect();
            Self {
                streams: Mutex::new(map),
                fail_list: AtomicBool::new(false),
                fail_set: AtomicBool::new(false),
            }
        }

        fn volume_of(&self, id: u32) -> Vec<u32> {
            self.streams.lock().unwrap()[&id].channel_volumes.clone()
        }

        fn user_set_volume(&self, id: u32, vols: Vec<u32>) {
            self.streams.lock().unwrap().get_mut(&id).unwrap().channel_volumes = vols;
        }
    }

    impl AudioMixer for FakeMixer {
        fn list_streams(&self) -> Result<Vec<MediaStream>, String> {
            if self.fail_list.load(Ordering::SeqCst) {
                return Err("mixer offline".into());
            }
            Ok(self.streams.lock().unwrap().values().cloned().collect())
        }

        fn set_stream_volume(&self, id: u32, channel_volumes: &[u32]) -> Result<(), String> {
            if self.fail_set.load(Ordering::SeqCst) {
                return Err("set failed".into());
            }
            if let Some(s) = self.streams.lock().unwrap().get_mut(&id) {
                s.channel_volumes = channel_volumes.to_vec();
            }
            Ok(())
        }

        fn is_available(&self) -> bool {
            true
        }
    }

    #[test]
    fn smootherstep_and_cubic_pa_db_math_match_spec() {
        assert_eq!(smootherstep(-1.0), 0.0);
        assert_eq!(smootherstep(0.0), 0.0);
        assert!((smootherstep(0.5) - 0.5).abs() < 1e-12);
        assert_eq!(smootherstep(1.0), 1.0);
        assert_eq!(smootherstep(2.0), 1.0);
        assert!(smootherstep(0.1) < 0.02);
        assert!(smootherstep(0.9) > 0.98);

        // PulseAudio cubic scale: -15 dB from 65536 is ~36854 (60 * log10(v/65536) == -15.0).
        let minus_15 = scale_pa_volume(PA_VOLUME_NORM, -15.0);
        assert!((minus_15 as i32 - 36_854).abs() <= 2, "got {minus_15}");
        let db_back = 60.0 * (minus_15 as f64 / PA_VOLUME_NORM as f64).log10();
        assert!((db_back - (-15.0)).abs() < 0.01, "got {db_back} dB");
        assert_eq!(scale_pa_volume(PA_VOLUME_NORM, 0.0), PA_VOLUME_NORM);
    }

    #[test]
    fn parses_pactl_json_preserving_channel_order() {
        let raw = br#"[
            {
                "index": 42,
                "mute": false,
                "channel_map": "front-left,front-right",
                "volume": {
                    "front-right": { "value": 32768 },
                    "front-left": { "value": 65536 }
                },
                "properties": {
                    "application.name": "Firefox",
                    "application.process.binary": "firefox",
                    "media.name": "Music"
                }
            }
        ]"#;
        let streams = parse_pactl_sink_inputs(raw).unwrap();
        assert_eq!(streams.len(), 1);
        assert_eq!(streams[0].id, 42);
        assert_eq!(streams[0].app_name, "Firefox");
        assert_eq!(streams[0].channel_volumes, vec![65_536, 32_768]);
    }

    #[test]
    fn controller_preserves_baseline_across_rapid_takes_and_respects_user_override() {
        let tmp = tempfile::tempdir().unwrap();
        let mixer = Arc::new(FakeMixer::new(vec![
            MediaStream {
                id: 1,
                name: "Track".into(),
                app_name: "Spotify".into(),
                binary: "spotify".into(),
                muted: false,
                channel_volumes: vec![65_536, 65_536],
            },
            MediaStream {
                id: 2,
                name: "Video".into(),
                app_name: "Firefox".into(),
                binary: "firefox".into(),
                muted: false,
                channel_volumes: vec![65_536, 65_536],
            },
            MediaStream {
                id: 3,
                name: "Cue".into(),
                app_name: "Starling".into(),
                binary: "starlingd".into(),
                muted: false,
                channel_volumes: vec![65_536],
            },
            MediaStream {
                id: 4,
                name: "Muted".into(),
                app_name: "MPV".into(),
                binary: "mpv".into(),
                muted: true,
                channel_volumes: vec![50_000],
            },
        ]));

        let ctrl = DuckController::with_durations(
            tmp.path().to_path_buf(),
            mixer.clone(),
            Duration::from_millis(60),
            Duration::from_millis(120),
        );
        ctrl.begin_take(-15.0);
        std::thread::sleep(Duration::from_millis(100));
        let ducked = scale_pa_volume(65_536, -15.0);
        assert_eq!(mixer.volume_of(1), vec![ducked, ducked]);
        assert_eq!(mixer.volume_of(3), vec![65_536], "Starling stream untouched");
        assert_eq!(mixer.volume_of(4), vec![50_000], "muted stream untouched");

        // Start a second take mid-restore — baseline MUST stay 65536 (not ducked)!
        ctrl.end_take();
        std::thread::sleep(Duration::from_millis(30));
        ctrl.begin_take(-15.0);
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(mixer.volume_of(1), vec![ducked, ducked]);

        // User adjusts stream 2 manually.
        mixer.user_set_volume(2, vec![45_000, 45_000]);
        ctrl.end_take();
        ctrl.shutdown_join();

        assert_eq!(mixer.volume_of(1), vec![65_536, 65_536], "stream 1 restored to original 65536");
        assert_eq!(mixer.volume_of(2), vec![45_000, 45_000], "user override preserved");
        assert!(!tmp.path().join(DUCK_RESTORE_FILENAME).exists());
    }

    #[test]
    fn recovery_retains_journal_on_failure_and_checks_identity() {
        let tmp = tempfile::tempdir().unwrap();
        let ducked = scale_pa_volume(65_536, -15.0);
        let state = DuckRestoreState {
            version: RESTORE_FORMAT_VERSION,
            streams: vec![
                PersistedDuckStream {
                    id: 10,
                    name: "Spotify".into(),
                    identity: "spotify|spotify".into(),
                    original_volumes: vec![65_536, 65_536],
                    last_written_volumes: vec![ducked, ducked],
                },
                PersistedDuckStream {
                    id: 11,
                    name: "VLC".into(),
                    identity: "vlc|vlc".into(),
                    original_volumes: vec![65_536, 65_536],
                    last_written_volumes: vec![ducked, ducked],
                },
            ],
        };
        save_restore_state(tmp.path(), &state, true).unwrap();

        let mixer = FakeMixer::new(vec![
            MediaStream {
                id: 10,
                name: "".into(),
                app_name: "Spotify".into(),
                binary: "spotify".into(),
                muted: false,
                channel_volumes: vec![ducked, ducked],
            },
            // Reused ID 11 belongs to a different app!
            MediaStream {
                id: 11,
                name: "".into(),
                app_name: "Discord".into(),
                binary: "discord".into(),
                muted: false,
                channel_volumes: vec![ducked, ducked],
            },
        ]);

        // Transient list failure MUST keep duck-restore.json.
        mixer.fail_list.store(true, Ordering::SeqCst);
        assert_eq!(recover_ducking(tmp.path(), &mixer), 0);
        assert!(tmp.path().join(DUCK_RESTORE_FILENAME).exists());
        mixer.fail_list.store(false, Ordering::SeqCst);

        // Transient set failure MUST keep unresolved stream 10 in duck-restore.json.
        mixer.fail_set.store(true, Ordering::SeqCst);
        assert_eq!(recover_ducking(tmp.path(), &mixer), 0);
        assert!(tmp.path().join(DUCK_RESTORE_FILENAME).exists());
        mixer.fail_set.store(false, Ordering::SeqCst);

        // Now recovery succeeds for Spotify (id 10) and ignores Discord (reused id 11).
        assert_eq!(recover_ducking(tmp.path(), &mixer), 1);
        assert_eq!(mixer.volume_of(10), vec![65_536, 65_536]);
        assert_eq!(mixer.volume_of(11), vec![ducked, ducked]);
        assert!(!tmp.path().join(DUCK_RESTORE_FILENAME).exists());
    }
}
