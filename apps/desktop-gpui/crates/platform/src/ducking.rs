//! dB-space smootherstep media ducking with manual-override detection and
//! crash recovery (`duck-restore.json`).
//!
//! When recording starts (opt-in via `duckMediaDuringRecording`), active
//! non-Starling media streams are attenuated by `-15 dB` (configurable) in
//! decibel space along a Ken Perlin smootherstep S-curve
//! (`6t^5 - 15t^4 + 10t^3`), ramping down in ~0.3 s and back up in ~1.2 s.
//!
//! If the user adjusts a stream's volume manually mid-dictation, Starling
//! stops modifying that stream so the user's change always wins. Original
//! volumes are persisted atomically to `<data_dir>/duck-restore.json` so a
//! daemon crash recovers media volumes cleanly on the next startup.
//!
//! On platforms or environments without PipeWire/PulseAudio (`pactl`), all
//! operations degrade cleanly to no-ops.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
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
const RESTORE_FORMAT_VERSION: u32 = 1;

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

/// Scales a raw PulseAudio channel volume by `attenuation_db` in dB space.
#[inline]
pub fn scale_pa_volume(original: u32, attenuation_db: f64) -> u32 {
    let scaled = (original as f64 * db_to_linear(attenuation_db)).round();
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

/// Linux PipeWire/PulseAudio mixer backed by `pactl -f json list sink-inputs`
/// and `pactl set-sink-input-volume`.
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
        let available = std::process::Command::new("pactl")
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        Self { available }
    }
}

#[cfg(target_os = "linux")]
impl AudioMixer for PactlMixer {
    fn list_streams(&self) -> Result<Vec<MediaStream>, String> {
        if !self.available {
            return Ok(Vec::new());
        }
        let out = std::process::Command::new("pactl")
            .args(["-f", "json", "list", "sink-inputs"])
            .stderr(std::process::Stdio::null())
            .output()
            .map_err(|e| format!("failed to run pactl: {e}"))?;
        if !out.status.success() {
            return Err("pactl list sink-inputs exited non-zero".to_string());
        }
        parse_pactl_sink_inputs(&out.stdout)
    }

    fn set_stream_volume(&self, id: u32, channel_volumes: &[u32]) -> Result<(), String> {
        if !self.available || channel_volumes.is_empty() {
            return Ok(());
        }
        let mut cmd = std::process::Command::new("pactl");
        cmd.arg("set-sink-input-volume").arg(id.to_string());
        for &v in channel_volumes {
            cmd.arg(v.to_string());
        }
        let status = cmd
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map_err(|e| format!("failed to run pactl set-sink-input-volume: {e}"))?;
        if !status.success() {
            return Err(format!("pactl set-sink-input-volume failed for stream {id}"));
        }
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

fn save_restore_state(data_dir: &Path, state: &DuckRestoreState) -> Result<(), String> {
    if state.streams.is_empty() {
        let _ = std::fs::remove_file(restore_path(data_dir));
        return Ok(());
    }
    std::fs::create_dir_all(data_dir)
        .map_err(|e| format!("failed to create {}: {e}", data_dir.display()))?;
    let path = restore_path(data_dir);
    let tmp = data_dir.join(format!(
        "{DUCK_RESTORE_FILENAME}.{}.tmp",
        std::process::id()
    ));
    let bytes = serde_json::to_vec_pretty(state)
        .map_err(|e| format!("failed to serialize duck restore state: {e}"))?;
    let write_res = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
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
/// Only restores streams whose current volume still matches the last ducked
/// volume written by Starling (so manual user adjustments are preserved).
/// Removes `duck-restore.json` once processed. Returns the number of streams restored.
pub fn recover_ducking(data_dir: &Path, mixer: &dyn AudioMixer) -> usize {
    let path = restore_path(data_dir);
    let Ok(bytes) = std::fs::read(&path) else {
        return 0;
    };
    let parsed: DuckRestoreState = match serde_json::from_slice::<DuckRestoreState>(&bytes) {
        Ok(s) if s.version == RESTORE_FORMAT_VERSION => s,
        _ => {
            let _ = std::fs::remove_file(&path);
            return 0;
        }
    };
    let mut restored = 0usize;
    if mixer.is_available() {
        if let Ok(live) = mixer.list_streams() {
            for entry in &parsed.streams {
                if let Some(stream) = live.iter().find(|s| s.id == entry.id) {
                    if volumes_close(
                        &stream.channel_volumes,
                        &entry.last_written_volumes,
                        USER_CHANGE_TOLERANCE,
                    ) {
                        if mixer
                            .set_stream_volume(entry.id, &entry.original_volumes)
                            .is_ok()
                        {
                            restored += 1;
                        }
                    }
                }
            }
        }
    }
    let _ = std::fs::remove_file(&path);
    restored
}

struct TrackedStream {
    id: u32,
    name: String,
    original_volumes: Vec<u32>,
    last_written_volumes: Vec<u32>,
    user_adjusted: bool,
    gone: bool,
}

impl TrackedStream {
    fn to_persisted(&self) -> Option<PersistedDuckStream> {
        if self.user_adjusted || self.gone {
            return None;
        }
        Some(PersistedDuckStream {
            id: self.id,
            name: self.name.clone(),
            original_volumes: self.original_volumes.clone(),
            last_written_volumes: self.last_written_volumes.clone(),
        })
    }
}

struct DuckShared {
    streams: Vec<TrackedStream>,
    current_db: f64,
}

/// Active media ducking session. Restores streams smoothly on [`MediaDuckSession::restore`]
/// or drop.
pub struct MediaDuckSession {
    data_dir: PathBuf,
    mixer: Arc<dyn AudioMixer>,
    shared: Arc<Mutex<DuckShared>>,
    stop_ramp: Arc<AtomicBool>,
    ramp_thread: Option<JoinHandle<()>>,
    down_duration: Duration,
    up_duration: Duration,
    restored: bool,
}

impl MediaDuckSession {
    /// Starts ducking all unmuted non-Starling media streams with default
    /// `0.3 s` down / `1.2 s` up smootherstep curves.
    pub fn begin(data_dir: &Path, mixer: Arc<dyn AudioMixer>, attenuation_db: f32) -> Self {
        Self::begin_with_durations(
            data_dir,
            mixer,
            attenuation_db,
            DUCK_DOWN_DURATION,
            DUCK_UP_DURATION,
        )
    }

    /// Starts ducking with custom ramp durations (useful for fast deterministic tests).
    pub fn begin_with_durations(
        data_dir: &Path,
        mixer: Arc<dyn AudioMixer>,
        attenuation_db: f32,
        down_duration: Duration,
        up_duration: Duration,
    ) -> Self {
        let target_db = if attenuation_db.is_finite() {
            (attenuation_db as f64).min(0.0)
        } else {
            DEFAULT_DUCK_DB as f64
        };
        let mut tracked = Vec::new();
        if target_db < -0.05 && mixer.is_available() {
            if let Ok(live) = mixer.list_streams() {
                for s in live {
                    if !s.muted && !s.is_starling() && !s.channel_volumes.is_empty() {
                        tracked.push(TrackedStream {
                            id: s.id,
                            name: if s.app_name.is_empty() {
                                s.name
                            } else {
                                s.app_name
                            },
                            last_written_volumes: s.channel_volumes.clone(),
                            original_volumes: s.channel_volumes,
                            user_adjusted: false,
                            gone: false,
                        });
                    }
                }
            }
        }

        let shared = Arc::new(Mutex::new(DuckShared {
            streams: tracked,
            current_db: 0.0,
        }));
        let stop_ramp = Arc::new(AtomicBool::new(false));
        let has_streams = !shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .streams
            .is_empty();

        let ramp_thread = if has_streams {
            persist_snapshot(data_dir, &shared);
            let data_dir_t = data_dir.to_path_buf();
            let mixer_t = mixer.clone();
            let shared_t = shared.clone();
            let stop_t = stop_ramp.clone();
            std::thread::Builder::new()
                .name("starling-media-duck-down".into())
                .spawn(move || {
                    ramp_volumes(
                        &data_dir_t,
                        mixer_t.as_ref(),
                        &shared_t,
                        0.0,
                        target_db,
                        down_duration,
                        Some(&stop_t),
                    );
                })
                .ok()
        } else {
            None
        };

        Self {
            data_dir: data_dir.to_path_buf(),
            mixer,
            shared,
            stop_ramp,
            ramp_thread,
            down_duration,
            up_duration,
            restored: false,
        }
    }

    /// Returns the number of streams initially captured for ducking.
    pub fn tracked_stream_count(&self) -> usize {
        self.shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .streams
            .len()
    }

    /// Ramps surviving non-user-adjusted streams smoothly back up to their
    /// original volumes and removes `duck-restore.json`.
    pub fn restore(mut self) {
        self.restore_inner();
    }

    fn restore_inner(&mut self) {
        if self.restored {
            return;
        }
        self.restored = true;
        self.stop_ramp.store(true, Ordering::SeqCst);
        if let Some(t) = self.ramp_thread.take() {
            let _ = t.join();
        }
        let (start_db, has_active) = {
            let guard = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            let active = guard.streams.iter().any(|s| !s.user_adjusted && !s.gone);
            (guard.current_db, active)
        };
        if has_active && start_db < -0.05 {
            ramp_volumes(
                &self.data_dir,
                self.mixer.as_ref(),
                &self.shared,
                start_db,
                0.0,
                self.up_duration,
                None,
            );
        }
        let _ = self.down_duration;
        let _ = std::fs::remove_file(restore_path(&self.data_dir));
    }
}

impl Drop for MediaDuckSession {
    fn drop(&mut self) {
        self.restore_inner();
    }
}

fn persist_snapshot(data_dir: &Path, shared: &Mutex<DuckShared>) {
    let streams: Vec<PersistedDuckStream> = shared
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .streams
        .iter()
        .filter_map(TrackedStream::to_persisted)
        .collect();
    let state = DuckRestoreState {
        version: RESTORE_FORMAT_VERSION,
        streams,
    };
    if let Err(err) = save_restore_state(data_dir, &state) {
        log::warn!("media ducking crash-recovery persist failed: {err}");
    }
}

fn ramp_volumes(
    data_dir: &Path,
    mixer: &dyn AudioMixer,
    shared: &Mutex<DuckShared>,
    from_db: f64,
    to_db: f64,
    duration: Duration,
    cancel: Option<&AtomicBool>,
) {
    let total_steps = if duration.is_zero() {
        1usize
    } else {
        ((duration.as_secs_f64() / RAMP_STEP_INTERVAL.as_secs_f64()).ceil() as usize).max(1)
    };
    let started = Instant::now();
    for step in 1..=total_steps {
        if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
            break;
        }
        let t = if step == total_steps {
            1.0
        } else {
            (step as f64) / (total_steps as f64)
        };
        let eased = smootherstep(t);
        let db = from_db + (to_db - from_db) * eased;

        // Read live volumes to detect manual user overrides mid-dictation.
        let Ok(live) = mixer.list_streams() else {
            break;
        };

        let mut dirty = false;
        let mut updates: Vec<(u32, Vec<u32>)> = Vec::new();
        {
            let mut guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
            for s in &mut guard.streams {
                if s.user_adjusted || s.gone {
                    continue;
                }
                let Some(cur) = live.iter().find(|l| l.id == s.id) else {
                    s.gone = true;
                    dirty = true;
                    continue;
                };
                if !volumes_close(
                    &cur.channel_volumes,
                    &s.last_written_volumes,
                    USER_CHANGE_TOLERANCE,
                ) {
                    s.user_adjusted = true;
                    dirty = true;
                    continue;
                }
                let next_vols: Vec<u32> = s
                    .original_volumes
                    .iter()
                    .map(|&v| scale_pa_volume(v, db))
                    .collect();
                if next_vols != s.last_written_volumes {
                    updates.push((s.id, next_vols));
                }
            }
            guard.current_db = db;
        }

        for (id, vols) in updates {
            if mixer.set_stream_volume(id, &vols).is_ok() {
                let mut guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(s) = guard.streams.iter_mut().find(|x| x.id == id) {
                    s.last_written_volumes = vols;
                    dirty = true;
                }
            }
        }
        if dirty {
            persist_snapshot(data_dir, shared);
        }

        if step < total_steps && !duration.is_zero() {
            let target_at = Duration::from_secs_f64(duration.as_secs_f64() * t);
            let elapsed = started.elapsed();
            if let Some(rem) = target_at.checked_sub(elapsed) {
                std::thread::sleep(rem);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct FakeMixer {
        streams: Mutex<HashMap<u32, MediaStream>>,
    }

    impl FakeMixer {
        fn new(initial: Vec<MediaStream>) -> Self {
            let map = initial.into_iter().map(|s| (s.id, s)).collect();
            Self {
                streams: Mutex::new(map),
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
            Ok(self.streams.lock().unwrap().values().cloned().collect())
        }

        fn set_stream_volume(&self, id: u32, channel_volumes: &[u32]) -> Result<(), String> {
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
    fn smootherstep_and_db_math_match_spec() {
        assert_eq!(smootherstep(-1.0), 0.0);
        assert_eq!(smootherstep(0.0), 0.0);
        assert!((smootherstep(0.5) - 0.5).abs() < 1e-12);
        assert_eq!(smootherstep(1.0), 1.0);
        assert_eq!(smootherstep(2.0), 1.0);
        // Monotonic and S-shaped (gentle near endpoints, steeper in middle).
        assert!(smootherstep(0.1) < 0.02);
        assert!(smootherstep(0.9) > 0.98);

        let minus_15 = scale_pa_volume(PA_VOLUME_NORM, -15.0);
        // -15 dB ≈ 0.1778 * 65536 ≈ 11654.
        assert!((minus_15 as i32 - 11_654).abs() <= 2, "got {minus_15}");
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
    fn duck_respects_user_override_and_skips_starling_and_muted() {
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

        let session = MediaDuckSession::begin_with_durations(
            tmp.path(),
            mixer.clone(),
            -15.0,
            Duration::from_millis(60),
            Duration::from_millis(60),
        );
        assert_eq!(session.tracked_stream_count(), 2);
        // Wait for ramp-down to complete.
        std::thread::sleep(Duration::from_millis(120));
        let ducked_expected = scale_pa_volume(65_536, -15.0);
        assert_eq!(mixer.volume_of(1), vec![ducked_expected, ducked_expected]);
        assert_eq!(mixer.volume_of(2), vec![ducked_expected, ducked_expected]);
        assert_eq!(mixer.volume_of(3), vec![65_536], "Starling stream untouched");
        assert_eq!(mixer.volume_of(4), vec![50_000], "muted stream untouched");
        assert!(tmp.path().join(DUCK_RESTORE_FILENAME).exists());

        // User manually boosts stream 2 mid-dictation.
        mixer.user_set_volume(2, vec![45_000, 45_000]);
        session.restore();

        assert_eq!(mixer.volume_of(1), vec![65_536, 65_536], "stream 1 restored");
        assert_eq!(
            mixer.volume_of(2),
            vec![45_000, 45_000],
            "user-adjusted stream 2 must NOT be overwritten"
        );
        assert!(!tmp.path().join(DUCK_RESTORE_FILENAME).exists());
    }

    #[test]
    fn crash_recovery_restores_ducked_stream_and_preserves_user_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let ducked = scale_pa_volume(65_536, -15.0);
        let state = DuckRestoreState {
            version: RESTORE_FORMAT_VERSION,
            streams: vec![
                PersistedDuckStream {
                    id: 10,
                    name: "Spotify".into(),
                    original_volumes: vec![65_536, 65_536],
                    last_written_volumes: vec![ducked, ducked],
                },
                PersistedDuckStream {
                    id: 11,
                    name: "VLC".into(),
                    original_volumes: vec![65_536, 65_536],
                    last_written_volumes: vec![ducked, ducked],
                },
            ],
        };
        save_restore_state(tmp.path(), &state).unwrap();

        let mixer = FakeMixer::new(vec![
            MediaStream {
                id: 10,
                name: "".into(),
                app_name: "Spotify".into(),
                binary: "spotify".into(),
                muted: false,
                channel_volumes: vec![ducked, ducked],
            },
            MediaStream {
                id: 11,
                name: "".into(),
                app_name: "VLC".into(),
                binary: "vlc".into(),
                muted: false,
                channel_volumes: vec![40_000, 40_000],
            },
        ]);

        let count = recover_ducking(tmp.path(), &mixer);
        assert_eq!(count, 1);
        assert_eq!(mixer.volume_of(10), vec![65_536, 65_536]);
        assert_eq!(mixer.volume_of(11), vec![40_000, 40_000]);
        assert!(!tmp.path().join(DUCK_RESTORE_FILENAME).exists());
    }
}
