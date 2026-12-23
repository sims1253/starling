//! `starlingd` — the lightweight always-on resident daemon (0 MB Electron).
//!
//! Coordinates:
//! - Versioned (`v = 1`) authenticated local IPC with graceful oversized-frame errors
//! - Exclusive Unix flock guard + bounded connection threads joined on shutdown
//! - Global hotkeys (`starling-platform`) with Win32 message pumping on Windows
//! - Single-take lifecycle retained through Listening -> Processing -> Delivering -> Idle
//! - Real `cpal` 16 kHz capture + crash-safe fsynced audio journaling + fault polling
//! - Pure-Rust Silero VAD v5 (advisory — manual hold/toggle always works)
//! - Non-blocking live chunked preview worker (`try_acquire_loaded`, coalesced single slot)
//! - Demand-loaded pure-Rust `starling-engine` (`Cohere2` on `cubecl` + SIMD CPU)
//! - 3-tier non-destructive cleanup (`Raw` / `Polish` / `Enhanced` with timeout fallback)
//! - Post-delivery unlocked FLAC compression (`store_v2`) + explicit cancel disposal
//! - Focus-safe text delivery (`starling-insertion`) + clipboard restore + `LastDictation`
//! - Dynamic `starling-pill` projection with terminal auto-dismiss & live theme updates

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use starling_dictation::engine::download::DownloadError;
use starling_dictation::engine::process_rss;
use starling_dictation::microphone::{list_input_choices, InputProblem};
use starling_engine::vad::VadConfig;
use starling_engine::CancelToken;
use starling_insertion::paste::ClipboardAccess;
use starling_insertion::Inserter;
use starling_pill::{
    create_surface, split_preview_tail, PillPhase, PillRenderer, PillState, PillSurface,
    PillSurfaceConfig, PillThemeMode,
};
use starling_platform::autostart;
use starling_platform::tray::{Tray, TrayAction};
use starling_platform::{
    default_announcer, default_mixer, evaluate, gather, recover_ducking, Activation,
    ActivationConfig, Announcement, AnnouncementPriority, AnnouncementSink, AudioMixer,
    BindingAction, BindingSet, CheckLine, DeliveryCoordinator, DuckController, Effect,
    DesktopShortcut, GlobalHotkeyListener, ListenerEvent, NativeAnnouncer, Shortcut, ShortcutFacts, SystemClipboard, ThrottledAnnouncer, Verdict,
};
use starling_processing::CancelToken as ProcessingCancelToken;
use starling_runtime_host::auth::default_policy;
use starling_runtime_host::platform::{self, Probe, TransportConn, TransportListener};

use crate::capture::{to_16k_mono, ActiveCapture, CaptureFactory, CpalCaptureFactory};
use crate::cleanup::{run_cleanup, CleanupConfig};
use crate::download::{download, total_bytes};
use crate::engine_worker::{
    compute_stable_words, AsrLoader, EngineWorker, DEFAULT_IDLE_EVICT_AFTER,
};
use crate::models::{
    builtin_catalog, count_installed_asr_models, default_data_dir, find_catalog_entry, list_model_dtos,
    register_local_model, remove_model, resolve_model_path, BackendPreference, EngineModelEntry,
    ResidentConfigFile, MODEL_SILERO_VAD,
};
use crate::protocol::{
    read_frame, write_frame, CheckLineDto, CleanupTier, DaemonPhase, DaemonStatus, DictationMode,
    DictionaryEntryDto, InputDeviceDto, ModelInstallDto, ResidentCommand, ResidentEvent, ResidentReply,
    ResidentRequest, ResidentResponse, StagedTarget, SystemCheckDto, PROTOCOL_VERSION,
};
use crate::schema::export_contract_schema;
use crate::store::ResidentStore;
use crate::vad::VadTracker;

const POLL_INTERVAL: Duration = Duration::from_millis(50);
const CAPTURE_TICK_INTERVAL: Duration = Duration::from_millis(80);
const LIVE_PREVIEW_INTERVAL: Duration = Duration::from_millis(900);
const LIVE_PREVIEW_MIN_SAMPLES: usize = 16_000; // 1.0 s
const LIVE_PREVIEW_WINDOW_SAMPLES: usize = 16_000 * 12; // cap preview window at 12 s
const DOWNLOAD_EVENT_INTERVAL: Duration = Duration::from_millis(250);
const HOTKEY_REBIND_TIMEOUT: Duration = Duration::from_secs(3);
const IDLE_EVICT_SWEEP_INTERVAL: Duration = Duration::from_millis(250);
const SUBSCRIBER_QUEUE: usize = 64;
const SUBSCRIBER_TELEMETRY_RESERVE: usize = 16;
const MAX_CONNECTIONS: usize = 32;
static NEXT_SUBSCRIBER_ID: AtomicU64 = AtomicU64::new(1);
const MAX_DICTIONARY_ENTRIES: usize = 500;
const MAX_DICTIONARY_FIELD_LEN: usize = 128;
/// Digital silence this long into a take means the microphone is muted or blocked.
const SILENCE_WARNING_SAMPLES: usize = 16_000 * 2;
const UPKEEP_INTERVAL: Duration = Duration::from_secs(60 * 60);
const PILL_DELIVERED_TTL: Duration = Duration::from_millis(1800);
const PILL_FAILED_TTL: Duration = Duration::from_millis(3200);
const PILL_PREVIEW_TTL: Duration = Duration::from_secs(2);
const PILL_ANIM_FRAME_INTERVAL: Duration = Duration::from_millis(33);
const PILL_IDLE_POLL_INTERVAL: Duration = Duration::from_millis(80);

enum PillMessage {
    /// Replace full pill state (phase transitions, preview pill, or hide).
    SetState {
        state: PillState,
        dismiss_after: Option<Duration>,
    },
    /// Incremental audio level & elapsed update during recording; preserves
    /// live preview text, theme, and monotonic animation clock.
    AudioLevels {
        levels: Vec<f32>,
        elapsed_ms: u64,
        detail: Option<String>,
    },
    /// Incremental streaming preview text during recording; preserves
    /// waveform, elapsed time, detail, theme, and monotonic animation clock.
    PreviewText {
        stable_preview: String,
        live_preview: String,
    },
    /// Live theme update while the pill is visible.
    SetTheme(PillThemeMode),
}

struct ActivePill {
    state: PillState,
    started: Instant,
    dismiss_at: Option<Instant>,
    dirty: bool,
}

/// Default resident control socket path (0700 per-user runtime dir on Unix;
/// per-user/stem pipe name on Windows to avoid multi-user collisions).
pub fn default_socket_path() -> PathBuf {
    let dir = platform::default_runtime_dir();
    #[cfg(unix)]
    {
        dir.join("starling-resident.sock")
    }
    #[cfg(windows)]
    {
        let user = std::env::var("USERNAME")
            .unwrap_or_else(|_| "user".to_string())
            .to_ascii_lowercase();
        let stem = platform::endpoint_stem(Path::new(&format!("resident:{user}")));
        PathBuf::from(format!(r"\\.\pipe\{stem}"))
    }
}

/// Optional factory for injectable clipboards (used in deterministic tests).
pub type ClipboardFactory = Arc<dyn Fn() -> Box<dyn ClipboardAccess> + Send + Sync>;

#[derive(Clone)]
pub struct DaemonConfig {
    pub socket_path: PathBuf,
    pub data_dir: PathBuf,
    /// `Some` explicitly overrides persisted `config.json`; `None` preserves it.
    pub enable_pill: Option<bool>,
    /// `Some` explicitly overrides persisted `config.json`; `None` preserves it.
    pub theme: Option<PillThemeMode>,
    pub click_through: bool,
    pub screen_share_excluded: bool,
    /// `Some` explicitly overrides persisted `config.json`; `None` preserves it.
    pub mode: Option<DictationMode>,
    pub allow_unverified: bool,
    /// Allow IPC/pill lifecycle preview transitions without real audio capture
    /// or inference engine (deterministic headless UI/CI testing).
    pub preview_lifecycle: bool,
    /// `Some` explicitly overrides persisted `config.json`; `None` preserves it.
    pub hotkey: Option<String>,
    pub enable_hotkeys: bool,
    /// Show the notification-area icon.
    pub enable_tray: bool,
    pub idle_evict_after: Duration,
    pub cleanup: CleanupConfig,
    /// Optional injected collaborators for tests (default to real production implementations).
    pub capture_factory: Option<Arc<dyn CaptureFactory>>,
    pub asr_loader: Option<Arc<dyn AsrLoader>>,
    pub inserter: Option<Arc<Inserter>>,
    pub clipboard_factory: Option<ClipboardFactory>,
    pub vad_override: Option<Arc<Mutex<Option<Box<dyn starling_engine::VadProvider>>>>>,
    pub audio_mixer: Option<Arc<dyn AudioMixer>>,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            socket_path: default_socket_path(),
            data_dir: default_data_dir(),
            enable_pill: None,
            theme: None,
            click_through: true,
            screen_share_excluded: true,
            mode: None,
            allow_unverified: false,
            preview_lifecycle: false,
            hotkey: None,
            enable_hotkeys: true,
            enable_tray: true,
            idle_evict_after: DEFAULT_IDLE_EVICT_AFTER,
            cleanup: CleanupConfig::default(),
            capture_factory: None,
            asr_loader: None,
            inserter: None,
            clipboard_factory: None,
            vad_override: None,
            audio_mixer: None,
        }
    }
}

struct ActiveTakeContext {
    take_id: u64,
    cancel: CancelToken,
    preview_cancel: CancelToken,
    processing_cancel: ProcessingCancelToken,
    stop_tx: mpsc::Sender<()>,
    worker: Option<JoinHandle<()>>,
}

/// A running or failed model download. Its `cancel` flag doubles as identity,
/// so a stopped worker cannot report over the download that replaced it.
struct Download {
    cancel: Arc<AtomicBool>,
    install: ModelInstallDto,
}

enum HotkeyChange {
    Bind(BindingSet),
    /// Open the desktop's own shortcut dialog.
    Configure,
}

/// Asks the hotkey thread, which owns the listener, to change the shortcut.
struct HotkeyRequest {
    change: HotkeyChange,
    done: mpsc::SyncSender<Result<(), String>>,
}

/// Work for the audio thread, off the delivery critical path.
enum AudioJob {
    /// A take was saved: export it when configured, then compress it.
    Finished(String),
    /// Audio became due for deletion.
    Upkeep,
    /// The daemon is exiting and no more takes will finish.
    Stop,
}

enum SubscriberMsg {
    Frame(ResidentResponse),
    PeerClosed,
}

struct Subscriber {
    id: u64,
    tx: mpsc::SyncSender<SubscriberMsg>,
    queued: Arc<AtomicUsize>,
    evicted: Arc<AtomicBool>,
}

struct SharedState {
    activation: Activation,
    phase: DaemonPhase,
    take_started_at: Option<Instant>,
    live_preview: String,
    stable_words: usize,
    active_app_id: Option<String>,
    active_window_title: Option<String>,
    pill_placement: String,
    pill_placement_reason: Option<String>,
    pill_enabled: bool,
    pill_theme: PillThemeMode,
    shortcut_backend: String,
    hotkey_error: Option<String>,
    /// The key as the desktop reports it, when the desktop owns it.
    desktop_hotkey: Option<String>,
    downloads: BTreeMap<&'static str, Download>,
    start_at_login: bool,
    toggle_command: String,
    a11y_backend: String,
    a11y_available: bool,
    allow_unverified: bool,
    preview_lifecycle: bool,
    audio_attached: bool,
    vad_backend: String,
    vad_speech_detected: bool,
    staged_target: Option<StagedTarget>,
    last_transcript: Option<String>,
    last_capture_id: Option<String>,
    config: ResidentConfigFile,
    active_ctx: Option<ActiveTakeContext>,
    finished_workers: Vec<JoinHandle<()>>,
    subscribers: Vec<Subscriber>,
}

impl SharedState {
    fn status_snapshot(
        &self,
        last_dictation_available: bool,
        engine: &EngineWorker,
        models_available: usize,
    ) -> DaemonStatus {
        let elapsed_ms = self
            .take_started_at
            .map(|t| t.elapsed().as_millis() as u64)
            .unwrap_or(0);
        let eng = engine.status();
        DaemonStatus {
            protocol_version: PROTOCOL_VERSION,
            pid: std::process::id(),
            phase: self.phase,
            active_take: self.activation.active_take().or_else(|| {
                self.active_ctx.as_ref().map(|c| c.take_id)
            }),
            elapsed_ms,
            mode: self.config.mode,
            last_dictation_available,
            live_preview: self.live_preview.clone(),
            stable_words: self.stable_words,
            active_app_id: self.active_app_id.clone(),
            active_window_title: self.active_window_title.clone(),
            pill_placement: self.pill_placement.clone(),
            pill_placement_reason: self.pill_placement_reason.clone(),
            pill_enabled: self.pill_enabled,
            pill_theme: theme_to_str(self.pill_theme).to_string(),
            shortcut_backend: self.shortcut_backend.clone(),
            hotkey: self
                .desktop_hotkey
                .clone()
                .unwrap_or_else(|| self.config.hotkey.clone()),
            hotkey_error: self.hotkey_error.clone(),
            input_device: self.config.input_device.clone(),
            audio_export_dir: self
                .config
                .audio_export_dir
                .as_ref()
                .map(|p| p.display().to_string()),
            language: self.config.language.clone(),
            audio_retention_days: self.config.audio_retention_days,
            start_at_login: self.start_at_login,
            toggle_command: self.toggle_command.clone(),
            a11y_backend: self.a11y_backend.clone(),
            a11y_available: self.a11y_available,
            allow_unverified: self.allow_unverified,
            audio_attached: self.audio_attached,
            active_model_id: self.config.active_model_id.clone(),
            model_loaded: eng.loaded,
            backend_preference: self.config.backend.as_str().to_string(),
            engine_backend: eng.backend,
            engine_device: eng.device,
            vad_backend: self.vad_backend.clone(),
            vad_speech_detected: self.vad_speech_detected,
            cleanup_tier: self.config.cleanup_tier,
            staged_target: self.staged_target,
            last_transcript: self.last_transcript.clone(),
            models_available,
            resident_rss_bytes: process_rss(std::process::id()),
        }
    }

    fn broadcast(&mut self, event: ResidentEvent) {
        let is_telemetry = matches!(event, ResidentEvent::AudioLevel { .. });
        let frame = ResidentResponse::event(event);
        // Drop droppable AudioLevel telemetry early so semantic events
        // (FinalTranscript, DeliveryResult, StateChanged) keep queue headroom.
        self.subscribers.retain(|sub| {
            if is_telemetry
                && sub.queued.load(Ordering::Relaxed)
                    >= SUBSCRIBER_QUEUE.saturating_sub(SUBSCRIBER_TELEMETRY_RESERVE)
            {
                return true;
            }
            match sub.tx.try_send(SubscriberMsg::Frame(frame.clone())) {
                Ok(()) => {
                    sub.queued.fetch_add(1, Ordering::Relaxed);
                    true
                }
                Err(mpsc::TrySendError::Full(_)) => {
                    log::warn!("dropping slow IPC subscriber (queue full)");
                    sub.evicted.store(true, Ordering::Release);
                    false
                }
                Err(mpsc::TrySendError::Disconnected(_)) => false,
            }
        });
    }

    /// Reports one model's install state to every client.
    fn broadcast_install(&mut self, engine: &EngineWorker, id: &str, install: ModelInstallDto) {
        let eng = engine.status();
        let active = self.config.active_model_id.as_deref() == Some(id);
        self.broadcast(ResidentEvent::ModelStatus {
            model_id: id.to_string(),
            install,
            active,
            loaded: eng.loaded && eng.model_id.as_deref() == Some(id),
            backend: eng.backend,
            device: eng.device,
        });
    }

    fn reap_finished_workers(&mut self) {
        let done: Vec<JoinHandle<()>> = {
            let mut remaining = Vec::new();
            let mut finished = Vec::new();
            for h in self.finished_workers.drain(..) {
                if h.is_finished() {
                    finished.push(h);
                } else {
                    remaining.push(h);
                }
            }
            self.finished_workers = remaining;
            finished
        };
        for h in done {
            let _ = h.join();
        }
    }
}

/// Shared runtime services passed across IPC connections, hotkeys, and take workers.
struct DaemonDeps {
    data_dir: PathBuf,
    models_dir: PathBuf,
    shared: Arc<Mutex<SharedState>>,
    delivery: Arc<DeliveryCoordinator>,
    announcer: Arc<ThrottledAnnouncer<NativeAnnouncer>>,
    engine: Arc<EngineWorker>,
    store: Arc<ResidentStore>,
    capture_factory: Arc<dyn CaptureFactory>,
    clipboard_factory: ClipboardFactory,
    cleanup_cfg: CleanupConfig,
    vad_override: Option<Arc<Mutex<Option<Box<dyn starling_engine::VadProvider>>>>>,
    duck: Arc<DuckController>,
    pill_tx: Option<mpsc::Sender<PillMessage>>,
    placement_note: Option<String>,
    allow_unverified: bool,
    click_through: bool,
    screen_share_excluded: bool,
    shutdown: Arc<AtomicBool>,
    audio_tx: mpsc::Sender<AudioJob>,
    /// The command that starts this daemon again with the same endpoint and data.
    own_command: Vec<String>,
    /// `None` when global shortcuts are disabled for this process.
    hotkey_tx: Option<mpsc::Sender<HotkeyRequest>>,
    /// Serializes clone -> save -> commit updates to `config.json`.
    config_mu: Mutex<()>,
}

impl DaemonDeps {
    fn models_available(&self) -> usize {
        let config = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .config
            .clone();
        count_installed_asr_models(&self.models_dir, &config)
    }

    fn status(&self) -> DaemonStatus {
        let last_avail = self.delivery.last_dictation.peek().is_some();
        let models_count = self.models_available();
        self.shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .status_snapshot(last_avail, &self.engine, models_count)
    }

    fn models_reply(&self) -> ResidentReply {
        let eng = self.engine.status();
        let (config, active_model_id, downloads) = {
            let state = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            let downloads: BTreeMap<_, _> = state
                .downloads
                .iter()
                .map(|(id, d)| (*id, d.install.clone()))
                .collect();
            (state.config.clone(), state.config.active_model_id.clone(), downloads)
        };
        let mut models = list_model_dtos(&self.models_dir, &config, eng.model_id.as_deref());
        for model in &mut models {
            if model.install == ModelInstallDto::NotInstalled {
                if let Some(install) = downloads.get(model.id.as_str()) {
                    model.install = install.clone();
                }
            }
        }
        ResidentReply::Models {
            models,
            active_model_id,
            active_backend: eng.backend,
            active_device: eng.device,
            model_loaded: eng.loaded,
        }
    }

    fn resolve_active_model(&self) -> Result<(String, PathBuf, BackendPreference), String> {
        let (model_id, backend_pref, config) = {
            let state = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            (
                state.config.active_model_id.clone(),
                state.config.backend.clone(),
                state.config.clone(),
            )
        };
        let id = model_id.ok_or_else(|| {
            "no ASR model selected; select cohere2-nano or cohere2-2b first".to_string()
        })?;
        let entry = find_catalog_entry(&id)
            .ok_or_else(|| format!("selected model {id:?} is not in the catalog"))?;
        let path = resolve_model_path(&entry, &self.models_dir, &config).ok_or_else(|| {
            format!(
                "model {id} is not installed; download it in Starling under Models"
            )
        })?;
        Ok((id, path, backend_pref))
    }

    fn build_vad(&self) -> VadTracker {
        if let Some(ov) = &self.vad_override {
            if let Some(provider) = ov.lock().unwrap_or_else(PoisonError::into_inner).take() {
                return VadTracker::with_provider(provider, "silero-vad-v5");
            }
        }
        let config = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .config
            .clone();
        if let Some(entry) = find_catalog_entry(MODEL_SILERO_VAD) {
            if let Some(path) = resolve_model_path(&entry, &self.models_dir, &config) {
                if let Ok(tracker) = VadTracker::from_weights_file(&path, VadConfig::default()) {
                    return tracker;
                }
            }
        }
        VadTracker::energy_fallback()
    }

    fn send_pill(&self, mut state: PillState) {
        let (enabled, theme) = {
            let st = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            (st.pill_enabled, st.pill_theme)
        };
        state.theme = theme;
        if let Some(tx) = &self.pill_tx {
            if enabled || !state.phase.is_visible() {
                let _ = tx.send(PillMessage::SetState {
                    state,
                    dismiss_after: None,
                });
            }
        }
    }

    fn send_pill_audio_levels(&self, levels: Vec<f32>, elapsed_ms: u64, detail: Option<String>) {
        let enabled = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pill_enabled;
        if enabled {
            if let Some(tx) = &self.pill_tx {
                let _ = tx.send(PillMessage::AudioLevels {
                    levels,
                    elapsed_ms,
                    detail,
                });
            }
        }
    }

    fn send_pill_preview_text(&self, stable_preview: String, live_preview: String) {
        let enabled = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pill_enabled;
        if enabled {
            if let Some(tx) = &self.pill_tx {
                let _ = tx.send(PillMessage::PreviewText {
                    stable_preview,
                    live_preview,
                });
            }
        }
    }

    fn set_pill_theme_live(&self, theme: PillThemeMode) {
        if let Some(tx) = &self.pill_tx {
            let _ = tx.send(PillMessage::SetTheme(theme));
        }
    }

    fn preview_pill(&self, theme: PillThemeMode, mode_badge: String) {
        if let Some(tx) = &self.pill_tx {
            let _ = tx.send(PillMessage::SetState {
                state: PillState {
                    phase: PillPhase::Listening,
                    mode_badge,
                    detail: Some("Floating pill preview".to_string()),
                    click_through: self.click_through,
                    screen_share_excluded: self.screen_share_excluded,
                    placement_note: self.placement_note.clone(),
                    theme,
                    ..Default::default()
                },
                dismiss_after: Some(PILL_PREVIEW_TTL),
            });
        }
    }

    fn hide_pill(&self) {
        let theme = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pill_theme;
        if let Some(tx) = &self.pill_tx {
            let _ = tx.send(PillMessage::SetState {
                state: PillState {
                    phase: PillPhase::Hidden,
                    theme,
                    ..Default::default()
                },
                dismiss_after: None,
            });
        }
    }
}

/// Exclusive Unix flock guard preventing two racing `starlingd` starts from
/// unlinking each other's live socket. Released automatically by the OS on crash.
#[cfg(unix)]
#[allow(dead_code)]
struct SocketLock(std::fs::File);

#[cfg(unix)]
impl SocketLock {
    fn acquire(socket_path: &Path) -> Result<Self, String> {
        use std::os::unix::io::AsRawFd;
        let lock_path = socket_path.with_extension("lock");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| format!("failed to open lockfile {}: {e}", lock_path.display()))?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            return Err(format!(
                "another starlingd holds the lock at {}",
                lock_path.display()
            ));
        }
        Ok(Self(file))
    }
}

/// Running `starlingd` instance.
pub struct ResidentDaemon {
    socket_path: PathBuf,
    shutdown: Arc<AtomicBool>,
    threads: Mutex<Vec<JoinHandle<()>>>,
    cleaned_up: AtomicBool,
    deps: Arc<DaemonDeps>,
    #[cfg(unix)]
    _lock: Option<SocketLock>,
}

impl ResidentDaemon {
    pub fn start(config: DaemonConfig) -> Result<Self, String> {
        let socket_path = config.socket_path.clone();
        // On Windows, `\\.\pipe\<name>` has parent `\\.\pipe` which fails `DirBuilder::create`.
        #[cfg(unix)]
        if let Some(parent) = socket_path.parent() {
            platform::ensure_runtime_dir(parent)
                .map_err(|e| format!("failed to secure runtime dir {}: {e}", parent.display()))?;
        }
        std::fs::create_dir_all(&config.data_dir)
            .map_err(|e| format!("failed to create data dir {}: {e}", config.data_dir.display()))?;
        let models_dir = config.data_dir.join("models");
        std::fs::create_dir_all(&models_dir)
            .map_err(|e| format!("failed to create models dir {}: {e}", models_dir.display()))?;

        #[cfg(unix)]
        let lock = SocketLock::acquire(&socket_path)?;

        match platform::probe(&socket_path) {
            Probe::Live => {
                return Err(format!(
                    "starlingd is already running at {}",
                    socket_path.display()
                ));
            }
            Probe::Dead => {
                #[cfg(unix)]
                let _ = std::fs::remove_file(&socket_path);
            }
            Probe::Unknown(reason) => {
                return Err(format!(
                    "could not probe endpoint {}: {reason}",
                    socket_path.display()
                ));
            }
        }

        let listener = platform::listen(&socket_path)
            .map_err(|e| format!("failed to bind {}: {e}", socket_path.display()))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("failed to set non-blocking listener: {e}"))?;

        let mut persisted = ResidentConfigFile::load(&config.data_dir);
        if let Some(mode) = config.mode {
            persisted.mode = mode;
        }
        if let Some(enabled) = config.enable_pill {
            persisted.pill_enabled = enabled;
        }
        if let Some(theme) = config.theme {
            persisted.pill_theme = theme_to_str(theme).to_string();
        }
        if let Some(hotkey) = config.hotkey.clone() {
            persisted.hotkey = hotkey;
        }
        let pill_enabled = persisted.pill_enabled;
        let pill_theme = parse_theme(&persisted.pill_theme).unwrap_or(PillThemeMode::Dark);

        let store = Arc::new(ResidentStore::open(&config.data_dir)?);
        let engine = match &config.asr_loader {
            Some(loader) => Arc::new(EngineWorker::new(loader.clone(), config.idle_evict_after)),
            None => Arc::new(EngineWorker::new(
                Arc::new(crate::engine_worker::CubeclAsrLoader),
                config.idle_evict_after,
            )),
        };

        let (pill_tx, pill_rx) = mpsc::channel::<PillMessage>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let mut threads = Vec::new();

        // Keep the pill surface ready whenever `--no-pill` was not requested, so
        // enabling the setting later works immediately without restarting starlingd.
        let spawn_pill = config.enable_pill != Some(false);
        let (placement_name, placement_reason, placement_note) = if spawn_pill {
            let (placed_tx, placed_rx) = mpsc::sync_channel(1);
            let surf_cfg = PillSurfaceConfig {
                click_through: config.click_through,
                screen_share_excluded: config.screen_share_excluded,
                theme: pill_theme,
                ..Default::default()
            };
            let sd = shutdown.clone();
            let handle = std::thread::Builder::new()
                .name("starling-pill".into())
                .spawn(move || pill_loop(surf_cfg, placed_tx, pill_rx, sd))
                .map_err(|e| format!("failed to spawn pill thread: {e}"))?;
            threads.push(handle);
            let placement = placed_rx
                .recv_timeout(Duration::from_secs(3))
                .unwrap_or(starling_pill::PillPlacement::Headless);
            let note = placement.fallback_note();
            let (name, reason) = match placement {
                starling_pill::PillPlacement::AnchoredBottomCenter { backend } => (backend, None),
                starling_pill::PillPlacement::CompositorManaged { compositor, reason } => {
                    (format!("compositor-managed:{compositor}"), Some(reason))
                }
                starling_pill::PillPlacement::Headless => ("headless".to_string(), None),
            };
            (name, reason, note)
        } else {
            ("disabled".to_string(), None, None)
        };

        let announcer = Arc::new(default_announcer());
        let a11y_backend = announcer.inner().name().to_string();
        let a11y_available = announcer.inner().available();
        let inserter = config
            .inserter
            .clone()
            .unwrap_or_else(|| Arc::new(Inserter::for_this_session()));
        let delivery = Arc::new(DeliveryCoordinator::new(inserter));
        let capture_factory = config
            .capture_factory
            .clone()
            .unwrap_or_else(|| Arc::new(CpalCaptureFactory));
        let clipboard_factory = config
            .clipboard_factory
            .clone()
            .unwrap_or_else(|| Arc::new(|| Box::new(SystemClipboard::new())));
        let audio_mixer = config.audio_mixer.clone().unwrap_or_else(default_mixer);
        let recovered_streams = recover_ducking(&config.data_dir, audio_mixer.as_ref());
        if recovered_streams > 0 {
            log::info!("recovered volume on {recovered_streams} media stream(s) from duck-restore.json");
        }
        let duck = Arc::new(DuckController::new(config.data_dir.clone(), audio_mixer));

        let vad_backend = if config.vad_override.is_some() {
            "silero-vad-v5"
        } else if find_catalog_entry(MODEL_SILERO_VAD)
            .and_then(|e| resolve_model_path(&e, &models_dir, &persisted))
            .is_some()
        {
            "silero-vad-v5"
        } else {
            "energy-fallback"
        };

        let audio_attached = !config.preview_lifecycle || config.capture_factory.is_some();
        // The listener thread replaces this once it knows.
        let shortcut_backend = if config.enable_hotkeys {
            "starting"
        } else {
            "disabled"
        }
        .to_string();

        let (audio_tx, audio_rx) = mpsc::channel::<AudioJob>();
        let own_command = own_command(&config);
        if own_command.len() == 1 {
            // Only the user's regular daemon may touch their login entry.
            autostart::repair(&[&own_command[0]]);
        }
        let (hotkey_tx, hotkey_rx) = mpsc::channel::<HotkeyRequest>();

        let shared = Arc::new(Mutex::new(SharedState {
            activation: Activation::new(ActivationConfig::default()),
            phase: DaemonPhase::Idle,
            take_started_at: None,
            live_preview: String::new(),
            stable_words: 0,
            active_app_id: None,
            active_window_title: None,
            pill_placement: placement_name,
            pill_placement_reason: placement_reason,
            pill_enabled,
            pill_theme,
            shortcut_backend,
            hotkey_error: (!config.enable_hotkeys)
                .then(|| "Global shortcuts are turned off (--no-hotkeys).".to_string()),
            desktop_hotkey: None,
            downloads: BTreeMap::new(),
            start_at_login: autostart::is_enabled(),
            toggle_command: toggle_command(&config.socket_path),
            a11y_backend,
            a11y_available,
            allow_unverified: config.allow_unverified,
            preview_lifecycle: config.preview_lifecycle,
            audio_attached,
            vad_backend: vad_backend.to_string(),
            vad_speech_detected: false,
            staged_target: None,
            last_transcript: None,
            last_capture_id: None,
            config: persisted,
            active_ctx: None,
            finished_workers: Vec::new(),
            subscribers: Vec::new(),
        }));

        let deps = Arc::new(DaemonDeps {
            data_dir: config.data_dir.clone(),
            models_dir,
            shared,
            delivery,
            announcer,
            engine,
            store,
            capture_factory,
            clipboard_factory,
            cleanup_cfg: config.cleanup.clone(),
            vad_override: config.vad_override.clone(),
            duck,
            pill_tx: spawn_pill.then_some(pill_tx),
            placement_note,
            allow_unverified: config.allow_unverified,
            click_through: config.click_through,
            screen_share_excluded: config.screen_share_excluded,
            shutdown: shutdown.clone(),
            audio_tx,
            own_command,
            hotkey_tx: config.enable_hotkeys.then_some(hotkey_tx),
            config_mu: Mutex::new(()),
        });

        // Audio export, compression and deletion.
        {
            let deps_audio = deps.clone();
            let handle = std::thread::Builder::new()
                .name("starling-audio".into())
                .spawn(move || audio_worker(audio_rx, deps_audio))
                .map_err(|e| format!("failed to spawn audio worker: {e}"))?;
            threads.push(handle);
        }

        // Idle model eviction sweeper.
        {
            let deps_evict = deps.clone();
            let handle = std::thread::Builder::new()
                .name("starling-engine-evict".into())
                .spawn(move || {
                    while !deps_evict.shutdown.load(Ordering::SeqCst) {
                        std::thread::sleep(IDLE_EVICT_SWEEP_INTERVAL);
                        if deps_evict.engine.evict_expired() {
                            log::info!("evicted idle starling-engine model from memory");
                            let status = deps_evict.status();
                            let mut st = deps_evict
                                .shared
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner);
                            st.broadcast(ResidentEvent::StateChanged { status });
                        }
                    }
                })
                .map_err(|e| format!("failed to spawn eviction thread: {e}"))?;
            threads.push(handle);
        }

        // Global hotkey listener thread. It also runs without a usable shortcut
        // so that a later `set_hotkey` can bind one.
        if config.enable_hotkeys {
            let deps_hk = deps.clone();
            let handle = std::thread::Builder::new()
                .name("starling-hotkey-dispatch".into())
                .spawn(move || hotkey_loop(hotkey_rx, deps_hk))
                .map_err(|e| format!("failed to spawn hotkey thread: {e}"))?;
            threads.push(handle);
        }

        if config.enable_tray {
            let deps_tray = deps.clone();
            let handle = std::thread::Builder::new()
                .name("starling-tray-dispatch".into())
                .spawn(move || tray_loop(&deps_tray))
                .map_err(|e| format!("failed to spawn tray thread: {e}"))?;
            threads.push(handle);
        }

        // IPC accept loop.
        let accept_handle = {
            let deps_ipc = deps.clone();
            std::thread::Builder::new()
                .name("starling-resident-ipc".into())
                .spawn(move || accept_loop(listener, deps_ipc))
                .map_err(|e| format!("failed to spawn IPC thread: {e}"))?
        };
        threads.push(accept_handle);

        Ok(Self {
            socket_path,
            shutdown,
            threads: Mutex::new(threads),
            cleaned_up: AtomicBool::new(false),
            deps,
            #[cfg(unix)]
            _lock: Some(lock),
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn data_dir(&self) -> &Path {
        &self.deps.data_dir
    }

    pub fn is_shutting_down(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst)
    }

    pub fn request_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
    }

    fn cleanup(&mut self) {
        if self.cleaned_up.swap(true, Ordering::SeqCst) {
            return;
        }
        self.shutdown.store(true, Ordering::SeqCst);
        let (active_ctx, finished) = {
            let mut st = self.deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
            // Download workers are detached: one may sit in a connect timeout,
            // and whatever it already wrote resumes next time.
            for download in st.downloads.values() {
                download.cancel.store(true, Ordering::Relaxed);
            }
            (st.active_ctx.take(), std::mem::take(&mut st.finished_workers))
        };
        if let Some(mut ctx) = active_ctx {
            ctx.cancel.cancel();
            ctx.preview_cancel.cancel();
            ctx.processing_cancel.cancel();
            let _ = ctx.stop_tx.send(());
            if let Some(w) = ctx.worker.take() {
                let _ = w.join();
            }
        }
        // Drain workers that finished before OR during active-take teardown.
        for w in finished {
            let _ = w.join();
        }
        let late_finished = {
            let mut st = self.deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
            std::mem::take(&mut st.finished_workers)
        };
        for w in late_finished {
            let _ = w.join();
        }
        // Only now has every take been queued for export.
        let _ = self.deps.audio_tx.send(AudioJob::Stop);
        // Synchronously restore any media streams still ducked on exit.
        self.deps.duck.shutdown_join();
        let threads = {
            let mut guard = self.threads.lock().unwrap_or_else(PoisonError::into_inner);
            std::mem::take(&mut *guard)
        };
        for handle in threads {
            let _ = handle.join();
        }
        #[cfg(unix)]
        let _ = std::fs::remove_file(&self.socket_path);
        platform::finish_pending_closes();
        #[cfg(unix)]
        {
            self._lock = None;
        }
    }

    pub fn wait_and_cleanup(mut self) {
        self.cleanup();
    }
}

impl Drop for ResidentDaemon {
    fn drop(&mut self) {
        self.cleanup();
    }
}

/// A bundled program next to this one.
fn sibling(name: &str) -> Option<PathBuf> {
    let path = std::env::current_exe()
        .ok()?
        .with_file_name(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

/// The desktop app this daemon is bundled with (`resources/starlingd` lies one
/// level below `Starling`).
fn bundled_app() -> Option<PathBuf> {
    let app = std::env::current_exe()
        .ok()?
        .parent()?
        .parent()?
        .join(format!("Starling{}", std::env::consts::EXE_SUFFIX));
    app.is_file().then_some(app)
}

fn own_command(config: &DaemonConfig) -> Vec<String> {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("starlingd"));
    let mut command = vec![exe.display().to_string()];
    for (flag, path, default) in [
        ("--socket", &config.socket_path, default_socket_path()),
        ("--data-dir", &config.data_dir, default_data_dir()),
    ] {
        if *path != default {
            command.extend([flag.to_string(), path.display().to_string()]);
        }
    }
    command
}

/// The command a user binds to a key where Starling cannot grab one.
fn toggle_command(socket: &Path) -> String {
    let quote = |path: &Path| {
        let path = path.display().to_string();
        let plain = |c: char| c.is_alphanumeric() || "/._-+:".contains(c);
        if cfg!(windows) {
            format!("\"{path}\"")
        } else if path.chars().all(plain) {
            path
        } else {
            format!("'{}'", path.replace('\'', r"'\''"))
        }
    };
    let cli = sibling("starling").map_or("starling".to_string(), |path| quote(&path));
    if socket == default_socket_path() {
        format!("{cli} --toggle")
    } else {
        format!("{cli} --socket {} --toggle", quote(socket))
    }
}

fn tray_loop(deps: &Arc<DaemonDeps>) {
    let app = bundled_app();
    let mut menu = vec![TrayAction::ToggleDictation, TrayAction::Quit];
    if app.is_some() {
        menu.insert(0, TrayAction::Open);
    }
    let (tx, actions) = mpsc::channel();
    let Some(mut tray) = Tray::start(menu, tx) else {
        return;
    };
    while !deps.shutdown.load(Ordering::SeqCst) {
        let phase = {
            let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
            st.phase
        };
        tray.set_recording(matches!(phase, DaemonPhase::Starting | DaemonPhase::Listening));
        match actions.recv_timeout(Duration::from_millis(150)) {
            Ok(TrayAction::Open) => {
                if let Some(app) = &app {
                    open_app(app);
                }
            }
            Ok(TrayAction::ToggleDictation) => {
                if let ResidentReply::Error { message, .. } =
                    dispatch_command(&ResidentCommand::Toggle, deps)
                {
                    log::warn!("tray toggle: {message}");
                }
            }
            Ok(TrayAction::Quit) => {
                {
                    let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                    st.broadcast(ResidentEvent::Quitting);
                }
                deps.shutdown.store(true, Ordering::SeqCst);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return, // This desktop has no tray.
        }
    }
}

/// Opens the desktop app, which brings its window forward if it already runs.
fn open_app(app: &Path) {
    use std::process::{Command, Stdio};
    let child = Command::new(app)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    match child {
        Ok(mut child) => {
            let _ = std::thread::Builder::new()
                .name("starling-app-wait".into())
                .spawn(move || child.wait());
        }
        Err(err) => log::warn!("could not open {}: {err}", app.display()),
    }
}

fn daemon_phase_to_pill_phase(phase: DaemonPhase) -> PillPhase {
    match phase {
        DaemonPhase::Idle => PillPhase::Hidden,
        DaemonPhase::Starting => PillPhase::Starting,
        DaemonPhase::Listening => PillPhase::Listening,
        DaemonPhase::Finishing => PillPhase::Finishing,
        DaemonPhase::Processing => PillPhase::Processing,
        DaemonPhase::Delivering => PillPhase::Delivering,
        DaemonPhase::Delivered => PillPhase::Delivered,
        DaemonPhase::Failed => PillPhase::Failed,
        DaemonPhase::Cancelled => PillPhase::Cancelled,
    }
}

fn theme_to_str(theme: PillThemeMode) -> &'static str {
    match theme {
        PillThemeMode::Dark => "dark",
        PillThemeMode::Light => "light",
        PillThemeMode::HighContrast => "high_contrast",
    }
}

fn parse_theme(raw: &str) -> Option<PillThemeMode> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "dark" => Some(PillThemeMode::Dark),
        "light" => Some(PillThemeMode::Light),
        "high_contrast" | "hc" => Some(PillThemeMode::HighContrast),
        _ => None,
    }
}

#[cfg(windows)]
fn pump_win32_messages() {
    #[repr(C)]
    struct Msg {
        hwnd: *mut core::ffi::c_void,
        message: u32,
        wparam: usize,
        lparam: isize,
        time: u32,
        pt_x: i32,
        pt_y: i32,
    }
    #[link(name = "user32")]
    unsafe extern "system" {
        fn PeekMessageW(msg: *mut Msg, hwnd: *mut core::ffi::c_void, min: u32, max: u32, remove: u32) -> i32;
        fn TranslateMessage(msg: *const Msg) -> i32;
        fn DispatchMessageW(msg: *const Msg) -> isize;
    }
    const PM_REMOVE: u32 = 1;
    unsafe {
        let mut msg: Msg = std::mem::zeroed();
        while PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

fn dictate_binding(hotkey: &str) -> Result<BindingSet, String> {
    BindingSet::new().with_binding(BindingAction::Dictate, Shortcut::parse(hotkey)?)
}

fn hotkey_loop(changes: mpsc::Receiver<HotkeyRequest>, deps: Arc<DaemonDeps>) {
    let (hotkey, declined) = {
        let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        (st.config.hotkey.clone(), st.config.desktop_shortcut_declined)
    };
    let (set, invalid) = match dictate_binding(&hotkey) {
        Ok(set) => (set, None),
        Err(err) => (BindingSet::new(), Some(err)),
    };
    let mut listener = GlobalHotkeyListener::start(&set, !declined);
    let error = invalid.or_else(|| listener.registration.clone().err());
    if let Some(err) = &error {
        log::warn!("global hotkey registration limited: {err}");
    }
    {
        let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        st.shortcut_backend = listener.backend.to_string();
        st.hotkey_error = error;
    }
    broadcast_status(&deps);
    while !deps.shutdown.load(Ordering::SeqCst) {
        if let Ok(change) = changes.try_recv() {
            let answered = change.done.send(match &change.change {
                HotkeyChange::Bind(set) => listener.rebind(set),
                HotkeyChange::Configure => listener.configure(),
            });
            if answered.is_err() && matches!(change.change, HotkeyChange::Bind(_)) {
                // The caller gave up and reported failure, so keep the saved shortcut.
                let saved = {
                    let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                    st.config.hotkey.clone()
                };
                if let Err(err) = dictate_binding(&saved).and_then(|set| listener.rebind(&set)) {
                    log::warn!("could not restore the shortcut: {err}");
                }
            }
        }
        #[cfg(windows)]
        pump_win32_messages();
        match listener.events.recv_timeout(Duration::from_millis(50)) {
            Ok(ListenerEvent::Desktop(state)) => note_desktop_shortcut(&deps, state),
            Ok(ListenerEvent::Key(ev)) => match ev.action {
                BindingAction::Dictate => {
                    let effect = {
                        let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                        if ev.pressed {
                            if st.active_ctx.is_some() && st.activation.active_take().is_none() {
                                None
                            } else {
                                st.activation.press(ev.at)
                            }
                        } else {
                            st.activation.release(ev.at)
                        }
                    };
                    let _ = apply_effect(&deps, effect, None);
                }
                BindingAction::Cancel if ev.pressed => {
                    let _ = dispatch_cancel(&deps);
                }
                BindingAction::PasteLast if ev.pressed => {
                    let _ = dispatch_paste_last(&deps);
                }
                BindingAction::ToggleMode if ev.pressed => {
                    let next = {
                        let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                        st.config.mode.toggled()
                    };
                    let _ = dispatch_set_mode(&deps, next);
                }
                _ => {}
            },
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
}

fn broadcast_status(deps: &Arc<DaemonDeps>) {
    let status = deps.status();
    let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
    st.broadcast(ResidentEvent::StateChanged { status });
}

/// Publishes what the desktop did with the shortcut it owns.
fn note_desktop_shortcut(deps: &Arc<DaemonDeps>, state: DesktopShortcut) {
    let mut declined = None;
    let (keys, error) = match state {
        DesktopShortcut::Waiting => (
            String::new(),
            Some("Waiting for your desktop's shortcut dialog.".to_string()),
        ),
        DesktopShortcut::Bound { trigger } => {
            declined = Some(false);
            (trigger, None)
        }
        DesktopShortcut::Declined => {
            declined = Some(true);
            (String::new(), Some("No key is assigned yet.".to_string()))
        }
        DesktopShortcut::Failed { reason } => {
            log::warn!("desktop shortcut: {reason}");
            (String::new(), Some(format!("Desktop portal: {reason}.")))
        }
    };
    let guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
    let changed = {
        let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        st.desktop_hotkey = Some(keys);
        st.hotkey_error = error;
        declined.filter(|d| *d != st.config.desktop_shortcut_declined)
    };
    if let Some(declined) = changed {
        let saved = update_config(deps, &guard, |c| c.desktop_shortcut_declined = declined);
        if !matches!(saved, ResidentReply::Error { .. }) {
            return;
        }
    }
    broadcast_status(deps);
}

/// Exports and compresses finished takes, and erases audio that is due.
fn audio_worker(jobs: mpsc::Receiver<AudioJob>, deps: Arc<DaemonDeps>) {
    let export = |capture_id: &str| {
        let dir = {
            let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
            st.config.audio_export_dir.clone()
        };
        let Some(dir) = dir else { return };
        if let Err(err) = deps.store.export_wav(capture_id, &dir) {
            log::warn!("audio export failed for {capture_id}: {err}");
            let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
            st.broadcast(ResidentEvent::Error {
                code: "audio_export_failed".to_string(),
                message: format!("{err}. The recording is still in History."),
            });
        }
    };
    let busy = || {
        let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        st.active_ctx.is_some() || deps.shutdown.load(Ordering::SeqCst)
    };
    let mut next_upkeep = Instant::now();
    loop {
        if Instant::now() >= next_upkeep && !busy() {
            next_upkeep = Instant::now() + UPKEEP_INTERVAL;
            let days = {
                let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                st.config.audio_retention_days
            };
            match deps.store.upkeep(days, busy) {
                Ok(true) => {
                    let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                    st.broadcast(ResidentEvent::HistoryUpdated {
                        capture_id: String::new(),
                        action: "audio_expired".to_string(),
                    });
                }
                Ok(false) => {}
                Err(err) => log::warn!("{err}"),
            }
            if busy() {
                // A take started and cut this short.
                next_upkeep = Instant::now() + Duration::from_secs(5);
            }
        }
        match jobs.recv_timeout(Duration::from_millis(200)) {
            Ok(AudioJob::Upkeep) => next_upkeep = Instant::now(),
            Ok(AudioJob::Finished(capture_id)) => {
                export(&capture_id);
                if deps.shutdown.load(Ordering::SeqCst) {
                    continue; // Compression can happen after a restart, an export cannot.
                }
                if let Err(err) = deps.store.compress_unlocked(&capture_id) {
                    log::warn!("background FLAC compression failed for {capture_id}: {err}");
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Ok(AudioJob::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => return,
        }
    }
}

fn apply_pill_message(current: &mut Option<ActivePill>, msg: PillMessage, now: Instant) -> bool {
    match msg {
        PillMessage::SetState {
            mut state,
            dismiss_after,
        } => {
            if !state.phase.is_visible() {
                let was_visible = current.is_some();
                *current = None;
                return was_visible;
            }
            // A timed settings preview that raced with a newly started real take
            // must never replace it or arm a dismissal deadline on it.
            if dismiss_after.is_some() {
                if let Some(prev) = current.as_mut() {
                    if prev.dismiss_at.is_none()
                        && (prev.state.phase.is_recording() || prev.state.phase.is_busy())
                    {
                        if prev.state.theme != state.theme {
                            prev.state.theme = state.theme;
                            prev.dirty = true;
                        }
                        return false;
                    }
                }
            }
            let same_take = current.as_ref().is_some_and(|prev| {
                prev.dismiss_at.is_none()
                    && ((prev.state.phase.is_recording()
                        && (state.phase.is_recording() || state.phase.is_busy()))
                        || (prev.state.phase.is_busy() && state.phase.is_busy()))
            });
            let started = if same_take {
                current.as_ref().unwrap().started
            } else if state.elapsed_ms > 0 {
                now.checked_sub(Duration::from_millis(state.elapsed_ms))
                    .unwrap_or(now)
            } else {
                now
            };
            // Preserve live preview & waveform across same-take transitions
            // (e.g. Listening -> Processing -> Delivering) so the pill does not
            // abruptly resize or flash blank mid-take.
            if same_take {
                if let Some(prev) = current.as_ref() {
                    if state.stable_preview.is_empty() && state.live_preview.is_empty() && state.detail.is_none() {
                        state.stable_preview = prev.state.stable_preview.clone();
                        state.live_preview = prev.state.live_preview.clone();
                    }
                    if state.waveform.iter().all(|v| *v == 0.0) {
                        state.waveform = prev.state.waveform.clone();
                        state.level = prev.state.level;
                    }
                }
            }
            let dismiss_at = dismiss_after
                .map(|ttl| now + ttl)
                .or_else(|| match state.phase {
                    PillPhase::Delivered => Some(now + PILL_DELIVERED_TTL),
                    PillPhase::Failed => Some(now + PILL_FAILED_TTL),
                    _ => None,
                });
            state.elapsed_ms = now.saturating_duration_since(started).as_millis() as u64;
            state.frame_time_s = now.saturating_duration_since(started).as_secs_f32();
            *current = Some(ActivePill {
                state,
                started,
                dismiss_at,
                dirty: true,
            });
            false
        }
        PillMessage::AudioLevels {
            levels,
            elapsed_ms,
            detail,
        } => {
            if let Some(active) = current.as_mut() {
                if active.state.phase.is_recording() {
                    if active.state.phase == PillPhase::Starting {
                        active.state.phase = PillPhase::Listening;
                    }
                    for level in levels {
                        active.state.push_level(level);
                    }
                    active.state.elapsed_ms = elapsed_ms.max(
                        now.saturating_duration_since(active.started).as_millis() as u64,
                    );
                    active.state.detail = detail;
                    active.state.frame_time_s =
                        now.saturating_duration_since(active.started).as_secs_f32();
                    active.dirty = true;
                }
            }
            false
        }
        PillMessage::PreviewText {
            stable_preview,
            live_preview,
        } => {
            if let Some(active) = current.as_mut() {
                if active.state.phase.is_recording() {
                    active.state.stable_preview = stable_preview;
                    active.state.live_preview = live_preview;
                    active.state.frame_time_s =
                        now.saturating_duration_since(active.started).as_secs_f32();
                    active.dirty = true;
                }
            }
            false
        }
        PillMessage::SetTheme(theme) => {
            if let Some(active) = current.as_mut() {
                if active.state.theme != theme {
                    active.state.theme = theme;
                    active.dirty = true;
                }
            }
            false
        }
    }
}

fn pill_loop(
    config: PillSurfaceConfig,
    placed_tx: mpsc::SyncSender<starling_pill::PillPlacement>,
    rx: mpsc::Receiver<PillMessage>,
    shutdown: Arc<AtomicBool>,
) {
    let mut surface: Box<dyn PillSurface> = create_surface(config);
    let _ = placed_tx.send(surface.placement());
    let mut renderer = PillRenderer::default();
    let mut current: Option<ActivePill> = None;
    let mut last_present = Instant::now() - PILL_ANIM_FRAME_INTERVAL;

    while !shutdown.load(Ordering::SeqCst) {
        surface.pump_messages();
        let animating = current
            .as_ref()
            .is_some_and(|a| a.state.phase.is_recording() || a.state.phase.is_busy());
        let wait = if animating {
            PILL_ANIM_FRAME_INTERVAL
                .checked_sub(last_present.elapsed())
                .unwrap_or(Duration::from_millis(1))
        } else {
            PILL_IDLE_POLL_INTERVAL
        };

        let mut hide_needed = false;
        match rx.recv_timeout(wait) {
            Ok(first) => {
                let now = Instant::now();
                hide_needed |= apply_pill_message(&mut current, first, now);
                while let Ok(next) = rx.try_recv() {
                    hide_needed |= apply_pill_message(&mut current, next, Instant::now());
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        let now = Instant::now();
        if let Some(active) = current.as_mut() {
            if active.dismiss_at.is_some_and(|deadline| now >= deadline) {
                current = None;
                hide_needed = true;
            }
        }

        if current.is_none() {
            if hide_needed {
                if let Err(err) = surface.hide() {
                    log::warn!("pill hide failed: {err}");
                }
            }
            continue;
        }

        if let Some(active) = current.as_mut() {
            let is_anim = active.state.phase.is_recording() || active.state.phase.is_busy();
            let frame_due = is_anim && last_present.elapsed() >= PILL_ANIM_FRAME_INTERVAL;
            if active.dirty || frame_due {
                if is_anim {
                    active.state.frame_time_s =
                        now.saturating_duration_since(active.started).as_secs_f32();
                    let elapsed = now.saturating_duration_since(active.started).as_millis() as u64;
                    if elapsed > active.state.elapsed_ms {
                        active.state.elapsed_ms = elapsed;
                    }
                }
                let (lw, lh) = starling_pill::pill_dimensions(&active.state, renderer.tokens());
                let pixmap = renderer.render(&active.state, 1.0);
                if let Err(err) = surface.present(&pixmap, lw, lh) {
                    log::warn!("pill present failed: {err}");
                }
                active.dirty = false;
                last_present = now;
            }
        }
    }
    let _ = surface.hide();
}

fn accept_loop(listener: Box<dyn TransportListener>, deps: Arc<DaemonDeps>) {
    let policy = default_policy();
    let active_conns = Arc::new(AtomicUsize::new(0));
    let mut conn_handles: Vec<JoinHandle<()>> = Vec::new();

    while !deps.shutdown.load(Ordering::SeqCst) {
        conn_handles.retain(|h| !h.is_finished());
        match listener.accept() {
            Ok(conn) => {
                let creds = match conn.peer_credentials() {
                    Ok(c) => c,
                    Err(_) => continue,
                };
                if policy.authenticate(creds).is_err() {
                    continue;
                }
                if active_conns.load(Ordering::SeqCst) >= MAX_CONNECTIONS {
                    let mut conn = conn;
                    let _ = conn.set_write_timeout(Some(Duration::from_millis(200)));
                    let _ = write_frame(
                        &mut conn,
                        &ResidentResponse::event(ResidentEvent::Error {
                            code: "too_many_connections".to_string(),
                            message: "maximum concurrent resident IPC connections reached"
                                .to_string(),
                        }),
                    );
                    let _ = conn.shutdown_both();
                    continue;
                }
                active_conns.fetch_add(1, Ordering::SeqCst);
                let conn_counter = active_conns.clone();
                let deps_conn = deps.clone();
                if let Ok(handle) = std::thread::Builder::new()
                    .name("starling-resident-conn".into())
                    .spawn(move || {
                        struct ConnGuard(Arc<AtomicUsize>);
                        impl Drop for ConnGuard {
                            fn drop(&mut self) {
                                self.0.fetch_sub(1, Ordering::SeqCst);
                            }
                        }
                        let _guard = ConnGuard(conn_counter);
                        handle_connection(conn, deps_conn);
                    })
                {
                    conn_handles.push(handle);
                } else {
                    active_conns.fetch_sub(1, Ordering::SeqCst);
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(POLL_INTERVAL);
            }
            Err(_) => {
                std::thread::sleep(POLL_INTERVAL);
            }
        }
    }

    for handle in conn_handles {
        let _ = handle.join();
    }
}

fn handle_connection(mut conn: Box<dyn TransportConn>, deps: Arc<DaemonDeps>) {
    let _ = conn.set_read_timeout(Some(Duration::from_millis(250)));
    let _ = conn.set_write_timeout(Some(Duration::from_secs(2)));

    while !deps.shutdown.load(Ordering::SeqCst) {
        let req: ResidentRequest = match read_frame(&mut conn) {
            Ok(req) => req,
            Err(err)
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.kind() == std::io::ErrorKind::TimedOut =>
            {
                if err.to_string().contains("partial") {
                    break;
                }
                continue;
            }
            Err(_) => break,
        };

        if req.v != PROTOCOL_VERSION {
            let reply = ResidentResponse::reply(
                req.id,
                ResidentReply::Error {
                    code: "unsupported_version".to_string(),
                    message: format!(
                        "unsupported protocol version {}; expected {PROTOCOL_VERSION}",
                        req.v
                    ),
                },
            );
            let _ = write_frame(&mut conn, &reply);
            continue;
        }

        if matches!(req.command, ResidentCommand::Subscribe) {
            let sub_id = NEXT_SUBSCRIBER_ID.fetch_add(1, Ordering::Relaxed);
            let (tx, rx) = mpsc::sync_channel(SUBSCRIBER_QUEUE);
            let queued = Arc::new(AtomicUsize::new(0));
            let evicted = Arc::new(AtomicBool::new(false));
            let last_avail = deps.delivery.last_dictation.peek().is_some();
            let models_count = deps.models_available();
            let status = {
                let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                state.subscribers.push(Subscriber {
                    id: sub_id,
                    tx: tx.clone(),
                    queued: queued.clone(),
                    evicted: evicted.clone(),
                });
                state.status_snapshot(last_avail, &deps.engine, models_count)
            };
            struct SubGuard {
                shared: Arc<Mutex<SharedState>>,
                id: u64,
            }
            impl Drop for SubGuard {
                fn drop(&mut self) {
                    let mut state = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
                    state.subscribers.retain(|s| s.id != self.id);
                }
            }
            let _sub_guard = SubGuard {
                shared: deps.shared.clone(),
                id: sub_id,
            };

            let ack = ResidentResponse::reply(
                req.id,
                ResidentReply::Subscribed {
                    protocol: PROTOCOL_VERSION,
                    status,
                },
            );
            if write_frame(&mut conn, &ack).is_err() {
                return;
            }

            // Watch the read half of the connection so idle subscribers that
            // disconnect (e.g. closing the Electron window on Windows or Unix)
            // release their connection slot immediately instead of leaking
            // until MAX_CONNECTIONS is exhausted.
            let peer_closed = Arc::new(AtomicBool::new(false));
            let watch_done = Arc::new(AtomicBool::new(false));
            let peer_watch = conn.try_clone().ok().and_then(|mut read_conn| {
                let peer_closed = Arc::clone(&peer_closed);
                let watch_done = Arc::clone(&watch_done);
                let shutdown = Arc::clone(&deps.shutdown);
                let wake_tx = tx.clone();
                std::thread::Builder::new()
                    .name("starling-resident-sub-watch".into())
                    .spawn(move || {
                        let mut buf = [0u8; 1];
                        while !shutdown.load(Ordering::SeqCst)
                            && !watch_done.load(Ordering::Acquire)
                        {
                            match read_conn.read(&mut buf) {
                                Ok(0) => {
                                    peer_closed.store(true, Ordering::Release);
                                    let _ = wake_tx.try_send(SubscriberMsg::PeerClosed);
                                    break;
                                }
                                Ok(_) => {}
                                Err(err)
                                    if err.kind() == std::io::ErrorKind::WouldBlock
                                        || err.kind() == std::io::ErrorKind::TimedOut => {}
                                Err(_) => {
                                    peer_closed.store(true, Ordering::Release);
                                    let _ = wake_tx.try_send(SubscriberMsg::PeerClosed);
                                    break;
                                }
                            }
                        }
                    })
                    .ok()
            });
            drop(tx);
            let has_watcher = peer_watch.is_some();
            if !has_watcher {
                let _ = conn.set_read_timeout(Some(Duration::from_millis(5)));
            }

            while !deps.shutdown.load(Ordering::SeqCst)
                && !peer_closed.load(Ordering::Acquire)
                && !evicted.load(Ordering::Acquire)
            {
                match rx.recv_timeout(Duration::from_millis(200)) {
                    Ok(SubscriberMsg::Frame(msg)) => {
                        queued.fetch_sub(1, Ordering::Relaxed);
                        if let Err(err) = write_frame(&mut conn, &msg) {
                            if err.kind() == std::io::ErrorKind::InvalidInput {
                                let _ = write_frame(
                                    &mut conn,
                                    &ResidentResponse::event(ResidentEvent::Error {
                                        code: "event_too_large".to_string(),
                                        message: "pushed event exceeded frame limit".to_string(),
                                    }),
                                );
                                continue;
                            }
                            break;
                        }
                    }
                    Ok(SubscriberMsg::PeerClosed) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if !has_watcher {
                            let mut buf = [0u8; 1];
                            match conn.read(&mut buf) {
                                Ok(0) => {
                                    peer_closed.store(true, Ordering::Release);
                                    break;
                                }
                                Ok(_) => {}
                                Err(err)
                                    if err.kind() == std::io::ErrorKind::WouldBlock
                                        || err.kind() == std::io::ErrorKind::TimedOut => {}
                                Err(_) => {
                                    peer_closed.store(true, Ordering::Release);
                                    break;
                                }
                            }
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
            // Whatever preceded the shutdown, `quitting` above all.
            if deps.shutdown.load(Ordering::SeqCst) && !peer_closed.load(Ordering::Acquire) {
                for msg in rx.try_iter() {
                    if let SubscriberMsg::Frame(frame) = msg {
                        let _ = write_frame(&mut conn, &frame);
                    }
                }
            }
            watch_done.store(true, Ordering::Release);
            if !peer_closed.load(Ordering::Acquire) {
                let _ = conn.shutdown_both();
            }
            if let Some(handle) = peer_watch {
                let _ = handle.join();
            }
            return;
        }

        let req_id = req.id;
        let reply = dispatch_command(&req.command, &deps);
        let msg = ResidentResponse::reply(req_id.clone(), reply);
        if let Err(err) = write_frame(&mut conn, &msg) {
            if err.kind() == std::io::ErrorKind::InvalidInput {
                let too_big = ResidentResponse::reply(
                    req_id,
                    ResidentReply::Error {
                        code: "response_too_large".to_string(),
                        message: format!("response exceeded {MAX_FRAME_BYTES_DISPLAY} byte frame limit"),
                    },
                );
                if write_frame(&mut conn, &too_big).is_err() {
                    break;
                }
                continue;
            }
            break;
        }
    }
}

const MAX_FRAME_BYTES_DISPLAY: usize = crate::protocol::MAX_FRAME_BYTES;

fn dispatch_command(command: &ResidentCommand, deps: &Arc<DaemonDeps>) -> ResidentReply {
    match command {
        ResidentCommand::Status => ResidentReply::Status {
            status: deps.status(),
        },
        ResidentCommand::SystemCheck => {
            let status = deps.status();
            let mut facts = gather();
            facts.shortcut = Some(ShortcutFacts {
                backend: status.shortcut_backend,
                keys: status.hotkey,
                toggle_command: status.toggle_command,
                error: status.hotkey_error,
            });
            let mut report = evaluate(&facts);
            append_engine_diagnostics(deps, &mut report.lines);
            let ok = !report.lines.iter().any(|l| l.verdict == Verdict::Missing);
            let dto = SystemCheckDto {
                ok,
                lines: report.lines.iter().map(CheckLineDto::from_check).collect(),
            };
            ResidentReply::SystemCheck { report: dto }
        }
        ResidentCommand::ExportSchema => ResidentReply::Schema {
            schema: export_contract_schema(),
        },
        ResidentCommand::Shutdown => {
            deps.shutdown.store(true, Ordering::SeqCst);
            ResidentReply::Ack {
                ok: true,
                message: Some("shutting down".to_string()),
            }
        }
        ResidentCommand::SetMode { mode } => dispatch_set_mode(deps, *mode),
        ResidentCommand::SetPill { enabled, theme } => {
            let Some(parsed_theme) = parse_theme(theme) else {
                return ResidentReply::Error {
                    code: "invalid_theme".to_string(),
                    message: format!(
                        "invalid pill theme {theme:?}; expected dark, light, or high_contrast"
                    ),
                };
            };
            let _cfg_guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
            let theme_name = theme_to_str(parsed_theme).to_string();
            let candidate = {
                let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                let mut c = st.config.clone();
                c.pill_enabled = *enabled;
                c.pill_theme = theme_name.clone();
                c
            };
            if let Err(err) = candidate.save(&deps.data_dir) {
                return ResidentReply::Error {
                    code: "persist_failed".to_string(),
                    message: err,
                };
            }
            let last_avail = deps.delivery.last_dictation.peek().is_some();
            let models_count = count_installed_asr_models(&deps.models_dir, &candidate);
            let (was_enabled, status) = {
                let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                let was_enabled = state.pill_enabled;
                state.pill_enabled = *enabled;
                state.pill_theme = parsed_theme;
                state.config = candidate;
                state.broadcast(ResidentEvent::pill_config(
                    parsed_theme,
                    deps.click_through,
                    deps.screen_share_excluded,
                ));
                let status = state.status_snapshot(last_avail, &deps.engine, models_count);
                state.broadcast(ResidentEvent::StateChanged {
                    status: status.clone(),
                });
                (was_enabled, status)
            };
            if !*enabled {
                deps.hide_pill();
            } else if status.phase == DaemonPhase::Idle {
                deps.preview_pill(parsed_theme, status.mode.as_str().to_string());
            } else if !was_enabled {
                let pill_phase = daemon_phase_to_pill_phase(status.phase);
                if pill_phase.is_visible() {
                    let (stable_preview, live_preview) = if status.live_preview.is_empty() {
                        (String::new(), String::new())
                    } else {
                        split_preview_tail(&status.live_preview, status.stable_words, 80)
                    };
                    deps.send_pill(PillState {
                        phase: pill_phase,
                        elapsed_ms: status.elapsed_ms,
                        mode_badge: status.mode.as_str().to_string(),
                        context_badge: status.active_app_id.clone(),
                        stable_preview,
                        live_preview,
                        click_through: deps.click_through,
                        screen_share_excluded: deps.screen_share_excluded,
                        placement_note: deps.placement_note.clone(),
                        theme: parsed_theme,
                        ..Default::default()
                    });
                }
            } else {
                deps.set_pill_theme_live(parsed_theme);
            }
            ResidentReply::Status { status }
        }
        ResidentCommand::SetCleanupTier { tier } => {
            let guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
            update_config(deps, &guard, |c| c.cleanup_tier = *tier)
        }
        ResidentCommand::SetHotkey { hotkey } => dispatch_set_hotkey(deps, hotkey.trim()),
        ResidentCommand::ConfigureHotkey => dispatch_configure_hotkey(deps),
        ResidentCommand::SetInputDevice { device } => {
            let device = device.clone().filter(|id| !id.is_empty());
            let guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
            update_config(deps, &guard, |c| c.input_device = device)
        }
        ResidentCommand::ListInputDevices => match list_input_choices() {
            Ok(choices) => ResidentReply::InputDevices {
                devices: choices
                    .into_iter()
                    .map(|c| InputDeviceDto {
                        id: c.id,
                        label: c.label,
                    })
                    .collect(),
            },
            Err(message) => ResidentReply::Error {
                code: "input_devices_unavailable".to_string(),
                message,
            },
        },
        ResidentCommand::SetAudioExportDir { path } => {
            let dir = path.as_deref().map(PathBuf::from);
            if let Some(Err(message)) = dir.as_deref().map(check_export_dir) {
                return ResidentReply::Error {
                    code: "invalid_folder".to_string(),
                    message,
                };
            }
            let guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
            update_config(deps, &guard, |c| c.audio_export_dir = dir)
        }
        ResidentCommand::SetLanguage { language } => {
            let known = |code: &String| {
                builtin_catalog().iter().any(|m| m.languages.contains(&code.as_str()))
            };
            if let Some(code) = language.as_ref().filter(|code| !known(code)) {
                return ResidentReply::Error {
                    code: "invalid_language".to_string(),
                    message: format!("no model understands the language {code:?}"),
                };
            }
            let guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
            update_config(deps, &guard, |c| c.language = language.clone())
        }
        ResidentCommand::SetAudioRetention { days } => {
            if *days == Some(0) {
                return ResidentReply::Error {
                    code: "invalid_retention".to_string(),
                    message: "recordings must be kept for at least one day".to_string(),
                };
            }
            let guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
            let reply = update_config(deps, &guard, |c| c.audio_retention_days = *days);
            let _ = deps.audio_tx.send(AudioJob::Upkeep);
            reply
        }
        ResidentCommand::SetStartAtLogin { enabled } => {
            let command: Vec<&str> = deps.own_command.iter().map(String::as_str).collect();
            let changed = if *enabled {
                autostart::enable(&command)
            } else {
                autostart::disable()
            };
            if let Err(err) = changed {
                return ResidentReply::Error {
                    code: "autostart_failed".to_string(),
                    message: format!("Could not change start at login: {err}."),
                };
            }
            {
                let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                st.start_at_login = *enabled;
            }
            broadcast_status(deps);
            ResidentReply::Status {
                status: deps.status(),
            }
        }
        ResidentCommand::GetDictionary => {
            let entries = deps
                .shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .config
                .dictionary
                .clone();
            ResidentReply::Dictionary { entries }
        }
        ResidentCommand::SetDictionary { entries } => {
            if entries.len() > MAX_DICTIONARY_ENTRIES {
                return ResidentReply::Error {
                    code: "invalid_dictionary".to_string(),
                    message: format!("dictionary exceeds maximum of {MAX_DICTIONARY_ENTRIES} entries"),
                };
            }
            let mut cleaned = Vec::with_capacity(entries.len());
            for e in entries {
                let word = e.word.trim();
                if word.is_empty() {
                    continue;
                }
                if word.chars().count() > MAX_DICTIONARY_FIELD_LEN
                    || e.replacement.chars().count() > MAX_DICTIONARY_FIELD_LEN
                {
                    return ResidentReply::Error {
                        code: "invalid_dictionary".to_string(),
                        message: format!(
                            "dictionary entries must be at most {MAX_DICTIONARY_FIELD_LEN} characters"
                        ),
                    };
                }
                cleaned.push(DictionaryEntryDto {
                    word: word.to_string(),
                    replacement: e.replacement.clone(),
                });
            }
            let _cfg_guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
            let candidate = {
                let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                let mut c = st.config.clone();
                c.dictionary = cleaned.clone();
                c
            };
            if let Err(err) = candidate.save(&deps.data_dir) {
                return ResidentReply::Error {
                    code: "persist_failed".to_string(),
                    message: err,
                };
            }
            {
                let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                state.config = candidate;
                state.broadcast(ResidentEvent::DictionaryChanged {
                    entries: cleaned.clone(),
                });
            }
            ResidentReply::Dictionary { entries: cleaned }
        }
        ResidentCommand::ListModels => deps.models_reply(),
        ResidentCommand::ListComputeDevices => ResidentReply::ComputeDevices {
            devices: crate::gpu_probe::refresh_compute_devices(),
        },
        ResidentCommand::SetBackend { backend } => {
            let Some(parsed) = BackendPreference::parse(backend) else {
                return ResidentReply::Error {
                    code: "invalid_backend".to_string(),
                    message: format!("unknown backend or device preference {backend:?}"),
                };
            };
            let _cfg_guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
            let (candidate, changed) = {
                let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                let mut c = st.config.clone();
                let changed = c.backend != parsed;
                c.backend = parsed;
                (c, changed)
            };
            if let Err(err) = candidate.save(&deps.data_dir) {
                return ResidentReply::Error {
                    code: "persist_failed".to_string(),
                    message: err,
                };
            }
            if changed {
                deps.engine.unload_if_idle();
            }
            let eng = deps.engine.status();
            let models_count = count_installed_asr_models(&deps.models_dir, &candidate);
            let last_avail = deps.delivery.last_dictation.peek().is_some();
            let active_installed = candidate
                .active_model_id
                .as_deref()
                .and_then(find_catalog_entry)
                .is_some_and(|e| resolve_model_path(&e, &deps.models_dir, &candidate).is_some());
            let active_model_id = candidate.active_model_id.clone();
            let status = {
                let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                state.config = candidate;
                if let Some(model_id) = active_model_id {
                    state.broadcast(ResidentEvent::ModelStatus {
                        model_id: model_id.clone(),
                        install: if active_installed {
                            ModelInstallDto::Installed
                        } else {
                            ModelInstallDto::NotInstalled
                        },
                        active: true,
                        loaded: eng.loaded && eng.model_id.as_deref() == Some(model_id.as_str()),
                        backend: eng.backend,
                        device: eng.device,
                    });
                }
                let status = state.status_snapshot(last_avail, &deps.engine, models_count);
                state.broadcast(ResidentEvent::StateChanged {
                    status: status.clone(),
                });
                status
            };
            ResidentReply::Status { status }
        }
        ResidentCommand::SelectModel { model_id, backend } => {
            let Some(entry) = find_catalog_entry(model_id) else {
                return ResidentReply::Error {
                    code: "unknown_model".to_string(),
                    message: format!("unknown model id {model_id:?}"),
                };
            };
            if entry.family == "silero-vad" {
                return ResidentReply::Error {
                    code: "invalid_model".to_string(),
                    message: "silero-vad is a VAD model and cannot be selected as the ASR engine"
                        .to_string(),
                };
            }
            let parsed_backend = match backend {
                Some(raw) => match BackendPreference::parse(raw) {
                    Some(b) => Some(b),
                    None => {
                        return ResidentReply::Error {
                            code: "invalid_backend".to_string(),
                            message: format!("unknown backend preference {raw:?}"),
                        };
                    }
                },
                None => None,
            };
            let _cfg_guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
            let (candidate, changed) = {
                let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                let mut c = st.config.clone();
                let model_changed = c.active_model_id.as_deref() != Some(model_id.as_str());
                let backend_changed = parsed_backend.as_ref().is_some_and(|b| b != &c.backend);
                c.active_model_id = Some(model_id.clone());
                if let Some(b) = parsed_backend {
                    c.backend = b;
                }
                (c, model_changed || backend_changed)
            };
            if let Err(err) = candidate.save(&deps.data_dir) {
                return ResidentReply::Error {
                    code: "persist_failed".to_string(),
                    message: err,
                };
            }
            let installed = resolve_model_path(&entry, &deps.models_dir, &candidate).is_some();
            if changed {
                deps.engine.unload_if_idle();
            }
            let eng = deps.engine.status();
            let models_count = count_installed_asr_models(&deps.models_dir, &candidate);
            let last_avail = deps.delivery.last_dictation.peek().is_some();
            {
                let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                state.config = candidate;
                state.broadcast(ResidentEvent::ModelStatus {
                    model_id: model_id.clone(),
                    install: if installed {
                        ModelInstallDto::Installed
                    } else {
                        ModelInstallDto::NotInstalled
                    },
                    active: true,
                    loaded: eng.loaded && eng.model_id.as_deref() == Some(model_id.as_str()),
                    backend: eng.backend,
                    device: eng.device,
                });
                let status = state.status_snapshot(last_avail, &deps.engine, models_count);
                state.broadcast(ResidentEvent::StateChanged { status });
            }
            deps.models_reply()
        }
        ResidentCommand::InstallModel {
            model_id,
            source_path,
        } => {
            let Some(entry) = find_catalog_entry(model_id) else {
                return ResidentReply::Error {
                    code: "unknown_model".to_string(),
                    message: format!("unknown model id {model_id:?}"),
                };
            };
            let Some(src) = source_path.as_deref().filter(|s| !s.trim().is_empty()) else {
                return start_download(deps, entry);
            };
            stop_download(deps, entry.id);
            let _cfg_guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
            let mut candidate = deps
                .shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .config
                .clone();
            match register_local_model(model_id, Path::new(src), &mut candidate, &deps.data_dir) {
                Ok(_) => {
                    let eng = deps.engine.status();
                    let models_count = count_installed_asr_models(&deps.models_dir, &candidate);
                    let last_avail = deps.delivery.last_dictation.peek().is_some();
                    {
                        let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                        state.config = candidate;
                        if entry.family == "silero-vad" {
                            state.vad_backend = "silero-vad-v5".to_string();
                        }
                        let active =
                            state.config.active_model_id.as_deref() == Some(model_id.as_str());
                        state.broadcast(ResidentEvent::ModelStatus {
                            model_id: model_id.clone(),
                            install: ModelInstallDto::Installed,
                            active,
                            loaded: eng.loaded && eng.model_id.as_deref() == Some(model_id.as_str()),
                            backend: eng.backend,
                            device: eng.device,
                        });
                        let status = state.status_snapshot(last_avail, &deps.engine, models_count);
                        state.broadcast(ResidentEvent::StateChanged { status });
                    }
                    deps.models_reply()
                }
                Err(err) => ResidentReply::Error {
                    code: "install_failed".to_string(),
                    message: err,
                },
            }
        }
        ResidentCommand::CancelDownload { model_id } => {
            if !stop_download(deps, model_id) {
                return ResidentReply::Error {
                    code: "no_download".to_string(),
                    message: format!("{model_id} is not downloading"),
                };
            }
            deps.models_reply()
        }
        ResidentCommand::DeleteModel { model_id } => {
            stop_download(deps, model_id);
            // A model stays loaded for a while after another one is selected.
            if deps.engine.status().model_id.as_deref() == Some(model_id.as_str()) {
                if !deps.engine.unload_if_idle() {
                    return ResidentReply::Error {
                        code: "delete_failed".to_string(),
                        message: "this model is in use; try again when it is idle".to_string(),
                    };
                }
            }
            let _cfg_guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
            let mut candidate = deps
                .shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .config
                .clone();
            match remove_model(model_id, &deps.models_dir, &mut candidate, &deps.data_dir) {
                Ok(()) => {
                    let eng = deps.engine.status();
                    let models_count = count_installed_asr_models(&deps.models_dir, &candidate);
                    let last_avail = deps.delivery.last_dictation.peek().is_some();
                    let still_installed = find_catalog_entry(model_id)
                        .is_some_and(|e| resolve_model_path(&e, &deps.models_dir, &candidate).is_some());
                    {
                        let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                        let active = candidate.active_model_id.as_deref() == Some(model_id.as_str());
                        state.config = candidate;
                        if model_id == MODEL_SILERO_VAD && !still_installed {
                            state.vad_backend = "energy-fallback".to_string();
                        }
                        state.broadcast(ResidentEvent::ModelStatus {
                            model_id: model_id.clone(),
                            install: if still_installed {
                                ModelInstallDto::Installed
                            } else {
                                ModelInstallDto::NotInstalled
                            },
                            active,
                            loaded: false,
                            backend: eng.backend,
                            device: eng.device,
                        });
                        let status = state.status_snapshot(last_avail, &deps.engine, models_count);
                        state.broadcast(ResidentEvent::StateChanged { status });
                    }
                    deps.models_reply()
                }
                Err(err) => ResidentReply::Error {
                    code: "delete_failed".to_string(),
                    message: err,
                },
            }
        }
        ResidentCommand::LoadModel => match deps.resolve_active_model() {
            Ok((id, path, pref)) => match deps.engine.preload(&id, &path, pref) {
                Ok(eng) => {
                    let last_avail = deps.delivery.last_dictation.peek().is_some();
                    let models_count = deps.models_available();
                    {
                        let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                        state.broadcast(ResidentEvent::ModelStatus {
                            model_id: id,
                            install: ModelInstallDto::Installed,
                            active: true,
                            loaded: eng.loaded,
                            backend: eng.backend,
                            device: eng.device,
                        });
                        let status = state.status_snapshot(last_avail, &deps.engine, models_count);
                        state.broadcast(ResidentEvent::StateChanged { status });
                    }
                    deps.models_reply()
                }
                Err(err) => ResidentReply::Error {
                    code: "model_load_failed".to_string(),
                    message: err,
                },
            },
            Err(err) => ResidentReply::Error {
                code: "model_unavailable".to_string(),
                message: err,
            },
        },
        ResidentCommand::UnloadModel => {
            deps.engine.unload_if_idle();
            let last_avail = deps.delivery.last_dictation.peek().is_some();
            let models_count = deps.models_available();
            {
                let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                let status = state.status_snapshot(last_avail, &deps.engine, models_count);
                state.broadcast(ResidentEvent::StateChanged { status });
            }
            deps.models_reply()
        }
        ResidentCommand::ListHistory { offset, limit } => {
            match deps.store.list_history(*offset, *limit) {
                Ok((takes, total)) => ResidentReply::History {
                    takes,
                    total,
                    offset: *offset,
                },
                Err(err) => ResidentReply::Error {
                    code: "history_failed".to_string(),
                    message: err,
                },
            }
        }
        ResidentCommand::GetTake { capture_id } => match deps.store.get_take(capture_id) {
            Ok(take) => ResidentReply::Take { take },
            Err(err) => ResidentReply::Error {
                code: "not_found".to_string(),
                message: err,
            },
        },
        ResidentCommand::ReprocessTake {
            capture_id,
            model_id,
            mode,
            tier,
        } => dispatch_reprocess(deps, capture_id, model_id.as_deref(), *mode, *tier),
        ResidentCommand::DeleteTake { capture_id } => match deps.store.delete_take(capture_id) {
            Ok(()) => {
                let _ = deps.audio_tx.send(AudioJob::Upkeep);
                let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                if state.last_capture_id.as_deref() == Some(capture_id.as_str()) {
                    state.last_capture_id = None;
                    state.last_transcript = None;
                }
                state.broadcast(ResidentEvent::HistoryUpdated {
                    capture_id: capture_id.clone(),
                    action: "deleted".to_string(),
                });
                ResidentReply::Ack {
                    ok: true,
                    message: Some(format!("deleted take {capture_id}")),
                }
            }
            Err(err) => ResidentReply::Error {
                code: "delete_failed".to_string(),
                message: err,
            },
        },
        ResidentCommand::GetTakeAudio { capture_id } => match deps.store.playback_wav(capture_id) {
            Ok(path) => ResidentReply::TakeAudio {
                path: path.display().to_string(),
            },
            Err(err) => ResidentReply::Error {
                code: "audio_unavailable".to_string(),
                message: err,
            },
        },
        ResidentCommand::Toggle => {
            let (attached, preview, has_active_ctx, has_activation) = {
                let state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                (
                    state.audio_attached,
                    state.preview_lifecycle,
                    state.active_ctx.is_some(),
                    state.activation.active_take().is_some(),
                )
            };
            if !has_activation && has_active_ctx {
                return busy_reply();
            }
            if !has_activation && !preview && !attached {
                return audio_unavailable_reply();
            }
            let now = Instant::now();
            let effect = deps
                .shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .activation
                .toggle_command(now);
            apply_effect(deps, effect, None)
        }
        ResidentCommand::Start => dispatch_start(deps, None),
        ResidentCommand::StartStaged { target } => dispatch_start(deps, Some(*target)),
        ResidentCommand::Stop => {
            let effect = deps
                .shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .activation
                .stop_command();
            apply_effect(deps, effect, None)
        }
        ResidentCommand::Cancel => dispatch_cancel(deps),
        ResidentCommand::PasteLast => dispatch_paste_last(deps),
        ResidentCommand::Subscribe => unreachable!("handled before dispatch"),
    }
}

fn dispatch_start(deps: &Arc<DaemonDeps>, staged_target: Option<StagedTarget>) -> ResidentReply {
    let (attached, preview, busy) = {
        let state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        (
            state.audio_attached,
            state.preview_lifecycle,
            state.active_ctx.is_some() || state.activation.active_take().is_some(),
        )
    };
    if busy {
        return busy_reply();
    }
    if !preview && !attached {
        return audio_unavailable_reply();
    }
    let now = Instant::now();
    let effect = deps
        .shared
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .activation
        .start_command(now);
    apply_effect(deps, effect, staged_target)
}

fn dispatch_cancel(deps: &Arc<DaemonDeps>) -> ResidentReply {
    let (effect, ctx_to_cancel) = {
        let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        let eff = st.activation.escape();
        // Also allow cancelling an active take that is already in Processing / Delivering.
        let ctx_ref = st.active_ctx.as_ref().map(|c| {
            c.cancel.cancel();
            c.preview_cancel.cancel();
            c.processing_cancel.cancel();
            let _ = c.stop_tx.send(());
            c.take_id
        });
        (eff, ctx_ref)
    };
    if effect.is_some() {
        return apply_effect(deps, effect, None);
    }
    if ctx_to_cancel.is_some() {
        let ann = Announcement::Cancelled {
            reason: "cancelled".to_string(),
        };
        let _ = deps.announcer.emit(&ann);
        let last_avail = deps.delivery.last_dictation.peek().is_some();
        let models_count = deps.models_available();
        let status = {
            let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
            st.live_preview.clear();
            st.stable_words = 0;
            st.phase = DaemonPhase::Cancelled;
            let status = st.status_snapshot(last_avail, &deps.engine, models_count);
            st.broadcast(ResidentEvent::Announcement {
                message: ann.message(),
                priority: "polite".to_string(),
            });
            st.broadcast(ResidentEvent::StateChanged {
                status: status.clone(),
            });
            // If the worker already observed cancellation and ran `finish_idle`
            // before we re-acquired `deps.shared`, restore Idle here so the
            // daemon cannot get wedged in `Cancelled` with no active take.
            if st.active_ctx.is_none() {
                st.phase = DaemonPhase::Idle;
                let idle = st.status_snapshot(last_avail, &deps.engine, models_count);
                st.broadcast(ResidentEvent::StateChanged { status: idle });
            }
            status
        };
        deps.hide_pill();
        return ResidentReply::Status { status };
    }
    ResidentReply::Ack {
        ok: true,
        message: Some("no active take".to_string()),
    }
}

/// Applies `edit` to the configuration, persists it, and tells every client.
/// Takes the `config_mu` guard so that callers can order other effects with it.
fn update_config(
    deps: &Arc<DaemonDeps>,
    _guard: &MutexGuard<'_, ()>,
    edit: impl FnOnce(&mut ResidentConfigFile),
) -> ResidentReply {
    let mut candidate = {
        let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        st.config.clone()
    };
    edit(&mut candidate);
    if let Err(message) = candidate.save(&deps.data_dir) {
        return ResidentReply::Error {
            code: "persist_failed".to_string(),
            message,
        };
    }
    let last_avail = deps.delivery.last_dictation.peek().is_some();
    let models_count = count_installed_asr_models(&deps.models_dir, &candidate);
    let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
    state.config = candidate;
    let status = state.status_snapshot(last_avail, &deps.engine, models_count);
    state.broadcast(ResidentEvent::StateChanged {
        status: status.clone(),
    });
    ResidentReply::Status { status }
}

fn request_hotkey(
    tx: &mpsc::Sender<HotkeyRequest>,
    change: HotkeyChange,
) -> Result<(), String> {
    let (done, result) = mpsc::sync_channel(1);
    tx.send(HotkeyRequest { change, done })
        .map_err(|_| "the shortcut listener is not running".to_string())?;
    result
        .recv_timeout(HOTKEY_REBIND_TIMEOUT)
        .map_err(|_| "the shortcut listener did not answer".to_string())?
}

fn dispatch_configure_hotkey(deps: &Arc<DaemonDeps>) -> ResidentReply {
    let opened = match &deps.hotkey_tx {
        Some(tx) => request_hotkey(tx, HotkeyChange::Configure),
        None => Err("global shortcuts are turned off".to_string()),
    };
    match opened {
        Ok(()) => ResidentReply::Status {
            status: deps.status(),
        },
        Err(err) => ResidentReply::Error {
            code: "hotkey_unavailable".to_string(),
            message: format!("Could not open the shortcut dialog: {err}."),
        },
    }
}

fn dispatch_set_hotkey(deps: &Arc<DaemonDeps>, hotkey: &str) -> ResidentReply {
    let set = match dictate_binding(hotkey) {
        Ok(set) => set,
        Err(message) => {
            return ResidentReply::Error {
                code: "invalid_hotkey".to_string(),
                message,
            }
        }
    };
    let rebind = |set: BindingSet| match &deps.hotkey_tx {
        Some(tx) => request_hotkey(tx, HotkeyChange::Bind(set)),
        None => Ok(()), // Persisted for the next start with shortcuts on.
    };
    let guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
    let (previous, previous_error) = {
        let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        (st.config.hotkey.clone(), st.hotkey_error.clone())
    };
    if let Err(err) = rebind(set) {
        return ResidentReply::Error {
            code: "hotkey_unavailable".to_string(),
            message: format!("Could not register this shortcut ({err}). {previous} is unchanged."),
        };
    }
    let set_error = |error| {
        let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        st.hotkey_error = error;
    };
    if deps.hotkey_tx.is_some() {
        set_error(None);
    }
    let reply = update_config(deps, &guard, |c| c.hotkey = hotkey.to_string());
    if matches!(reply, ResidentReply::Error { .. }) {
        let _ = dictate_binding(&previous).and_then(rebind);
        set_error(previous_error);
    }
    reply
}

/// Checks up front that takes can be exported to `dir`.
fn check_export_dir(dir: &Path) -> Result<(), String> {
    if !dir.is_absolute() || !dir.is_dir() {
        return Err(format!("{} is not an existing folder", dir.display()));
    }
    let probe = dir.join(format!(".starling-{}", uuid::Uuid::new_v4().simple()));
    std::fs::write(&probe, b"")
        .and_then(|()| std::fs::remove_file(&probe))
        .map_err(|e| format!("Starling cannot write to {}: {e}", dir.display()))
}

fn start_download(deps: &Arc<DaemonDeps>, entry: EngineModelEntry) -> ResidentReply {
    if entry.download.is_empty() {
        return ResidentReply::Error {
            code: "download_unavailable".to_string(),
            message: format!(
                "no download is published for {}; choose a local checkpoint instead",
                entry.label
            ),
        };
    }
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        let running = state
            .downloads
            .get(entry.id)
            .is_some_and(|d| matches!(d.install, ModelInstallDto::Downloading { .. }));
        if !running && resolve_model_path(&entry, &deps.models_dir, &state.config).is_none() {
            let install = ModelInstallDto::Downloading {
                done: 0,
                total: total_bytes(entry.download),
            };
            let spawned = {
                let (deps, entry, cancel) = (deps.clone(), entry.clone(), cancel.clone());
                std::thread::Builder::new()
                    .name("starling-model-download".into())
                    .spawn(move || run_download(&deps, &entry, &cancel))
            };
            if let Err(err) = spawned {
                return ResidentReply::Error {
                    code: "download_failed".to_string(),
                    message: format!("could not start the download: {err}"),
                };
            }
            state.downloads.insert(
                entry.id,
                Download {
                    cancel,
                    install: install.clone(),
                },
            );
            state.broadcast_install(&deps.engine, entry.id, install);
        }
    }
    deps.models_reply()
}

/// Stops a running download. Returns whether there was one.
fn stop_download(deps: &Arc<DaemonDeps>, model_id: &str) -> bool {
    let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(download) = state.downloads.remove(model_id) else {
        return false;
    };
    download.cancel.store(true, Ordering::Relaxed);
    state.broadcast_install(&deps.engine, model_id, ModelInstallDto::NotInstalled);
    matches!(download.install, ModelInstallDto::Downloading { .. })
}

fn run_download(deps: &Arc<DaemonDeps>, entry: &EngineModelEntry, cancel: &Arc<AtomicBool>) {
    let total = total_bytes(entry.download);
    // Applies only while this worker's download is still the current one.
    let report = |install: ModelInstallDto| {
        let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        match state.downloads.get_mut(entry.id) {
            Some(d) if Arc::ptr_eq(&d.cancel, cancel) => d.install = install.clone(),
            _ => return,
        }
        state.broadcast_install(&deps.engine, entry.id, install);
    };
    let last = std::cell::Cell::new(None::<Instant>);
    let progress = |done| {
        if last.get().is_none_or(|at| at.elapsed() >= DOWNLOAD_EVENT_INTERVAL) {
            last.set(Some(Instant::now()));
            report(ModelInstallDto::Downloading { done, total });
        }
    };
    match download(entry.download, &deps.models_dir, &progress, cancel) {
        Ok(()) => {}
        Err(DownloadError::Cancelled) => return,
        Err(err) => {
            log::warn!("download of {} failed: {err}", entry.id);
            return report(ModelInstallDto::Failed {
                message: err.to_string(),
            });
        }
    }
    let guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
    let select = {
        let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        let current = state
            .downloads
            .get(entry.id)
            .is_some_and(|d| Arc::ptr_eq(&d.cancel, cancel));
        if !current {
            return;
        }
        state.downloads.remove(entry.id);
        state.broadcast_install(&deps.engine, entry.id, ModelInstallDto::Installed);
        // A download must leave Starling able to dictate: select this model
        // unless the current selection already works.
        !state
            .config
            .active_model_id
            .as_deref()
            .and_then(find_catalog_entry)
            .is_some_and(|e| resolve_model_path(&e, &deps.models_dir, &state.config).is_some())
    };
    let reply = update_config(deps, &guard, |c| {
        if select {
            c.active_model_id = Some(entry.id.to_string());
        }
    });
    if let ResidentReply::Error { message, .. } = reply {
        log::warn!("could not select {}: {message}", entry.id);
    }
}

fn dispatch_set_mode(deps: &Arc<DaemonDeps>, mode: DictationMode) -> ResidentReply {
    let _cfg_guard = deps.config_mu.lock().unwrap_or_else(PoisonError::into_inner);
    let candidate = {
        let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        let mut c = st.config.clone();
        c.mode = mode;
        c
    };
    if let Err(err) = candidate.save(&deps.data_dir) {
        return ResidentReply::Error {
            code: "persist_failed".to_string(),
            message: err,
        };
    }
    let event = Announcement::ModeChanged {
        mode: mode.as_str().to_string(),
    };
    let _ = deps.announcer.emit(&event);
    let last_avail = deps.delivery.last_dictation.peek().is_some();
    let models_count = count_installed_asr_models(&deps.models_dir, &candidate);
    let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
    state.config = candidate;
    state.broadcast(ResidentEvent::ModeChanged { mode });
    state.broadcast(ResidentEvent::Announcement {
        message: event.message(),
        priority: "polite".to_string(),
    });
    let status = state.status_snapshot(last_avail, &deps.engine, models_count);
    state.broadcast(ResidentEvent::StateChanged { status });
    ResidentReply::Ack {
        ok: true,
        message: Some(format!("mode set to {}", mode.as_str())),
    }
}

fn dispatch_paste_last(deps: &Arc<DaemonDeps>) -> ResidentReply {
    let clipboard = (deps.clipboard_factory)();
    match deps.delivery.paste_last(clipboard.as_ref(), deps.allow_unverified) {
        Ok(outcome) => {
            let ann = Announcement::Delivered {
                chars: outcome.delivered_text.chars().count(),
            };
            let _ = deps.announcer.emit(&ann);
            let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
            state.broadcast(ResidentEvent::DeliveryResult {
                ok: true,
                evidence: Some(outcome.evidence),
                paste_chord: outcome.used_paste_chord.map(|c| c.label().to_string()),
                clipboard_restored: outcome.clipboard_restored,
                error: None,
            });
            ResidentReply::Ack {
                ok: true,
                message: Some("pasted last dictation".to_string()),
            }
        }
        Err(err) => {
            let msg = err.message();
            let _ = deps.announcer.emit(&Announcement::DeliveryFailed {
                reason: msg.clone(),
            });
            let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
            state.broadcast(ResidentEvent::DeliveryResult {
                ok: false,
                evidence: None,
                paste_chord: None,
                clipboard_restored: None,
                error: Some(msg.clone()),
            });
            ResidentReply::Error {
                code: err.code().to_string(),
                message: msg,
            }
        }
    }
}

fn dispatch_reprocess(
    deps: &Arc<DaemonDeps>,
    capture_id: &str,
    model_id_override: Option<&str>,
    mode_override: Option<DictationMode>,
    tier_override: Option<CleanupTier>,
) -> ResidentReply {
    let pcm_16k = match deps.store.load_audio_16k(capture_id) {
        Ok(pcm) => pcm,
        Err(err) => {
            return ResidentReply::Error {
                code: "audio_load_failed".to_string(),
                message: err,
            };
        }
    };

    let (default_model, backend_pref, config, mode, tier, dictionary) = {
        let state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        (
            state.config.active_model_id.clone(),
            state.config.backend.clone(),
            state.config.clone(),
            mode_override.unwrap_or(state.config.mode),
            tier_override.unwrap_or(state.config.cleanup_tier),
            state.config.dictionary.clone(),
        )
    };

    let target_model = model_id_override
        .map(str::to_string)
        .or(default_model)
        .ok_or_else(|| "no model selected".to_string());
    let model_id = match target_model {
        Ok(id) => id,
        Err(message) => {
            return ResidentReply::Error {
                code: "model_unavailable".to_string(),
                message,
            };
        }
    };
    let Some(entry) = find_catalog_entry(&model_id) else {
        return ResidentReply::Error {
            code: "unknown_model".to_string(),
            message: format!("unknown model {model_id:?}"),
        };
    };
    if entry.family == "silero-vad" {
        return ResidentReply::Error {
            code: "invalid_model".to_string(),
            message: "silero-vad cannot be used for ASR reprocessing".to_string(),
        };
    }
    let Some(model_path) = resolve_model_path(&entry, &deps.models_dir, &config) else {
        return ResidentReply::Error {
            code: "model_not_installed".to_string(),
            message: format!("model {model_id} is not installed"),
        };
    };

    let lease = match deps.engine.acquire(&model_id, &model_path, backend_pref) {
        Ok(l) => l,
        Err(err) => {
            return ResidentReply::Error {
                code: "model_load_failed".to_string(),
                message: err,
            };
        }
    };
    let cancel = CancelToken::new();
    if deps.shutdown.load(Ordering::SeqCst) {
        cancel.cancel();
    }
    let raw_text = match lease.transcribe(&pcm_16k, mode, config.language.clone(), &cancel) {
        Ok(t) => t,
        Err(err) => {
            return ResidentReply::Error {
                code: "transcribe_failed".to_string(),
                message: err,
            };
        }
    };
    let backend = lease.backend.clone();
    drop(lease);

    let p_cancel = ProcessingCancelToken::new();
    if deps.shutdown.load(Ordering::SeqCst) {
        p_cancel.cancel();
    }
    let cleanup = run_cleanup(
        &raw_text,
        tier,
        &dictionary,
        mode,
        config.language.as_deref(),
        &deps.cleanup_cfg,
        &p_cancel,
    );
    match deps
        .store
        .record_reprocess(capture_id, &model_id, &backend, mode.as_str(), &cleanup)
    {
        Ok(take) => {
            let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
            state.broadcast(ResidentEvent::CleanupResult {
                capture_id: capture_id.to_string(),
                requested_tier: cleanup.requested_tier,
                used_tier: cleanup.used_tier,
                fallback_reason: cleanup.fallback_reason.clone(),
            });
            state.broadcast(ResidentEvent::HistoryUpdated {
                capture_id: capture_id.to_string(),
                action: "reprocessed".to_string(),
            });
            ResidentReply::Reprocessed {
                take,
                text: cleanup.selected_text,
                tier_used: cleanup.used_tier,
                fallback_reason: cleanup.fallback_reason,
            }
        }
        Err(err) => ResidentReply::Error {
            code: "persist_failed".to_string(),
            message: err,
        },
    }
}

fn append_engine_diagnostics(deps: &Arc<DaemonDeps>, lines: &mut Vec<CheckLine>) {
    let eng = deps.engine.status();
    let (config, vad_backend, active_id) = {
        let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        (
            st.config.clone(),
            st.vad_backend.clone(),
            st.config.active_model_id.clone(),
        )
    };
    let selected_installed = active_id
        .as_deref()
        .and_then(find_catalog_entry)
        .is_some_and(|e| resolve_model_path(&e, &deps.models_dir, &config).is_some());

    lines.push(CheckLine {
        topic: "Inference engine".to_string(),
        verdict: if eng.loaded {
            Verdict::Ok
        } else if selected_installed {
            Verdict::Info
        } else {
            Verdict::Missing
        },
        summary: if eng.loaded {
            format!(
                "pure-Rust starling-engine (zero GGML) active on {} ({}), model {}, preference {}.",
                eng.backend,
                eng.device.as_deref().unwrap_or("default"),
                eng.model_id.as_deref().unwrap_or("unknown"),
                config.backend.as_str()
            )
        } else if selected_installed {
            format!(
                "pure-Rust starling-engine ready (demand-loaded, zero GGML); selected model {} is installed (preference: {}).",
                active_id.as_deref().unwrap_or("none"),
                config.backend.as_str()
            )
        } else {
            format!(
                "Selected pure-Rust model ({}) is not installed.",
                active_id.as_deref().unwrap_or("none")
            )
        },
        fix: (!selected_installed).then(|| {
            "Download a model in Starling under Models, or run `starling install-model cohere2-nano`.".to_string()
        }),
    });
    lines.push(CheckLine {
        topic: "Voice activity detection".to_string(),
        verdict: if vad_backend == "silero-vad-v5" {
            Verdict::Ok
        } else {
            Verdict::Limited
        },
        summary: if vad_backend == "silero-vad-v5" {
            "Pure-Rust Silero VAD v5 active (manual hold/toggle always preserved).".to_string()
        } else {
            "Silero VAD weights not installed; using energy fallback (manual hold/toggle preserved).".to_string()
        },
        fix: (vad_backend != "silero-vad-v5").then(|| {
            "Install Silero VAD v5 weights via `starling install-model silero-vad <path>`.".to_string()
        }),
    });
    let (store_ok, store_msg) = deps.store.health_summary();
    lines.push(CheckLine {
        topic: "History store".to_string(),
        verdict: if store_ok { Verdict::Ok } else { Verdict::Missing },
        summary: store_msg,
        fix: None,
    });
    let probe = crate::gpu_probe::cached_gpu_probe();
    lines.push(CheckLine {
        topic: "GPU probe".to_string(),
        verdict: if probe.available {
            Verdict::Ok
        } else if probe.error.is_some() {
            Verdict::Limited
        } else {
            Verdict::Info
        },
        summary: if probe.available {
            format!(
                "isolated GPU probe passed: {} ({})",
                probe.backend,
                probe.device.as_deref().unwrap_or("unknown device")
            )
        } else if let Some(err) = &probe.error {
            format!("GPU probe fell back to CPU SIMD: {err}")
        } else {
            "no GPU adapter detected; running on pure-Rust CPU SIMD.".to_string()
        },
        fix: None,
    });
}

fn busy_reply() -> ResidentReply {
    ResidentReply::Error {
        code: "busy".to_string(),
        message: "another dictation take is currently active or finishing".to_string(),
    }
}

fn audio_unavailable_reply() -> ResidentReply {
    ResidentReply::Error {
        code: "audio_capture_unavailable".to_string(),
        message: "starlingd has no audio capture/engine attached; pass --preview-lifecycle to exercise IPC and pill transitions".to_string(),
    }
}

fn apply_effect(
    deps: &Arc<DaemonDeps>,
    effect: Option<Effect>,
    staged_target: Option<StagedTarget>,
) -> ResidentReply {
    let Some(effect) = effect else {
        return ResidentReply::Ack {
            ok: true,
            message: Some("no state change".to_string()),
        };
    };

    match effect {
        Effect::Start(take) => {
            let (capture_record, app_id, window_title, badge) = if staged_target.is_none() {
                let capture = deps.delivery.capture(true);
                let (app_id, window_title, badge) = match &capture.target {
                    Ok(snap) => {
                        let info = starling_platform::ActiveAppInfo::from_snapshot(snap);
                        let badge = info.badge_label();
                        (info.app_id, info.window_title, badge)
                    }
                    Err(_) => (None, None, None),
                };
                (Some(capture), app_id, window_title, badge)
            } else {
                (None, None, None, None)
            };

            let (stop_tx, stop_rx) = mpsc::channel();
            let cancel = CancelToken::new();
            let preview_cancel = CancelToken::new();
            let processing_cancel = ProcessingCancelToken::new();

            let models_count = deps.models_available();
            let (mode, cleanup_tier, theme, preview_only, status) = {
                let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                state.reap_finished_workers();
                if state.activation.active_take() != Some(take) {
                    return ResidentReply::Status {
                        status: state.status_snapshot(
                            deps.delivery.last_dictation.peek().is_some(),
                            &deps.engine,
                            models_count,
                        ),
                    };
                }
                let preview_only = !state.audio_attached && state.preview_lifecycle;
                if preview_only {
                    state.activation.samples_arrived(take);
                    state.phase = DaemonPhase::Listening;
                } else {
                    // Reserve active_ctx atomically BEFORE spawning worker so concurrent
                    // Stop/Cancel can always signal it.
                    state.phase = DaemonPhase::Starting;
                    state.active_ctx = Some(ActiveTakeContext {
                        take_id: take,
                        cancel: cancel.clone(),
                        preview_cancel: preview_cancel.clone(),
                        processing_cancel: processing_cancel.clone(),
                        stop_tx: stop_tx.clone(),
                        worker: None,
                    });
                }
                state.take_started_at = Some(Instant::now());
                state.active_app_id = app_id;
                state.active_window_title = window_title;
                state.live_preview.clear();
                state.stable_words = 0;
                state.vad_speech_detected = false;
                state.staged_target = staged_target;
                let status = state.status_snapshot(
                    deps.delivery.last_dictation.peek().is_some(),
                    &deps.engine,
                    models_count,
                );
                state.broadcast(ResidentEvent::Announcement {
                    message: Announcement::Listening.message(),
                    priority: "polite".to_string(),
                });
                state.broadcast(ResidentEvent::StateChanged {
                    status: status.clone(),
                });
                (
                    state.config.mode,
                    state.config.cleanup_tier,
                    state.pill_theme,
                    preview_only,
                    status,
                )
            };

            let _ = deps.announcer.emit(&Announcement::Listening);
            deps.send_pill(PillState {
                phase: if preview_only {
                    PillPhase::Listening
                } else {
                    PillPhase::Starting
                },
                mode_badge: mode.as_str().to_string(),
                context_badge: badge.clone(),
                click_through: deps.click_through,
                screen_share_excluded: deps.screen_share_excluded,
                placement_note: deps.placement_note.clone(),
                theme,
                ..Default::default()
            });

            if !preview_only {
                let deps_w = deps.clone();
                let spawn_res = std::thread::Builder::new()
                    .name(format!("starling-take-{take}"))
                    .spawn(move || {
                        run_take_worker(
                            deps_w,
                            take,
                            staged_target,
                            capture_record,
                            mode,
                            cleanup_tier,
                            badge,
                            cancel,
                            preview_cancel,
                            processing_cancel,
                            stop_rx,
                        );
                    });
                match spawn_res {
                    Ok(handle) => {
                        let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                        if st.active_ctx.as_ref().is_some_and(|c| c.take_id == take) {
                            st.active_ctx.as_mut().unwrap().worker = Some(handle);
                        } else {
                            // Already cancelled/finished while spawning — let reaper join it.
                            st.finished_workers.push(handle);
                        }
                    }
                    Err(err) => {
                        let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                        if st.active_ctx.as_ref().is_some_and(|c| c.take_id == take) {
                            st.active_ctx = None;
                        }
                        st.activation.start_failed(take);
                        st.phase = DaemonPhase::Idle;
                        st.take_started_at = None;
                        st.staged_target = None;
                        return ResidentReply::Error {
                            code: "spawn_failed".to_string(),
                            message: format!("failed to spawn capture worker: {err}"),
                        };
                    }
                }
            }

            ResidentReply::Status { status }
        }
        Effect::Finish(take) => {
            let _ = deps.announcer.emit(&Announcement::RecordingStopped);
            let models_count = deps.models_available();
            let last_avail = deps.delivery.last_dictation.peek().is_some();
            let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
            if state.active_ctx.as_ref().is_some_and(|c| c.take_id == take) {
                let ctx = state.active_ctx.as_ref().unwrap();
                // Cancel any in-flight preview immediately on Stop so trailing audio isn't held.
                ctx.preview_cancel.cancel();
                let _ = ctx.stop_tx.send(());
                // Retain `active_ctx` through Processing / Delivering so Cancel and Shutdown still work!
                state.phase = DaemonPhase::Processing;
                let s = state.status_snapshot(last_avail, &deps.engine, models_count);
                state.broadcast(ResidentEvent::StateChanged { status: s.clone() });
                ResidentReply::Status { status: s }
            } else {
                // Preview-lifecycle path returns immediately to Idle.
                state.phase = DaemonPhase::Idle;
                state.take_started_at = None;
                state.staged_target = None;
                let s = state.status_snapshot(last_avail, &deps.engine, models_count);
                state.broadcast(ResidentEvent::StateChanged { status: s.clone() });
                drop(state);
                deps.hide_pill();
                ResidentReply::Status { status: s }
            }
        }
        Effect::Cancel(take, reason) => {
            let ann = Announcement::Cancelled {
                reason: reason.describe().to_string(),
            };
            let _ = deps.announcer.emit(&ann);
            let models_count = deps.models_available();
            let last_avail = deps.delivery.last_dictation.peek().is_some();
            let cancelled_status = {
                let mut state = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                if state.active_ctx.as_ref().is_some_and(|c| c.take_id == take) {
                    let ctx = state.active_ctx.as_ref().unwrap();
                    ctx.cancel.cancel();
                    ctx.preview_cancel.cancel();
                    ctx.processing_cancel.cancel();
                    let _ = ctx.stop_tx.send(());
                }
                state.live_preview.clear();
                state.stable_words = 0;
                state.phase = DaemonPhase::Cancelled;
                state.take_started_at = None;
                state.staged_target = None;
                let cancelled = state.status_snapshot(last_avail, &deps.engine, models_count);
                state.broadcast(ResidentEvent::Announcement {
                    message: ann.message(),
                    priority: "polite".to_string(),
                });
                state.broadcast(ResidentEvent::StateChanged {
                    status: cancelled.clone(),
                });
                state.phase = DaemonPhase::Idle;
                let idle = state.status_snapshot(last_avail, &deps.engine, models_count);
                state.broadcast(ResidentEvent::StateChanged { status: idle });
                cancelled
            };
            deps.hide_pill();
            ResidentReply::Status {
                status: cancelled_status,
            }
        }
        Effect::Listening(_take) => ResidentReply::Status {
            status: deps.status(),
        },
    }
}

/// Coalesced single-slot live preview runner that NEVER cold-loads models and
/// NEVER blocks microphone draining or Stop.
struct PreviewHandle {
    pending: Arc<Mutex<Option<Vec<f32>>>>,
    thread: Option<JoinHandle<()>>,
    cancel: CancelToken,
}

impl PreviewHandle {
    fn spawn(
        deps: Arc<DaemonDeps>,
        take_id: u64,
        mode: DictationMode,
        language: Option<String>,
        cancel: CancelToken,
    ) -> Self {
        let pending: Arc<Mutex<Option<Vec<f32>>>> = Arc::new(Mutex::new(None));
        let p_clone = pending.clone();
        let c_clone = cancel.clone();
        let thread = std::thread::Builder::new()
            .name(format!("starling-preview-{take_id}"))
            .spawn(move || {
                let mut last_text = String::new();
                while !c_clone.is_cancelled() && !deps.shutdown.load(Ordering::SeqCst) {
                    let window = p_clone
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .take();
                    let Some(pcm) = window else {
                        std::thread::sleep(Duration::from_millis(40));
                        continue;
                    };
                    let Ok((model_id, model_path, backend_pref)) = deps.resolve_active_model()
                    else {
                        continue;
                    };
                    // NEVER trigger a cold load from preview!
                    let Some(lease) =
                        deps.engine.try_acquire_loaded(&model_id, &model_path, &backend_pref)
                    else {
                        continue;
                    };
                    let preview_draft = (!last_text.trim().is_empty()).then(|| last_text.clone());
                    if let Ok(text) = lease.transcribe_with_draft(
                        &pcm,
                        mode,
                        language.clone(),
                        preview_draft,
                        &c_clone,
                    ) {
                        if c_clone.is_cancelled() || text.trim().is_empty() {
                            continue;
                        }
                        let stable = compute_stable_words(&last_text, &text);
                        last_text = text.clone();
                        let (stable_tail, live_tail) = split_preview_tail(&text, stable, 80);
                        let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                        // Only publish preview while this exact take is still Listening.
                        if st.phase == DaemonPhase::Listening
                            && st.active_ctx.as_ref().is_some_and(|c| c.take_id == take_id)
                        {
                            st.live_preview = text.clone();
                            st.stable_words = stable;
                            st.broadcast(ResidentEvent::LiveText {
                                text,
                                stable_words: stable,
                            });
                            drop(st);
                            deps.send_pill_preview_text(stable_tail, live_tail);
                        }
                    }
                }
            })
            .ok();
        Self {
            pending,
            thread,
            cancel,
        }
    }

    fn submit(&self, pcm_tail: Vec<f32>) {
        *self.pending.lock().unwrap_or_else(PoisonError::into_inner) = Some(pcm_tail);
    }

    fn stop(mut self) {
        self.cancel.cancel();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Whether `samples` hold anything but digital silence. Even a quiet room is
/// not exactly zero; a muted or blocked microphone is.
fn has_sound(samples: &[f32]) -> bool {
    samples.iter().any(|s| *s != 0.0)
}

#[allow(clippy::too_many_arguments)]
fn run_take_worker(
    deps: Arc<DaemonDeps>,
    take_id: u64,
    staged_target: Option<StagedTarget>,
    capture_record: Option<starling_platform::CaptureRecord>,
    mode: DictationMode,
    cleanup_tier: CleanupTier,
    context_badge: Option<String>,
    cancel: CancelToken,
    preview_cancel: CancelToken,
    processing_cancel: ProcessingCancelToken,
    stop_rx: mpsc::Receiver<()>,
) {
    // Only journal persistent takes (not ephemeral `test` staged checks).
    let journals_dir = if staged_target == Some(StagedTarget::Test) {
        None
    } else {
        Some(deps.store.journals_dir())
    };
    let (input_device, language) = {
        let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        (st.config.input_device.clone(), st.config.language.clone())
    };
    let active_capture: Box<dyn ActiveCapture> = match deps
        .capture_factory
        .start(journals_dir, input_device.as_deref())
    {
        Ok(cap) => cap,
        Err(err) => {
            fail_take(&deps, take_id, &format!("capture start failed: {err}"));
            return;
        }
    };

    if let Some(message) = input_device.and_then(|_| active_capture.route_notice()) {
        log::warn!("{message}");
        let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        st.broadcast(ResidentEvent::Announcement {
            message,
            priority: "polite".to_string(),
        });
    }

    // Opt-in dB-space smootherstep media ducking via daemon-owned serialized controller.
    let duck_cfg = {
        let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        (
            st.config.duck_media_during_recording,
            st.config.duck_attenuation_db,
        )
    };
    let duck_started = if duck_cfg.0 {
        deps.duck.begin_take(duck_cfg.1);
        true
    } else {
        false
    };
    struct DuckGuard {
        duck: Arc<DuckController>,
        active: bool,
    }
    impl DuckGuard {
        fn finish(&mut self) {
            if self.active {
                self.active = false;
                self.duck.end_take();
            }
        }
    }
    impl Drop for DuckGuard {
        fn drop(&mut self) {
            if self.active {
                self.active = false;
                self.duck.end_take();
            }
        }
    }
    let mut duck_guard = DuckGuard {
        duck: deps.duck.clone(),
        active: duck_started,
    };

    let sample_rate = active_capture.sample_rate();
    let mut vad = deps.build_vad();
    {
        let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        st.vad_backend = vad.backend_name().to_string();
    }

    let mut pill_state = PillState {
        phase: PillPhase::Listening,
        mode_badge: mode.as_str().to_string(),
        context_badge: context_badge.clone(),
        click_through: deps.click_through,
        screen_share_excluded: deps.screen_share_excluded,
        placement_note: deps.placement_note.clone(),
        theme: deps
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pill_theme,
        ..Default::default()
    };

    let preview = PreviewHandle::spawn(
        deps.clone(),
        take_id,
        mode,
        language.clone(),
        preview_cancel.clone(),
    );

    let silent_mic = InputProblem::Silent {
        device: active_capture
            .device()
            .unwrap_or_else(|| "Your microphone".to_string()),
    };
    let mut heard = false;
    let mut silence_reported = false;
    let mut accumulated_16k: Vec<f32> = Vec::new();
    let mut last_preview_at = Instant::now();
    let mut last_vad_reported = false;
    let mut device_fault: Option<String> = None;
    let mut cancelled = false;

    loop {
        if cancel.is_cancelled() || deps.shutdown.load(Ordering::SeqCst) {
            cancelled = true;
            break;
        }

        // Poll capture device faults so dead microphones don't hang in Listening.
        if let Some(fault) = active_capture.capture_fault() {
            if fault.is_fatal() {
                device_fault = Some(fault.message().to_string());
                log::warn!("fatal capture fault on take {take_id}: {}", fault.message());
                break;
            }
        }

        // Advance activation deadlines (e.g. 5 s mic-stall timeout).
        let tick_effect = deps
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .activation
            .tick(Instant::now());
        if let Some(Effect::Cancel(_, reason)) = tick_effect {
            log::warn!("take {take_id} cancelled by activation tick: {}", reason.describe());
            cancelled = true;
            break;
        }

        let chunks = active_capture.drain_chunks();
        let mut tick_levels = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let chunk_16k = match to_16k_mono(&chunk, sample_rate) {
                Ok(c) => c,
                Err(err) => {
                    log::warn!("resample failed on take {take_id}: {err}");
                    continue;
                }
            };
            if !chunk_16k.is_empty() && accumulated_16k.is_empty() {
                let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                if st.activation.samples_arrived(take_id).is_some() {
                    st.phase = DaemonPhase::Listening;
                    let models_count = count_installed_asr_models(&deps.models_dir, &st.config);
                    let status = st.status_snapshot(
                        deps.delivery.last_dictation.peek().is_some(),
                        &deps.engine,
                        models_count,
                    );
                    st.broadcast(ResidentEvent::StateChanged { status });
                }
            }
            let step = vad.process_16k(&chunk_16k);
            accumulated_16k.extend_from_slice(&chunk_16k);
            heard |= has_sound(&chunk_16k);
            if !heard && !silence_reported && accumulated_16k.len() >= SILENCE_WARNING_SAMPLES {
                silence_reported = true;
                log::warn!("take {take_id}: {}", silent_mic.message());
                pill_state.detail = Some("No sound from the microphone".to_string());
                let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                st.broadcast(ResidentEvent::Error {
                    code: "microphone_silent".to_string(),
                    message: format!("{} {}", silent_mic.message(), silent_mic.recovery()),
                });
            } else if heard {
                pill_state.detail = None;
            }

            pill_state.push_level(step.level);
            pill_state.elapsed_ms = active_capture.elapsed().as_millis() as u64;
            tick_levels.push(step.level);

            let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
            st.broadcast(ResidentEvent::AudioLevel {
                level: step.level,
                elapsed_ms: pill_state.elapsed_ms,
            });
            if step.speech_detected != last_vad_reported || !step.events.is_empty() {
                last_vad_reported = step.speech_detected;
                st.vad_speech_detected = step.speech_detected;
                st.broadcast(ResidentEvent::VadState {
                    speech_detected: step.speech_detected,
                    probability: step.probability,
                });
            }
        }
        if !tick_levels.is_empty() {
            deps.send_pill_audio_levels(tick_levels, pill_state.elapsed_ms, pill_state.detail.clone());
        }

        if accumulated_16k.len() >= LIVE_PREVIEW_MIN_SAMPLES
            && last_preview_at.elapsed() >= LIVE_PREVIEW_INTERVAL
        {
            last_preview_at = Instant::now();
            let tail_start = accumulated_16k.len().saturating_sub(LIVE_PREVIEW_WINDOW_SAMPLES);
            preview.submit(accumulated_16k[tail_start..].to_vec());
        }

        match stop_rx.recv_timeout(CAPTURE_TICK_INTERVAL) {
            Ok(()) => break,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                // Treat disconnected stop channel as cancellation — NEVER accidental Stop/delivery.
                cancelled = true;
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
        }
    }

    preview.stop();

    if cancelled || cancel.is_cancelled() || deps.shutdown.load(Ordering::SeqCst) {
        duck_guard.finish();
        let report = match active_capture.stop() {
            Ok(take) => take.journal,
            Err(starling_dictation::recorder::RecorderError::QuiesceTimeout { journal, .. }) => {
                journal
            }
            Err(_) => None,
        };
        deps.store.discard_cancelled_journal(report.as_ref());
        finish_idle(&deps, take_id, None);
        return;
    }

    let _ = vad.flush();
    // Restore ducked media smoothly off the critical path as soon as recording stops.
    duck_guard.finish();
    // Stop capture and drain remaining tail — ALWAYS transcribe full buffer even
    // if VAD never triggered (preserves manual hold/toggle for quiet speech!).
    let (tail_samples, journal_report, stop_fault) = match active_capture.stop() {
        Ok(take) => (take.audio.samples, take.journal, take.device_fault),
        Err(starling_dictation::recorder::RecorderError::QuiesceTimeout {
            audio, journal, ..
        }) => (
            audio.samples,
            journal,
            Some("capture quiesce timed out".to_string()),
        ),
        Err(starling_dictation::recorder::RecorderError::Empty) => {
            finish_idle(&deps, take_id, None);
            return;
        }
        Err(err) => {
            fail_take(&deps, take_id, &format!("capture stop failed: {err}"));
            return;
        }
    };
    let final_device_fault = device_fault.or(stop_fault);

    if !tail_samples.is_empty() {
        if let Ok(tail_16k) = to_16k_mono(&tail_samples, sample_rate) {
            heard |= has_sound(&tail_16k);
            accumulated_16k.extend_from_slice(&tail_16k);
        }
    }

    if accumulated_16k.is_empty() {
        deps.store.discard_cancelled_journal(journal_report.as_ref());
        finish_idle(&deps, take_id, None);
        return;
    }

    if !heard {
        // The model would make up words for this.
        deps.store.discard_cancelled_journal(journal_report.as_ref());
        let reason = format!("{} {}", silent_mic.message(), silent_mic.recovery());
        fail_take(&deps, take_id, &reason);
        return;
    }

    pill_state.phase = PillPhase::Processing;
    deps.send_pill(pill_state.clone());
    let _ = deps.announcer.emit(&Announcement::Processing);

    let (model_id, model_path, backend_pref) = match deps.resolve_active_model() {
        Ok(v) => v,
        Err(err) => {
            deps.store.discard_cancelled_journal(journal_report.as_ref());
            fail_take(&deps, take_id, &err);
            return;
        }
    };
    let lease = match deps.engine.acquire(&model_id, &model_path, backend_pref) {
        Ok(l) => l,
        Err(err) => {
            deps.store.discard_cancelled_journal(journal_report.as_ref());
            fail_take(&deps, take_id, &format!("model load failed: {err}"));
            return;
        }
    };
    let backend_name = lease.backend.clone();
    let preview_draft = {
        let st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        (!st.live_preview.trim().is_empty()).then(|| st.live_preview.clone())
    };
    let raw_text = match lease.transcribe_with_draft(
        &accumulated_16k,
        mode,
        language.clone(),
        preview_draft,
        &cancel,
    ) {
        Ok(t) => t,
        Err(err) => {
            if cancel.is_cancelled() || deps.shutdown.load(Ordering::SeqCst) {
                deps.store.discard_cancelled_journal(journal_report.as_ref());
                finish_idle(&deps, take_id, None);
                return;
            }
            fail_take(&deps, take_id, &format!("transcription failed: {err}"));
            return;
        }
    };
    drop(lease);

    if cancel.is_cancelled() || deps.shutdown.load(Ordering::SeqCst) {
        deps.store.discard_cancelled_journal(journal_report.as_ref());
        finish_idle(&deps, take_id, None);
        return;
    }

    let dictionary = deps
        .shared
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .config
        .dictionary
        .clone();
    let cleanup = run_cleanup(
        &raw_text,
        cleanup_tier,
        &dictionary,
        mode,
        language.as_deref(),
        &deps.cleanup_cfg,
        &processing_cancel,
    );

    if cancel.is_cancelled() || deps.shutdown.load(Ordering::SeqCst) {
        deps.store.discard_cancelled_journal(journal_report.as_ref());
        finish_idle(&deps, take_id, None);
        return;
    }

    // Persist synchronously (durable journal adoption or staging commit, NO FLAC encode yet!).
    let capture_id = if staged_target != Some(StagedTarget::Test) {
        match deps.store.save_take(
            journal_report.as_ref(),
            &accumulated_16k,
            16_000,
            &model_id,
            &backend_name,
            mode.as_str(),
            &cleanup,
            final_device_fault,
        ) {
            Ok(dto) => {
                let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                st.broadcast(ResidentEvent::HistoryUpdated {
                    capture_id: dto.id.clone(),
                    action: "created".to_string(),
                });
                Some(dto.id)
            }
            Err(err) => {
                log::warn!("store_v2 save failed (continuing delivery): {err}");
                if let Some(jr) = journal_report.as_ref() {
                    jr.liveness.release();
                }
                None
            }
        }
    } else {
        None
    };

    if cancel.is_cancelled() || deps.shutdown.load(Ordering::SeqCst) {
        finish_idle(&deps, take_id, None);
        return;
    }

    // Emit final transcript & cleanup metadata before delivery.
    {
        let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        st.last_transcript = Some(cleanup.selected_text.clone());
        st.last_capture_id = capture_id.clone();
        st.live_preview = cleanup.selected_text.clone();
        if let Some(cid) = &capture_id {
            st.broadcast(ResidentEvent::CleanupResult {
                capture_id: cid.clone(),
                requested_tier: cleanup.requested_tier,
                used_tier: cleanup.used_tier,
                fallback_reason: cleanup.fallback_reason.clone(),
            });
        }
        st.broadcast(ResidentEvent::FinalTranscript {
            capture_id: capture_id.clone(),
            staged_target,
            raw_text: cleanup.raw_text.clone(),
            text: cleanup.selected_text.clone(),
            tier_used: cleanup.used_tier,
            fallback_reason: cleanup.fallback_reason.clone(),
            model_id: Some(model_id.clone()),
            mode,
            backend: backend_name,
        });
    }

    // Schedule FLAC compression OFF the delivery critical path!
    let enqueue_compress = |cid: &Option<String>| {
        if let Some(id) = cid {
            let _ = deps.audio_tx.send(AudioJob::Finished(id.clone()));
        }
    };

    // Staged recordings NEVER touch the active window or clipboard.
    if staged_target.is_some() {
        let _ = deps.announcer.emit(&Announcement::Custom {
            message: format!("Transcript ready ({} characters)", cleanup.selected_text.chars().count()),
            priority: AnnouncementPriority::Polite,
        });
        enqueue_compress(&capture_id);
        deps.hide_pill();
        finish_idle(&deps, take_id, Some(DaemonPhase::Delivered));
        return;
    }

    if !cleanup.selected_text.trim().is_empty() {
        if let Some(record) = capture_record {
            if cancel.is_cancelled() || deps.shutdown.load(Ordering::SeqCst) {
                enqueue_compress(&capture_id);
                deps.hide_pill();
                finish_idle(&deps, take_id, None);
                return;
            }
            let models_count = deps.models_available();
            let last_avail = deps.delivery.last_dictation.peek().is_some();
            {
                let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                st.phase = DaemonPhase::Delivering;
                let s = st.status_snapshot(last_avail, &deps.engine, models_count);
                st.broadcast(ResidentEvent::StateChanged { status: s });
            }

            pill_state.phase = PillPhase::Delivering;
            deps.send_pill(pill_state.clone());

            let clipboard = (deps.clipboard_factory)();
            match deps.delivery.deliver(
                &record,
                &cleanup.selected_text,
                capture_id.clone(),
                Some(mode.as_str().to_string()),
                deps.allow_unverified,
                Some(clipboard.as_ref()),
            ) {
                Ok(outcome) => {
                    let ann = Announcement::Delivered {
                        chars: outcome.delivered_text.chars().count(),
                    };
                    let _ = deps.announcer.emit(&ann);
                    let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                    st.broadcast(ResidentEvent::DeliveryResult {
                        ok: true,
                        evidence: Some(outcome.evidence),
                        paste_chord: outcome.used_paste_chord.map(|c| c.label().to_string()),
                        clipboard_restored: outcome.clipboard_restored,
                        error: None,
                    });
                    drop(st);
                    pill_state.phase = PillPhase::Delivered;
                    deps.send_pill(pill_state);
                    enqueue_compress(&capture_id);
                    finish_idle(&deps, take_id, Some(DaemonPhase::Delivered));
                }
                Err(err) => {
                    let msg = err.message();
                    let _ = deps.announcer.emit(&Announcement::DeliveryFailed {
                        reason: msg.clone(),
                    });
                    let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
                    st.broadcast(ResidentEvent::DeliveryResult {
                        ok: false,
                        evidence: None,
                        paste_chord: None,
                        clipboard_restored: None,
                        error: Some(msg.clone()),
                    });
                    drop(st);
                    pill_state.phase = PillPhase::Failed;
                    pill_state.detail = Some(msg);
                    deps.send_pill(pill_state);
                    enqueue_compress(&capture_id);
                    finish_idle(&deps, take_id, Some(DaemonPhase::Failed));
                }
            }
            return;
        }
    }

    enqueue_compress(&capture_id);
    deps.hide_pill();
    finish_idle(&deps, take_id, None);
}

fn finish_idle(deps: &Arc<DaemonDeps>, take_id: u64, intermediate: Option<DaemonPhase>) {
    if intermediate.is_none() {
        deps.hide_pill();
    }
    let last_avail = deps.delivery.last_dictation.peek().is_some();
    let models_count = deps.models_available();
    let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
    // Only the owning worker may clear `active_ctx` and reset phase.
    let owns_ctx = st.active_ctx.as_ref().is_some_and(|c| c.take_id == take_id);
    if !owns_ctx {
        return;
    }
    if let Some(ctx) = st.active_ctx.take() {
        if let Some(w) = ctx.worker {
            st.finished_workers.push(w);
        }
    }
    if st.activation.active_take() == Some(take_id) {
        st.activation.start_failed(take_id);
    }
    st.take_started_at = None;
    st.staged_target = None;
    if let Some(phase) = intermediate {
        st.phase = phase;
        let s = st.status_snapshot(last_avail, &deps.engine, models_count);
        st.broadcast(ResidentEvent::StateChanged { status: s });
    }
    st.phase = DaemonPhase::Idle;
    let idle = st.status_snapshot(last_avail, &deps.engine, models_count);
    st.broadcast(ResidentEvent::StateChanged { status: idle });
}

fn fail_take(deps: &Arc<DaemonDeps>, take_id: u64, reason: &str) {
    let ann = Announcement::Error {
        message: reason.to_string(),
    };
    let _ = deps.announcer.emit(&ann);
    let last_avail = deps.delivery.last_dictation.peek().is_some();
    let models_count = deps.models_available();
    let theme = {
        let mut st = deps.shared.lock().unwrap_or_else(PoisonError::into_inner);
        let owns_ctx = st.active_ctx.as_ref().is_some_and(|c| c.take_id == take_id);
        if !owns_ctx {
            return;
        }
        if let Some(ctx) = st.active_ctx.take() {
            if let Some(w) = ctx.worker {
                st.finished_workers.push(w);
            }
        }
        if st.activation.active_take() == Some(take_id) {
            st.activation.start_failed(take_id);
        }
        st.phase = DaemonPhase::Failed;
        st.take_started_at = None;
        st.staged_target = None;
        st.broadcast(ResidentEvent::Error {
            code: "take_failed".to_string(),
            message: reason.to_string(),
        });
        st.broadcast(ResidentEvent::Announcement {
            message: ann.message(),
            priority: "assertive".to_string(),
        });
        let failed = st.status_snapshot(last_avail, &deps.engine, models_count);
        st.broadcast(ResidentEvent::StateChanged { status: failed });
        st.phase = DaemonPhase::Idle;
        let idle = st.status_snapshot(last_avail, &deps.engine, models_count);
        st.broadcast(ResidentEvent::StateChanged { status: idle });
        st.pill_theme
    };
    deps.send_pill(PillState {
        phase: PillPhase::Failed,
        detail: Some(reason.to_string()),
        theme,
        ..Default::default()
    });
}

#[cfg(test)]
mod pill_state_tests {
    use super::*;

    #[test]
    fn pill_messages_preserve_preview_waveform_and_monotonic_clock() {
        let mut active: Option<ActivePill> = None;
        let t0 = Instant::now();

        // Start recording.
        apply_pill_message(
            &mut active,
            PillMessage::SetState {
                state: PillState {
                    phase: PillPhase::Starting,
                    mode_badge: "Direct".to_string(),
                    ..Default::default()
                },
                dismiss_after: None,
            },
            t0,
        );
        assert_eq!(active.as_ref().unwrap().state.phase, PillPhase::Starting);

        // First audio chunk promotes Starting -> Listening and populates waveform.
        let t1 = t0 + Duration::from_millis(120);
        apply_pill_message(
            &mut active,
            PillMessage::AudioLevels {
                levels: vec![0.4, 0.7],
                elapsed_ms: 120,
                detail: None,
            },
            t1,
        );
        let s1 = &active.as_ref().unwrap().state;
        assert_eq!(s1.phase, PillPhase::Listening);
        assert_eq!(s1.waveform.last().copied(), Some(0.7));
        let ft1 = s1.frame_time_s;
        assert!(ft1 > 0.0);

        // Streaming preview arrives: must NOT wipe waveform or reset animation clock.
        let t2 = t0 + Duration::from_millis(950);
        apply_pill_message(
            &mut active,
            PillMessage::PreviewText {
                stable_preview: "hello".to_string(),
                live_preview: "world".to_string(),
            },
            t2,
        );
        let s2 = &active.as_ref().unwrap().state;
        assert_eq!(s2.stable_preview, "hello");
        assert_eq!(s2.live_preview, "world");
        assert_eq!(s2.waveform.last().copied(), Some(0.7));
        assert!(s2.frame_time_s > ft1);
        let ft2 = s2.frame_time_s;

        // Next audio chunk arrives: must NOT wipe preview text (no compact<->expanded flicker!).
        let t3 = t0 + Duration::from_millis(1030);
        apply_pill_message(
            &mut active,
            PillMessage::AudioLevels {
                levels: vec![0.25],
                elapsed_ms: 1030,
                detail: None,
            },
            t3,
        );
        let s3 = &active.as_ref().unwrap().state;
        assert_eq!(s3.stable_preview, "hello");
        assert_eq!(s3.live_preview, "world");
        assert_eq!(s3.waveform.last().copied(), Some(0.25));
        assert!(s3.frame_time_s > ft2);
        let ft3 = s3.frame_time_s;

        // Live theme update preserves waveform and preview.
        apply_pill_message(&mut active, PillMessage::SetTheme(PillThemeMode::Light), t3);
        let s4 = &active.as_ref().unwrap().state;
        assert_eq!(s4.theme, PillThemeMode::Light);
        assert_eq!(s4.stable_preview, "hello");
        assert_eq!(s4.waveform.last().copied(), Some(0.25));

        // Transition to Processing preserves preview & monotonic clock.
        let t4 = t0 + Duration::from_millis(1500);
        apply_pill_message(
            &mut active,
            PillMessage::SetState {
                state: PillState {
                    phase: PillPhase::Processing,
                    mode_badge: "Direct".to_string(),
                    theme: PillThemeMode::Light,
                    ..Default::default()
                },
                dismiss_after: None,
            },
            t4,
        );
        let s5 = &active.as_ref().unwrap().state;
        assert_eq!(s5.phase, PillPhase::Processing);
        assert_eq!(s5.stable_preview, "hello");
        assert!(s5.frame_time_s > ft3);
    }

    #[test]
    fn real_take_replaces_timed_settings_preview_cleanly() {
        let mut active: Option<ActivePill> = None;
        let t0 = Instant::now();
        apply_pill_message(
            &mut active,
            PillMessage::SetState {
                state: PillState {
                    phase: PillPhase::Listening,
                    detail: Some("Floating pill preview".to_string()),
                    ..Default::default()
                },
                dismiss_after: Some(PILL_PREVIEW_TTL),
            },
            t0,
        );
        let t1 = t0 + Duration::from_millis(500);
        apply_pill_message(
            &mut active,
            PillMessage::SetState {
                state: PillState {
                    phase: PillPhase::Starting,
                    ..Default::default()
                },
                dismiss_after: None,
            },
            t1,
        );
        let pill = active.as_ref().unwrap();
        assert_eq!(pill.state.phase, PillPhase::Starting);
        assert_eq!(pill.state.detail, None);
        assert_eq!(pill.dismiss_at, None);
        assert_eq!(pill.state.elapsed_ms, 0);
    }

    #[test]
    fn re_enabling_pill_during_recording_restores_visible_state() {
        let mut active: Option<ActivePill> = None;
        let t0 = Instant::now();

        // Start recording with pill enabled, then disable it (hides pill).
        apply_pill_message(
            &mut active,
            PillMessage::SetState {
                state: PillState {
                    phase: PillPhase::Listening,
                    mode_badge: "Direct".to_string(),
                    ..Default::default()
                },
                dismiss_after: None,
            },
            t0,
        );
        assert!(active.is_some());

        apply_pill_message(
            &mut active,
            PillMessage::SetState {
                state: PillState {
                    phase: PillPhase::Hidden,
                    ..Default::default()
                },
                dismiss_after: None,
            },
            t0 + Duration::from_millis(200),
        );
        assert!(active.is_none());

        // Re-enabling mid-recording sends full active recording state, so subsequent
        // audio & preview increments apply cleanly instead of staying hidden.
        let t1 = t0 + Duration::from_millis(500);
        apply_pill_message(
            &mut active,
            PillMessage::SetState {
                state: PillState {
                    phase: PillPhase::Listening,
                    elapsed_ms: 500,
                    mode_badge: "Direct".to_string(),
                    stable_preview: "hello".to_string(),
                    theme: PillThemeMode::HighContrast,
                    ..Default::default()
                },
                dismiss_after: None,
            },
            t1,
        );
        assert!(active.is_some());
        apply_pill_message(
            &mut active,
            PillMessage::AudioLevels {
                levels: vec![0.6],
                elapsed_ms: 600,
                detail: None,
            },
            t1 + Duration::from_millis(100),
        );
        let pill = active.as_ref().unwrap();
        assert_eq!(pill.state.phase, PillPhase::Listening);
        assert_eq!(pill.state.theme, PillThemeMode::HighContrast);
        assert_eq!(pill.state.stable_preview, "hello");
        assert_eq!(pill.state.waveform.last().copied(), Some(0.6));
    }
}
