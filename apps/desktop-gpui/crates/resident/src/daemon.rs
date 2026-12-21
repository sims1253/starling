//! `starlingd` — the lightweight always-on resident daemon (0 MB Electron).
//!
//! Coordinates:
//! - Versioned (`v = 1`) authenticated local IPC (reusing `starling-runtime-host`'s
//!   0700 runtime directory, Unix domain socket + peer credentials, or Windows
//!   named pipe + DACL with a per-user stem).
//! - Exclusive daemon lockfile on Unix preventing concurrent stale-socket races.
//! - Bounded connection threads (`MAX_CONNECTIONS`) joined on graceful shutdown.
//! - Single-take activation state machine (`Toggle`, `Start`, `Stop`, `Cancel`),
//!   re-checking `active_take()` after focus capture to prevent concurrent races.
//! - Focus-safe delivery & explicit `PasteLast`.
//! - Native OS background screen-reader announcements without stealing focus.
//! - Floating recording pill visual projection (`starling-pill`), or honest
//!   headless / GNOME Wayland fallback.
//! - Live RSS tracking reported via `status --json`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use starling_dictation::engine::process_rss;
use starling_insertion::Inserter;
use starling_pill::{
    create_surface, PillPhase, PillRenderer, PillState, PillSurface, PillSurfaceConfig,
    PillThemeMode,
};
use starling_platform::{
    default_announcer, evaluate, gather, Activation, ActivationConfig, Announcement,
    AnnouncementSink, DeliveryCoordinator, Effect, NativeAnnouncer, SystemClipboard,
    ThrottledAnnouncer,
};
use starling_runtime_host::auth::default_policy;
use starling_runtime_host::platform::{self, Probe, TransportConn, TransportListener};

use crate::protocol::{
    read_frame, write_frame, DaemonPhase, DaemonStatus, ResidentCommand, ResidentEvent,
    ResidentReply, ResidentRequest, ResidentResponse, SystemCheckDto, PROTOCOL_VERSION,
};
use crate::schema::export_contract_schema;

const POLL_INTERVAL: Duration = Duration::from_millis(50);
const SUBSCRIBER_QUEUE: usize = 64;
const MAX_CONNECTIONS: usize = 32;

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
        let user = std::env::var("USERNAME").unwrap_or_else(|_| "user".to_string());
        let stem = platform::endpoint_stem(Path::new(&format!("resident:{user}")));
        PathBuf::from(format!(r"\\.\pipe\{stem}"))
    }
}

#[derive(Clone, Debug)]
pub struct DaemonConfig {
    pub socket_path: PathBuf,
    pub enable_pill: bool,
    pub theme: PillThemeMode,
    pub click_through: bool,
    pub screen_share_excluded: bool,
    pub mode: String,
    pub allow_unverified: bool,
    /// Allow IPC/pill lifecycle preview transitions when no audio capture or
    /// inference engine is attached (disabled by default so the daemon never
    /// simulates a live recording silently).
    pub preview_lifecycle: bool,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            socket_path: default_socket_path(),
            enable_pill: true,
            theme: PillThemeMode::Dark,
            click_through: true,
            screen_share_excluded: true,
            mode: "Direct".to_string(),
            allow_unverified: false,
            preview_lifecycle: false,
        }
    }
}

struct SharedState {
    activation: Activation,
    phase: DaemonPhase,
    take_started_at: Option<Instant>,
    mode: String,
    live_preview: String,
    stable_words: usize,
    active_app_id: Option<String>,
    active_window_title: Option<String>,
    pill_placement: String,
    pill_placement_reason: Option<String>,
    shortcut_backend: String,
    a11y_backend: String,
    a11y_available: bool,
    allow_unverified: bool,
    preview_lifecycle: bool,
    subscribers: Vec<mpsc::SyncSender<ResidentResponse>>,
}

impl SharedState {
    fn status_snapshot(&self, last_dictation_available: bool) -> DaemonStatus {
        let elapsed_ms = self
            .take_started_at
            .map(|t| t.elapsed().as_millis() as u64)
            .unwrap_or(0);
        DaemonStatus {
            protocol_version: PROTOCOL_VERSION,
            pid: std::process::id(),
            phase: self.phase,
            active_take: self.activation.active_take(),
            elapsed_ms,
            mode: self.mode.clone(),
            last_dictation_available,
            live_preview: self.live_preview.clone(),
            stable_words: self.stable_words,
            active_app_id: self.active_app_id.clone(),
            active_window_title: self.active_window_title.clone(),
            pill_placement: self.pill_placement.clone(),
            pill_placement_reason: self.pill_placement_reason.clone(),
            shortcut_backend: self.shortcut_backend.clone(),
            a11y_backend: self.a11y_backend.clone(),
            a11y_available: self.a11y_available,
            allow_unverified: self.allow_unverified,
            audio_attached: false,
            resident_rss_bytes: process_rss(std::process::id()),
        }
    }

    fn broadcast(&mut self, event: ResidentEvent) {
        let frame = ResidentResponse::event(event);
        // Drop slow/disconnected subscribers instead of stalling the daemon.
        self.subscribers.retain(|tx| match tx.try_send(frame.clone()) {
            Ok(()) => true,
            Err(mpsc::TrySendError::Full(_)) | Err(mpsc::TrySendError::Disconnected(_)) => false,
        });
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
    #[cfg(unix)]
    _lock: Option<SocketLock>,
}

impl ResidentDaemon {
    pub fn start(config: DaemonConfig) -> Result<Self, String> {
        let socket_path = config.socket_path.clone();
        if let Some(parent) = socket_path.parent() {
            platform::ensure_runtime_dir(parent)
                .map_err(|e| format!("failed to secure runtime dir {}: {e}", parent.display()))?;
        }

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

        let (pill_tx, pill_rx) = mpsc::channel::<PillState>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let mut threads = Vec::new();

        let (placement_name, placement_reason, placement_note) = if config.enable_pill {
            let (placed_tx, placed_rx) = mpsc::sync_channel(1);
            let surf_cfg = PillSurfaceConfig {
                click_through: config.click_through,
                screen_share_excluded: config.screen_share_excluded,
                theme: config.theme,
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
        let inserter = Arc::new(Inserter::for_this_session());
        let delivery = Arc::new(DeliveryCoordinator::new(inserter));

        let shared = Arc::new(Mutex::new(SharedState {
            activation: Activation::new(ActivationConfig::default()),
            phase: DaemonPhase::Idle,
            take_started_at: None,
            mode: config.mode.clone(),
            live_preview: String::new(),
            stable_words: 0,
            active_app_id: None,
            active_window_title: None,
            pill_placement: placement_name,
            pill_placement_reason: placement_reason,
            shortcut_backend: if starling_platform::wayland_session() {
                "wayland-portal".to_string()
            } else if cfg!(windows) {
                "win32".to_string()
            } else if cfg!(target_os = "macos") {
                "macos".to_string()
            } else {
                "x11".to_string()
            },
            a11y_backend,
            a11y_available,
            allow_unverified: config.allow_unverified,
            preview_lifecycle: config.preview_lifecycle,
            subscribers: Vec::new(),
        }));

        let accept_handle = {
            let shared = shared.clone();
            let shutdown = shutdown.clone();
            let delivery = delivery.clone();
            let announcer = announcer.clone();
            let allow_unverified = config.allow_unverified;
            let theme = config.theme;
            let click_through = config.click_through;
            let screen_share_excluded = config.screen_share_excluded;
            let has_pill = config.enable_pill;
            std::thread::Builder::new()
                .name("starling-resident-ipc".into())
                .spawn(move || {
                    accept_loop(
                        listener,
                        shared,
                        delivery,
                        announcer,
                        has_pill.then_some(pill_tx),
                        placement_note,
                        allow_unverified,
                        theme,
                        click_through,
                        screen_share_excluded,
                        shutdown,
                    );
                })
                .map_err(|e| format!("failed to spawn IPC thread: {e}"))?
        };
        threads.push(accept_handle);

        Ok(Self {
            socket_path,
            shutdown,
            threads: Mutex::new(threads),
            cleaned_up: AtomicBool::new(false),
            #[cfg(unix)]
            _lock: Some(lock),
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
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

fn pill_loop(
    config: PillSurfaceConfig,
    placed_tx: mpsc::SyncSender<starling_pill::PillPlacement>,
    rx: mpsc::Receiver<PillState>,
    shutdown: Arc<AtomicBool>,
) {
    let mut surface: Box<dyn PillSurface> = create_surface(config);
    let _ = placed_tx.send(surface.placement());
    let mut renderer = PillRenderer::default();
    let mut current: Option<(PillState, Instant)> = None;
    while !shutdown.load(Ordering::SeqCst) {
        surface.pump_messages();
        match rx.recv_timeout(Duration::from_millis(80)) {
            Ok(state) => {
                let mut latest = state;
                while let Ok(newer) = rx.try_recv() {
                    latest = newer;
                }
                if !latest.phase.is_visible() {
                    if let Err(err) = surface.hide() {
                        log::warn!("pill hide failed: {err}");
                    }
                    current = None;
                } else {
                    let started = current
                        .as_ref()
                        .filter(|(prev, _)| prev.phase.is_recording() && latest.phase.is_recording())
                        .map(|(_, t)| *t)
                        .unwrap_or_else(Instant::now);
                    latest.elapsed_ms = started.elapsed().as_millis() as u64;
                    let (lw, lh) = starling_pill::pill_dimensions(&latest, renderer.tokens());
                    let pixmap = renderer.render(&latest, 1.0);
                    if let Err(err) = surface.present(&pixmap, lw, lh) {
                        log::warn!("pill present failed: {err}");
                    }
                    current = Some((latest, started));
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Some((state, started)) = current.as_mut() {
                    if state.phase.is_recording() || state.phase.is_busy() {
                        state.frame_time_s += 0.08;
                        state.elapsed_ms = started.elapsed().as_millis() as u64;
                        let (lw, lh) = starling_pill::pill_dimensions(state, renderer.tokens());
                        let pixmap = renderer.render(state, 1.0);
                        if let Err(err) = surface.present(&pixmap, lw, lh) {
                            log::warn!("pill present failed: {err}");
                        }
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let _ = surface.hide();
}

#[allow(clippy::too_many_arguments)]
fn accept_loop(
    listener: Box<dyn TransportListener>,
    shared: Arc<Mutex<SharedState>>,
    delivery: Arc<DeliveryCoordinator>,
    announcer: Arc<ThrottledAnnouncer<NativeAnnouncer>>,
    pill_tx: Option<mpsc::Sender<PillState>>,
    placement_note: Option<String>,
    allow_unverified: bool,
    theme: PillThemeMode,
    click_through: bool,
    screen_share_excluded: bool,
    shutdown: Arc<AtomicBool>,
) {
    let policy = default_policy();
    let active_conns = Arc::new(AtomicUsize::new(0));
    let mut conn_handles: Vec<JoinHandle<()>> = Vec::new();

    while !shutdown.load(Ordering::SeqCst) {
        // Reap finished connection handles periodically.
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
                    let _ = write_frame(
                        &mut conn,
                        &ResidentResponse::event(ResidentEvent::Error {
                            code: "too_many_connections".to_string(),
                            message: "maximum concurrent resident IPC connections reached".to_string(),
                        }),
                    );
                    continue;
                }
                active_conns.fetch_add(1, Ordering::SeqCst);
                let conn_counter = active_conns.clone();
                let shared = shared.clone();
                let delivery = delivery.clone();
                let announcer = announcer.clone();
                let pill_tx = pill_tx.clone();
                let placement_note = placement_note.clone();
                let shutdown = shutdown.clone();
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
                        handle_connection(
                            conn,
                            shared,
                            delivery,
                            announcer,
                            pill_tx,
                            placement_note,
                            allow_unverified,
                            theme,
                            click_through,
                            screen_share_excluded,
                            shutdown,
                        );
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

    // Join connection threads so in-flight PasteLast clipboard restores complete.
    for handle in conn_handles {
        let _ = handle.join();
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_connection(
    mut conn: Box<dyn TransportConn>,
    shared: Arc<Mutex<SharedState>>,
    delivery: Arc<DeliveryCoordinator>,
    announcer: Arc<ThrottledAnnouncer<NativeAnnouncer>>,
    pill_tx: Option<mpsc::Sender<PillState>>,
    placement_note: Option<String>,
    allow_unverified: bool,
    theme: PillThemeMode,
    click_through: bool,
    screen_share_excluded: bool,
    shutdown: Arc<AtomicBool>,
) {
    let _ = conn.set_read_timeout(Some(Duration::from_millis(250)));
    let _ = conn.set_write_timeout(Some(Duration::from_secs(2)));

    while !shutdown.load(Ordering::SeqCst) {
        let req: ResidentRequest = match read_frame(&mut conn) {
            Ok(req) => req,
            Err(err)
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.kind() == std::io::ErrorKind::TimedOut =>
            {
                // A timeout before any byte keeps the idle poll loop alive;
                // a partial frame closes cleanly rather than desyncing mid-frame.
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
            let (tx, rx) = mpsc::sync_channel(SUBSCRIBER_QUEUE);
            let last_avail = delivery.last_dictation.peek().is_some();
            let status = {
                let mut state = shared.lock().unwrap_or_else(PoisonError::into_inner);
                state.subscribers.push(tx);
                state.status_snapshot(last_avail)
            };
            let ack = ResidentResponse::reply(
                req.id,
                ResidentReply::Subscribed {
                    protocol: PROTOCOL_VERSION,
                    status,
                },
            );
            if write_frame(&mut conn, &ack).is_err() {
                break;
            }
            while !shutdown.load(Ordering::SeqCst) {
                match rx.recv_timeout(Duration::from_millis(200)) {
                    Ok(msg) => {
                        if write_frame(&mut conn, &msg).is_err() {
                            return;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            }
            return;
        }

        let reply = dispatch_command(
            &req.command,
            &shared,
            &delivery,
            &announcer,
            pill_tx.as_ref(),
            placement_note.as_deref(),
            allow_unverified,
            theme,
            click_through,
            screen_share_excluded,
            &shutdown,
        );
        let msg = ResidentResponse::reply(req.id, reply);
        if write_frame(&mut conn, &msg).is_err() {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_command(
    command: &ResidentCommand,
    shared: &Arc<Mutex<SharedState>>,
    delivery: &Arc<DeliveryCoordinator>,
    announcer: &Arc<ThrottledAnnouncer<NativeAnnouncer>>,
    pill_tx: Option<&mpsc::Sender<PillState>>,
    placement_note: Option<&str>,
    allow_unverified: bool,
    theme: PillThemeMode,
    click_through: bool,
    screen_share_excluded: bool,
    shutdown: &Arc<AtomicBool>,
) -> ResidentReply {
    match command {
        ResidentCommand::Status => {
            let last_avail = delivery.last_dictation.peek().is_some();
            let status = shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .status_snapshot(last_avail);
            ResidentReply::Status { status }
        }
        ResidentCommand::SystemCheck => {
            let report = evaluate(&gather());
            ResidentReply::SystemCheck {
                report: SystemCheckDto::from_report(&report),
            }
        }
        ResidentCommand::ExportSchema => ResidentReply::Schema {
            schema: export_contract_schema(),
        },
        ResidentCommand::Shutdown => {
            shutdown.store(true, Ordering::SeqCst);
            ResidentReply::Ack {
                ok: true,
                message: Some("shutting down".to_string()),
            }
        }
        ResidentCommand::SetMode { mode } => {
            let trimmed = mode.trim();
            if trimmed.is_empty() {
                return ResidentReply::Error {
                    code: "invalid_mode".to_string(),
                    message: "mode name cannot be empty".to_string(),
                };
            }
            let event = Announcement::ModeChanged {
                mode: trimmed.to_string(),
            };
            let _ = announcer.emit(&event);
            let last_avail = delivery.last_dictation.peek().is_some();
            let mut state = shared.lock().unwrap_or_else(PoisonError::into_inner);
            state.mode = trimmed.to_string();
            state.broadcast(ResidentEvent::ModeChanged {
                mode: trimmed.to_string(),
            });
            state.broadcast(ResidentEvent::Announcement {
                message: event.message(),
                priority: "polite".to_string(),
            });
            let status = state.status_snapshot(last_avail);
            state.broadcast(ResidentEvent::StateChanged { status });
            ResidentReply::Ack {
                ok: true,
                message: Some(format!("mode set to {trimmed}")),
            }
        }
        ResidentCommand::Toggle => {
            let (preview, active) = {
                let state = shared.lock().unwrap_or_else(PoisonError::into_inner);
                (state.preview_lifecycle, state.activation.active_take().is_some())
            };
            if !active && !preview {
                return audio_unavailable_reply();
            }
            let now = Instant::now();
            let effect = shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .activation
                .toggle_command(now);
            apply_effect(
                effect,
                shared,
                delivery,
                announcer,
                pill_tx,
                placement_note,
                theme,
                click_through,
                screen_share_excluded,
            )
        }
        ResidentCommand::Start => {
            let preview = shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .preview_lifecycle;
            if !preview {
                return audio_unavailable_reply();
            }
            let now = Instant::now();
            let effect = shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .activation
                .start_command(now);
            apply_effect(
                effect,
                shared,
                delivery,
                announcer,
                pill_tx,
                placement_note,
                theme,
                click_through,
                screen_share_excluded,
            )
        }
        ResidentCommand::Stop => {
            let effect = shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .activation
                .stop_command();
            apply_effect(
                effect,
                shared,
                delivery,
                announcer,
                pill_tx,
                placement_note,
                theme,
                click_through,
                screen_share_excluded,
            )
        }
        ResidentCommand::Cancel => {
            let effect = shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .activation
                .escape();
            apply_effect(
                effect,
                shared,
                delivery,
                announcer,
                pill_tx,
                placement_note,
                theme,
                click_through,
                screen_share_excluded,
            )
        }
        ResidentCommand::PasteLast => {
            let clipboard = SystemClipboard::new();
            match delivery.paste_last(&clipboard, allow_unverified) {
                Ok(outcome) => {
                    let ann = Announcement::Delivered {
                        chars: outcome.delivered_text.chars().count(),
                    };
                    let _ = announcer.emit(&ann);
                    let mut state = shared.lock().unwrap_or_else(PoisonError::into_inner);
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
                    let _ = announcer.emit(&Announcement::DeliveryFailed {
                        reason: msg.clone(),
                    });
                    let mut state = shared.lock().unwrap_or_else(PoisonError::into_inner);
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
        ResidentCommand::Subscribe => unreachable!("handled before dispatch"),
    }
}

fn audio_unavailable_reply() -> ResidentReply {
    ResidentReply::Error {
        code: "audio_capture_unavailable".to_string(),
        message: "starlingd foundation build has no audio capture/engine attached yet; \
                  pass --preview-lifecycle to exercise IPC and pill transitions"
            .to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_effect(
    effect: Option<Effect>,
    shared: &Arc<Mutex<SharedState>>,
    delivery: &Arc<DeliveryCoordinator>,
    announcer: &Arc<ThrottledAnnouncer<NativeAnnouncer>>,
    pill_tx: Option<&mpsc::Sender<PillState>>,
    placement_note: Option<&str>,
    theme: PillThemeMode,
    click_through: bool,
    screen_share_excluded: bool,
) -> ResidentReply {
    let Some(effect) = effect else {
        return ResidentReply::Ack {
            ok: true,
            message: Some("no state change".to_string()),
        };
    };

    let last_avail = delivery.last_dictation.peek().is_some();

    match effect {
        Effect::Start(take) => {
            // Capture active app metadata only (app ID + window title; never screenshots).
            let capture = delivery.capture(false);
            let (app_id, window_title, badge) = match &capture.target {
                Ok(snap) => {
                    let info = starling_platform::ActiveAppInfo::from_snapshot(snap);
                    let badge = info.badge_label();
                    (info.app_id, info.window_title, badge)
                }
                Err(_) => (None, None, None),
            };
            let (mode, status) = {
                let mut state = shared.lock().unwrap_or_else(PoisonError::into_inner);
                // Guard against concurrent Cancel/Stop completing while capture() blocked.
                if state.activation.active_take() != Some(take) {
                    return ResidentReply::Status {
                        status: state.status_snapshot(last_avail),
                    };
                }
                state.phase = DaemonPhase::Listening;
                state.take_started_at = Some(Instant::now());
                state.active_app_id = app_id;
                state.active_window_title = window_title;
                state.live_preview.clear();
                state.stable_words = 0;
                let status = state.status_snapshot(last_avail);
                state.broadcast(ResidentEvent::Announcement {
                    message: Announcement::Listening.message(),
                    priority: "polite".to_string(),
                });
                state.broadcast(ResidentEvent::StateChanged {
                    status: status.clone(),
                });
                (state.mode.clone(), status)
            };
            let _ = announcer.emit(&Announcement::Listening);
            if let Some(tx) = pill_tx {
                let _ = tx.send(PillState {
                    phase: PillPhase::Listening,
                    mode_badge: mode,
                    context_badge: badge,
                    click_through,
                    screen_share_excluded,
                    placement_note: placement_note.map(str::to_string),
                    theme,
                    ..Default::default()
                });
            }
            ResidentReply::Status { status }
        }
        Effect::Finish(_take) => {
            let _ = announcer.emit(&Announcement::RecordingStopped);
            let status = {
                let mut state = shared.lock().unwrap_or_else(PoisonError::into_inner);
                state.phase = DaemonPhase::Idle;
                state.take_started_at = None;
                let status = state.status_snapshot(last_avail);
                state.broadcast(ResidentEvent::StateChanged {
                    status: status.clone(),
                });
                status
            };
            if let Some(tx) = pill_tx {
                let _ = tx.send(PillState {
                    phase: PillPhase::Hidden,
                    theme,
                    ..Default::default()
                });
            }
            ResidentReply::Status { status }
        }
        Effect::Cancel(_take, reason) => {
            let ann = Announcement::Cancelled {
                reason: reason.describe().to_string(),
            };
            let _ = announcer.emit(&ann);
            let cancelled_status = {
                let mut state = shared.lock().unwrap_or_else(PoisonError::into_inner);
                state.phase = DaemonPhase::Cancelled;
                state.take_started_at = None;
                let cancelled = state.status_snapshot(last_avail);
                state.broadcast(ResidentEvent::Announcement {
                    message: ann.message(),
                    priority: "polite".to_string(),
                });
                state.broadcast(ResidentEvent::StateChanged {
                    status: cancelled.clone(),
                });
                state.phase = DaemonPhase::Idle;
                let idle = state.status_snapshot(last_avail);
                state.broadcast(ResidentEvent::StateChanged { status: idle });
                cancelled
            };
            if let Some(tx) = pill_tx {
                let _ = tx.send(PillState {
                    phase: PillPhase::Hidden,
                    theme,
                    ..Default::default()
                });
            }
            ResidentReply::Status {
                status: cancelled_status,
            }
        }
        Effect::Listening(_take) => {
            let status = shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .status_snapshot(last_avail);
            ResidentReply::Status { status }
        }
    }
}
