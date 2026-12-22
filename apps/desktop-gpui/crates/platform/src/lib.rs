//! `starling-platform` — UI-free OS orchestration for Starling Desktop's
//! resident layer.
//!
//! Zero `gpui` dependencies. Hoists and deepens the non-UI platform logic
//! originally inside `apps/desktop-gpui/crates/app/`:
//!
//! - [`activation`] — pure single-take activation state machine
//!   (hold-to-talk, tap-toggle, double-tap hands-free, hold-or-toggle,
//!   multi-binding actions).
//! - [`shortcut`] — multi-binding shortcut parsing, validation, XDG
//!   trigger formatting, and one global hotkey listener over the Wayland
//!   GlobalShortcuts portal and X11, Win32 and macOS grabs.
//! - [`autostart`] — starting at login through each OS's own mechanism.
//! - [`tray`] — the notification-area icon (Linux and Windows).
//! - [`active_app`] — active-app metadata (`app_id` + `window_title` only,
//!   never screenshots).
//! - [`system_check`] — honest cross-OS diagnostics (compositor, portal,
//!   insertion, overlay placement, accessibility, sound server, permissions)
//!   with JSON serialization.
//! - [`a11y`] — native OS background screen-reader announcements without
//!   stealing focus (Windows UIA, macOS `NSAccessibility`, Linux AT-SPI2 /
//!   `speech-dispatcher`).
//! - [`clipboard`] — OS clipboard save/conditional-restore backend for
//!   paste fallback.
//! - [`delivery`] — focus-safe bounded capture, AT-SPI boundary read, and
//!   terminal-safe paste-last orchestration.
//! - [`ducking`] — PipeWire/PulseAudio dB-space smootherstep media ducking
//!   with manual-override respect and crash recovery (`duck-restore.json`).

pub mod a11y;
pub mod activation;
pub mod autostart;
pub mod active_app;
pub mod clipboard;
pub mod delivery;
pub mod ducking;
#[cfg(target_os = "linux")]
mod portal;
pub mod shortcut;
pub mod system_check;
pub mod tray;
#[cfg(all(test, target_os = "linux"))]
mod test_bus;
#[cfg(target_os = "linux")]
mod xdg_entry;

pub use a11y::{
    default_announcer, Announcement, AnnouncementPriority, AnnouncementSink, NativeAnnouncer,
    RecordingSink, ThrottledAnnouncer,
};
pub use activation::{
    Activation, ActivationConfig, CancelReason, Effect, Latch, Readiness, TakeId,
    DOUBLE_TAP_WINDOW, REPEAT_GAP, START_STALL, TAP_MAX,
};
pub use active_app::{query_active_app, ActiveAppInfo};
pub use clipboard::SystemClipboard;
pub use delivery::{
    CaptureRecord, CaptureWorkers, DeliveryCoordinator, DeliveryOutcome, FieldSlot,
    CAPTURE_BUDGET, LOCATE_BUDGET, READ_BUDGET,
};
pub use ducking::{
    db_to_linear, db_to_pa_factor, default_mixer, duck_curve_volumes, recover_ducking,
    scale_pa_volume, smootherstep, AudioMixer, DuckController, MediaStream, NoopMixer,
    DEFAULT_DUCK_DB, DUCK_DOWN_DURATION, DUCK_RESTORE_FILENAME, DUCK_UP_DURATION, PA_VOLUME_NORM,
};
pub use shortcut::{
    wayland_session, BindingAction, BindingSet, DesktopShortcut, GlobalHotkeyEvent,
    GlobalHotkeyListener, ListenerEvent, Shortcut,
};
pub use system_check::{
    evaluate, gather, CheckLine, Facts, ShortcutFacts, SystemCheckReport, Verdict, PROBE_TIMEOUT,
};
