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
//!   trigger formatting, `SourceGate`, and platform global hotkey listeners
//!   (X11, Win32, macOS `CGEventTap` + Carbon fallback).
//! - [`portal`] — Wayland `org.freedesktop.portal.GlobalShortcuts` worker
//!   and pure `PortalKeys` edge tracker.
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

pub mod a11y;
pub mod activation;
pub mod active_app;
pub mod clipboard;
pub mod delivery;
pub mod portal;
pub mod shortcut;
pub mod system_check;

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
pub use portal::{PortalKeys, PortalShortcuts, PortalSignal, PortalStatus, APP_ID};
pub use shortcut::{
    wayland_session, BindingAction, BindingSet, GlobalEvent, GlobalHotkeyEvent, Shortcut,
    SourceGate,
};
pub use system_check::{
    evaluate, gather, CheckLine, Facts, SystemCheckReport, Verdict, PROBE_TIMEOUT,
};
