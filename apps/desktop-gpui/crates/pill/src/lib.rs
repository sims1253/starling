//! `starling-pill` — Starling Desktop's single cross-platform floating
//! recording pill.
//!
//! Strictly a **visual projection** driven by `starlingd` IPC events —
//! never the sole accessible control surface (every state is also emitted
//! to OS screen-reader APIs and queryable/controllable via `starling` CLI).
//!
//! Rendering uses pure-Rust `tiny-skia` + `cosmic-text` with Starling's
//! embedded Plumage fonts (Atkinson Hyperlegible Next/Mono + Literata) for
//! tiny idle RSS (~1–3 MB), zero GPU driver coupling, and pixel-accurate
//! Dark / Light / High-Contrast themes.

pub mod renderer;
pub mod state;
pub mod surface;
pub mod theme;

#[cfg(target_os = "linux")]
pub mod linux_wayland;
#[cfg(target_os = "linux")]
pub mod linux_x11;
#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(windows)]
pub mod windows;

pub use renderer::{render_pill, save_png, PillRenderer};
pub use state::{
    format_elapsed, pill_dimensions, split_preview_tail, PillPhase, PillState, WAVEFORM_BARS,
};
pub use surface::{
    create_surface, NullSurface, PillPlacement, PillSurface, PillSurfaceConfig,
};
pub use theme::{PillColor, PillPalette, PillThemeMode, PillTokens};
