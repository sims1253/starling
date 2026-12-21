//! Cross-platform floating pill surface abstraction.
//!
//! Keeps rendering (`renderer.rs`) strictly decoupled from OS windowing.

use serde::{Deserialize, Serialize};
use tiny_skia::Pixmap;

use crate::theme::PillThemeMode;

/// Honest report of how the pill window is positioned on this compositor/OS.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PillPlacement {
    /// Pinned bottom-center on the active/pointer monitor, non-activating.
    AnchoredBottomCenter { backend: String },
    /// Compositor restricts client positioning (e.g. GNOME Wayland without
    /// `zwlr_layer_shell_v1`). Never silently misrepresented as anchored.
    CompositorManaged { compositor: String, reason: String },
    /// Running headless (tests, CI, or no display session).
    Headless,
}

impl PillPlacement {
    /// User-facing placement note shown on the pill when positioning is restricted.
    pub fn fallback_note(&self) -> Option<String> {
        match self {
            PillPlacement::CompositorManaged { compositor, .. } => Some(format!(
                "{compositor} manages pill placement (no layer-shell)"
            )),
            PillPlacement::AnchoredBottomCenter { .. } | PillPlacement::Headless => None,
        }
    }
}

/// Configuration for creating a native floating pill surface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PillSurfaceConfig {
    pub click_through: bool,
    pub screen_share_excluded: bool,
    pub bottom_margin_px: i32,
    pub theme: PillThemeMode,
}

impl Default for PillSurfaceConfig {
    fn default() -> Self {
        Self {
            click_through: true,
            screen_share_excluded: true,
            bottom_margin_px: 56,
            theme: PillThemeMode::Dark,
        }
    }
}

/// OS window surface displaying pre-rendered RGBA pill pixmaps.
pub trait PillSurface {
    fn placement(&self) -> PillPlacement;
    fn present(&mut self, pixmap: &Pixmap, logical_w: u32, logical_h: u32) -> Result<(), String>;
    fn hide(&mut self) -> Result<(), String>;
    /// Drain pending OS window messages (Win32 message pump on Windows).
    fn pump_messages(&mut self) {}
}

/// Headless no-op surface used in CI, tests, and daemon-only mode.
#[derive(Default)]
pub struct NullSurface {
    visible: bool,
    last_size: Option<(u32, u32)>,
}

impl NullSurface {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_visible(&self) -> bool {
        self.visible
    }

    pub fn last_size(&self) -> Option<(u32, u32)> {
        self.last_size
    }
}

impl PillSurface for NullSurface {
    fn placement(&self) -> PillPlacement {
        PillPlacement::Headless
    }

    fn present(&mut self, pixmap: &Pixmap, _logical_w: u32, _logical_h: u32) -> Result<(), String> {
        self.visible = true;
        self.last_size = Some((pixmap.width(), pixmap.height()));
        Ok(())
    }

    fn hide(&mut self) -> Result<(), String> {
        self.visible = false;
        Ok(())
    }
}

/// Create the best native surface for the current OS session, falling back
/// honestly to [`NullSurface`] when no display is available.
pub fn create_surface(config: PillSurfaceConfig) -> Box<dyn PillSurface> {
    #[cfg(target_os = "linux")]
    {
        if std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty()) {
            return Box::new(crate::linux_wayland::WaylandPillSurface::probe(config));
        }
        if std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty()) {
            if let Ok(surface) = crate::linux_x11::X11PillSurface::new(config) {
                return Box::new(surface);
            }
        }
    }
    #[cfg(windows)]
    {
        if let Ok(surface) = crate::windows::WindowsPillSurface::new(config) {
            return Box::new(surface);
        }
    }
    #[cfg(target_os = "macos")]
    {
        return Box::new(crate::macos::MacOsPillSurface::new(config));
    }
    #[cfg(not(target_os = "macos"))]
    {
        Box::new(NullSurface::new())
    }
}
