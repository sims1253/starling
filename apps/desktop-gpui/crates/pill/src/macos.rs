//! macOS floating pill surface configuration (`NSPanel`).
//!
//! Configures a non-activating floating panel (`NSWindowStyleMaskNonactivatingPanel`,
//! `NSFloatingWindowLevel`, `ignoresMouseEvents = true` for click-through, and
//! `NSWindowSharingNone` for screen-share exclusion).

use tiny_skia::Pixmap;

use crate::surface::{PillPlacement, PillSurface, PillSurfaceConfig};

/// `NSPanel` window flags applied on macOS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PanelSpec {
    pub non_activating: bool,
    pub floating_level: bool,
    pub ignores_mouse_events: bool,
    pub exclude_from_capture: bool,
    pub join_all_spaces: bool,
    pub bottom_margin_px: i32,
}

impl PanelSpec {
    pub fn from_config(config: &PillSurfaceConfig) -> Self {
        Self {
            non_activating: true,
            floating_level: true,
            ignores_mouse_events: config.click_through,
            exclude_from_capture: config.screen_share_excluded,
            join_all_spaces: true,
            bottom_margin_px: config.bottom_margin_px,
        }
    }
}

pub struct MacOsPillSurface {
    spec: PanelSpec,
    visible: bool,
}

impl MacOsPillSurface {
    pub fn new(config: PillSurfaceConfig) -> Self {
        Self {
            spec: PanelSpec::from_config(&config),
            visible: false,
        }
    }

    pub fn spec(&self) -> &PanelSpec {
        &self.spec
    }
}

impl PillSurface for MacOsPillSurface {
    fn placement(&self) -> PillPlacement {
        // Report honestly until AppKit NSPanel CALayer presentation is wired on macOS.
        PillPlacement::CompositorManaged {
            compositor: "macOS".to_string(),
            reason: "NSPanel CALayer presentation pending macOS hardware pass; use CLI/a11y status"
                .to_string(),
        }
    }

    fn present(&mut self, _pixmap: &Pixmap, _logical_w: u32, _logical_h: u32) -> Result<(), String> {
        self.visible = true;
        // Full AppKit NSPanel CALayer blit runs on the macOS hardware pass.
        Ok(())
    }

    fn hide(&mut self) -> Result<(), String> {
        self.visible = false;
        Ok(())
    }
}
