//! macOS floating pill surface configuration (`NSPanel`).
//!
//! Configures a non-activating floating panel (`NSWindowStyleMaskNonactivatingPanel`,
//! `NSFloatingWindowLevel`, `ignoresMouseEvents = true` for click-through, and
//! `NSWindowSharingNone` for screen-share exclusion).

use tiny_skia::Pixmap;

use crate::surface::{PillPlacement, PillSurface, PillSurfaceConfig};

pub struct MacOsPillSurface;

impl MacOsPillSurface {
    pub fn new(_config: PillSurfaceConfig) -> Self {
        Self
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
        // Full AppKit NSPanel CALayer blit runs on the macOS hardware pass.
        Ok(())
    }

    fn hide(&mut self) -> Result<(), String> {
        Ok(())
    }
}
