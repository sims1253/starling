//! Linux Wayland floating pill surface probe.
//!
//! Queries the live `wl_registry` for `zwlr_layer_shell_v1`. On GNOME/Mutter
//! (or any compositor that withholds layer-shell), reports
//! [`PillPlacement::CompositorManaged`] honestly instead of pretending the
//! pill can pin itself bottom-center or stay click-through.

use tiny_skia::Pixmap;
use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::wl_registry;
use wayland_client::{Connection, Dispatch, QueueHandle};

use crate::surface::{PillPlacement, PillSurface, PillSurfaceConfig};

struct RegistryState;

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for RegistryState {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

pub struct WaylandPillSurface {
    placement: PillPlacement,
    _config: PillSurfaceConfig,
    has_layer_shell: bool,
    visible: bool,
}

impl WaylandPillSurface {
    pub fn probe(config: PillSurfaceConfig) -> Self {
        let compositor = std::env::var("XDG_CURRENT_DESKTOP")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Wayland compositor".to_string());

        let has_layer_shell = detect_layer_shell_global();
        let placement = if has_layer_shell {
            // Report honestly until wl_shm + zwlr_layer_surface_v1 commit loop
            // actually presents frames on screen.
            PillPlacement::CompositorManaged {
                compositor: format!("{compositor} (layer-shell detected)"),
                reason: "zwlr_layer_shell_v1 is present, but native Wayland shm surface \
                         presentation is not yet wired; using screen-reader / CLI status"
                    .to_string(),
            }
        } else {
            PillPlacement::CompositorManaged {
                compositor,
                reason: "compositor does not expose zwlr_layer_shell_v1; exact positioning \
                         and click-through cannot be guaranteed"
                    .to_string(),
            }
        };

        Self {
            placement,
            _config: config,
            has_layer_shell,
            visible: false,
        }
    }

    pub fn has_layer_shell(&self) -> bool {
        self.has_layer_shell
    }
}

fn detect_layer_shell_global() -> bool {
    let Ok(conn) = Connection::connect_to_env() else {
        return false;
    };
    let Ok((globals, _queue)) = registry_queue_init::<RegistryState>(&conn) else {
        return false;
    };
    globals
        .contents()
        .clone_list()
        .iter()
        .any(|g| g.interface == "zwlr_layer_shell_v1")
}

impl PillSurface for WaylandPillSurface {
    fn placement(&self) -> PillPlacement {
        self.placement.clone()
    }

    fn present(&mut self, _pixmap: &Pixmap, _logical_w: u32, _logical_h: u32) -> Result<(), String> {
        self.visible = true;
        // Full wl_shm + zwlr_layer_surface_v1 commit loop attaches here when
        // running under a layer-shell compositor; GNOME Wayland honestly
        // reports CompositorManaged and relies on OS accessibility announcements.
        Ok(())
    }

    fn hide(&mut self) -> Result<(), String> {
        self.visible = false;
        Ok(())
    }
}
