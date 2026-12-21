//! Linux X11 floating pill surface using `x11rb`.
//!
//! Creates a non-activating, click-through (`xfixes` empty input region),
//! always-on-top notification window positioned bottom-center on the RandR
//! monitor under the pointer.

use tiny_skia::Pixmap;
use x11rb::connection::Connection;
use x11rb::protocol::randr::ConnectionExt as _;
use x11rb::protocol::shape::SK;
use x11rb::protocol::xfixes::ConnectionExt as _;
use x11rb::protocol::xproto::{
    AtomEnum, ChangeWindowAttributesAux, ColormapAlloc, ConfigureWindowAux, ConnectionExt as _,
    CreateWindowAux, ImageFormat, PropMode, VisualClass, Window, WindowClass,
};
use x11rb::rust_connection::RustConnection;
use x11rb::wrapper::ConnectionExt as _;

use crate::surface::{PillPlacement, PillSurface, PillSurfaceConfig};

pub struct X11PillSurface {
    conn: RustConnection,
    root: Window,
    window: Window,
    colormap: u32,
    gc: u32,
    depth: u8,
    config: PillSurfaceConfig,
    mapped: bool,
    width: u16,
    height: u16,
}

impl X11PillSurface {
    pub fn new(config: PillSurfaceConfig) -> Result<Self, String> {
        let (conn, screen_num) = x11rb::connect(None).map_err(|e| e.to_string())?;
        let screen = conn
            .setup()
            .roots
            .get(screen_num)
            .ok_or_else(|| "no X11 screen".to_string())?;
        let root = screen.root;

        // Prefer a 32-bit TrueColor ARGB visual for smooth rounded corners & shadows.
        let argb = screen.allowed_depths.iter().find(|d| d.depth == 32).and_then(|d| {
            d.visuals
                .iter()
                .find(|v| v.class == VisualClass::TRUE_COLOR)
                .map(|v| (32u8, v.visual_id))
        });
        let (depth, visual) = argb.unwrap_or((screen.root_depth, screen.root_visual));

        let colormap = conn.generate_id().map_err(|e| e.to_string())?;
        conn.create_colormap(ColormapAlloc::NONE, colormap, root, visual)
            .map_err(|e| e.to_string())?;

        let window = conn.generate_id().map_err(|e| e.to_string())?;
        let win_aux = CreateWindowAux::new()
            .background_pixel(0)
            .border_pixel(0)
            .override_redirect(1)
            .colormap(colormap);
        conn.create_window(
            depth,
            window,
            root,
            0,
            0,
            384,
            80,
            0,
            WindowClass::INPUT_OUTPUT,
            visual,
            &win_aux,
        )
        .map_err(|e| e.to_string())?;

        let gc = conn.generate_id().map_err(|e| e.to_string())?;
        conn.create_gc(gc, window, &Default::default())
            .map_err(|e| e.to_string())?;

        // Set EWMH hints: notification type, above, skip taskbar/pager, WM_CLASS.
        let intern = |name: &str| -> Result<u32, String> {
            conn.intern_atom(false, name.as_bytes())
                .map_err(|e| e.to_string())?
                .reply()
                .map_err(|e| e.to_string())
                .map(|r| r.atom)
        };
        if let (Ok(wt), Ok(notif)) = (
            intern("_NET_WM_WINDOW_TYPE"),
            intern("_NET_WM_WINDOW_TYPE_NOTIFICATION"),
        ) {
            let _ = conn.change_property32(PropMode::REPLACE, window, wt, AtomEnum::ATOM, &[notif]);
        }
        if let (Ok(state_atom), Ok(above), Ok(skip_tb), Ok(skip_pg)) = (
            intern("_NET_WM_STATE"),
            intern("_NET_WM_STATE_ABOVE"),
            intern("_NET_WM_STATE_SKIP_TASKBAR"),
            intern("_NET_WM_STATE_SKIP_PAGER"),
        ) {
            let _ = conn.change_property32(
                PropMode::REPLACE,
                window,
                state_atom,
                AtomEnum::ATOM,
                &[above, skip_tb, skip_pg],
            );
        }
        let _ = conn.change_property8(
            PropMode::REPLACE,
            window,
            AtomEnum::WM_CLASS,
            AtomEnum::STRING,
            b"starling-pill\0StarlingPill\0",
        );

        // Apply click-through empty input shape via XFixes when enabled.
        if config.click_through {
            if let Ok(cookie) = conn.xfixes_query_version(4, 0) {
                if cookie.reply().is_ok() {
                    if let Ok(region) = conn.generate_id() {
                        let _ = conn.xfixes_create_region(region, &[]);
                        let _ = conn.xfixes_set_window_shape_region(window, SK::INPUT, 0, 0, region);
                        let _ = conn.xfixes_destroy_region(region);
                    }
                }
            }
        }
        let _ = conn.change_window_attributes(window, &ChangeWindowAttributesAux::new().save_under(1));
        conn.flush().map_err(|e| e.to_string())?;

        Ok(Self {
            conn,
            root,
            window,
            colormap,
            gc,
            depth,
            config,
            mapped: false,
            width: 384,
            height: 80,
        })
    }

    fn position_bottom_center(&self, w: u32, h: u32) -> (i32, i32) {
        let pointer = self
            .conn
            .query_pointer(self.root)
            .ok()
            .and_then(|c| c.reply().ok())
            .map(|r| (i32::from(r.root_x), i32::from(r.root_y)));
        let monitors = self
            .conn
            .randr_get_monitors(self.root, true)
            .ok()
            .and_then(|c| c.reply().ok())
            .map(|r| {
                r.monitors
                    .into_iter()
                    .map(|m| {
                        (
                            m.primary,
                            i32::from(m.x),
                            i32::from(m.y),
                            i32::from(m.width),
                            i32::from(m.height),
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        let target = pointer
            .and_then(|(px, py)| {
                monitors
                    .iter()
                    .find(|(_, x, y, mw, mh)| px >= *x && px < *x + *mw && py >= *y && py < *y + *mh)
            })
            .or_else(|| monitors.iter().find(|(p, ..)| *p))
            .or_else(|| monitors.first());

        if let Some((_, mx, my, mw, mh)) = target {
            let x = mx + (mw - w as i32) / 2;
            let y = my + mh - h as i32 - self.config.bottom_margin_px;
            (x.max(*mx), y.max(*my))
        } else {
            (400, 600)
        }
    }
}

impl PillSurface for X11PillSurface {
    fn placement(&self) -> PillPlacement {
        PillPlacement::AnchoredBottomCenter {
            backend: "x11-override-redirect".to_string(),
        }
    }

    fn present(&mut self, pixmap: &Pixmap, _logical_w: u32, _logical_h: u32) -> Result<(), String> {
        let w = pixmap.width();
        let h = pixmap.height();
        let (x, y) = self.position_bottom_center(w, h);
        let aux = ConfigureWindowAux::new()
            .x(x)
            .y(y)
            .width(w)
            .height(h)
            .stack_mode(x11rb::protocol::xproto::StackMode::ABOVE);
        self.conn
            .configure_window(self.window, &aux)
            .map_err(|e| e.to_string())?;
        self.width = w.min(u16::MAX as u32) as u16;
        self.height = h.min(u16::MAX as u32) as u16;

        if !self.mapped {
            self.conn.map_window(self.window).map_err(|e| e.to_string())?;
            self.mapped = true;
        }

        // Convert premultiplied RGBA → BGRA (X11 ZPixmap native byte order on little-endian).
        let src = pixmap.data();
        let mut bgra = Vec::with_capacity(src.len());
        for px in src.chunks_exact(4) {
            bgra.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
        }
        self.conn
            .put_image(
                ImageFormat::Z_PIXMAP,
                self.window,
                self.gc,
                self.width,
                self.height,
                0,
                0,
                0,
                self.depth,
                &bgra,
            )
            .map_err(|e| e.to_string())?;
        self.conn.flush().map_err(|e| e.to_string())
    }

    fn hide(&mut self) -> Result<(), String> {
        if self.mapped {
            self.conn
                .unmap_window(self.window)
                .map_err(|e| e.to_string())?;
            self.conn.flush().map_err(|e| e.to_string())?;
            self.mapped = false;
        }
        Ok(())
    }
}

impl Drop for X11PillSurface {
    fn drop(&mut self) {
        let _ = self.conn.destroy_window(self.window);
        let _ = self.conn.free_gc(self.gc);
        let _ = self.conn.free_colormap(self.colormap);
        let _ = self.conn.flush();
    }
}
