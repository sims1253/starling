//! Windows floating pill surface using a layered, topmost, non-activating,
//! click-through popup window with `WDA_EXCLUDEFROMCAPTURE` screen-share
//! exclusion.

use std::ptr;
use std::sync::OnceLock;

use tiny_skia::Pixmap;
use windows_sys::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, SIZE, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, SelectObject, AC_SRC_ALPHA,
    AC_SRC_OVER, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, BLENDFUNCTION, DIB_RGB_COLORS, HBITMAP,
    HDC, HGDIOBJ,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetSystemMetrics,
    PeekMessageW, RegisterClassExW, SetWindowDisplayAffinity, ShowWindow, TranslateMessage,
    UpdateLayeredWindow, MSG, PM_REMOVE, SM_CXSCREEN, SM_CYSCREEN, SW_HIDE, SW_SHOWNOACTIVATE,
    ULW_ALPHA, WDA_EXCLUDEFROMCAPTURE, WM_ERASEBKGND, WNDCLASSEXW, WS_EX_LAYERED,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};

use crate::surface::{PillPlacement, PillSurface, PillSurfaceConfig};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleW(lp_module_name: *const u16) -> *mut core::ffi::c_void;
}

unsafe extern "system" fn pill_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == WM_ERASEBKGND {
        return 1;
    }
    DefWindowProcW(hwnd, msg, wparam, lparam)
}

fn ensure_pill_window_class() -> Result<&'static [u16], String> {
    static CLASS_NAME: OnceLock<Result<Vec<u16>, String>> = OnceLock::new();
    let res = CLASS_NAME.get_or_init(|| {
        let name: Vec<u16> = "StarlingPillWindow\0".encode_utf16().collect();
        unsafe {
            let hinstance = GetModuleHandleW(ptr::null());
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0,
                lpfnWndProc: Some(pill_wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinstance,
                hIcon: ptr::null_mut(),
                hCursor: ptr::null_mut(),
                hbrBackground: ptr::null_mut(),
                lpszMenuName: ptr::null(),
                lpszClassName: name.as_ptr(),
                hIconSm: ptr::null_mut(),
            };
            let atom = RegisterClassExW(&wc);
            if atom == 0 {
                // ERROR_CLASS_ALREADY_EXISTS (1410) is benign across retries.
                const ERROR_CLASS_ALREADY_EXISTS: u32 = 1410;
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn GetLastError() -> u32;
                }
                let err = GetLastError();
                if err != ERROR_CLASS_ALREADY_EXISTS {
                    return Err(format!("RegisterClassExW failed for pill window (error {err})"));
                }
            }
        }
        Ok(name)
    });
    match res {
        Ok(name) => Ok(name.as_slice()),
        Err(err) => Err(err.clone()),
    }
}

pub struct WindowsPillSurface {
    hwnd: HWND,
    config: PillSurfaceConfig,
    mem_dc: HDC,
    dib: HBITMAP,
    dib_bits: *mut u8,
    dib_size: (i32, i32),
    old_bmp: HGDIOBJ,
    visible: bool,
    last_rect: Option<(i32, i32, i32, i32)>,
}

impl WindowsPillSurface {
    pub fn new(config: PillSurfaceConfig) -> Result<Self, String> {
        let class_name = ensure_pill_window_class()?;
        let mut ex_style = WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_LAYERED;
        if config.click_through {
            ex_style |= WS_EX_TRANSPARENT;
        }
        let title: Vec<u16> = "Starling Pill\0".encode_utf16().collect();
        let hinstance = unsafe { GetModuleHandleW(ptr::null()) };
        let hwnd = unsafe {
            CreateWindowExW(
                ex_style,
                class_name.as_ptr(),
                title.as_ptr(),
                WS_POPUP,
                0,
                0,
                384,
                80,
                ptr::null_mut(),
                ptr::null_mut(),
                hinstance,
                ptr::null_mut(),
            )
        };
        if hwnd.is_null() {
            return Err("CreateWindowExW failed for pill window".to_string());
        }
        let mem_dc = unsafe { CreateCompatibleDC(ptr::null_mut()) };
        if mem_dc.is_null() {
            unsafe {
                let _ = DestroyWindow(hwnd);
            }
            return Err("CreateCompatibleDC failed for pill surface".to_string());
        }
        if config.screen_share_excluded {
            unsafe {
                const WDA_MONITOR: u32 = 0x0000_0001;
                if SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE) == 0 {
                    // Older Windows 10 builds (< 2004) lack WDA_EXCLUDEFROMCAPTURE.
                    if SetWindowDisplayAffinity(hwnd, WDA_MONITOR) == 0 {
                        log::warn!("SetWindowDisplayAffinity failed; pill may appear in screen shares");
                    }
                }
            }
        }
        Ok(Self {
            hwnd,
            config,
            mem_dc,
            dib: ptr::null_mut(),
            dib_bits: ptr::null_mut(),
            dib_size: (0, 0),
            old_bmp: ptr::null_mut(),
            visible: false,
            last_rect: None,
        })
    }

    fn release_dib(&mut self) {
        unsafe {
            if !self.old_bmp.is_null() && !self.mem_dc.is_null() {
                let _ = SelectObject(self.mem_dc, self.old_bmp);
                self.old_bmp = ptr::null_mut();
            }
            if !self.dib.is_null() {
                let _ = DeleteObject(self.dib as _);
                self.dib = ptr::null_mut();
            }
        }
        self.dib_bits = ptr::null_mut();
        self.dib_size = (0, 0);
    }

    fn ensure_dib(&mut self, w: i32, h: i32) -> Result<(), String> {
        if !self.dib.is_null() && !self.dib_bits.is_null() && self.dib_size == (w, h) {
            return Ok(());
        }
        self.release_dib();
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h, // top-down DIB
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                ..unsafe { std::mem::zeroed() }
            },
            bmiColors: [unsafe { std::mem::zeroed() }; 1],
        };
        let mut bits: *mut std::ffi::c_void = ptr::null_mut();
        let dib = unsafe {
            CreateDIBSection(
                self.mem_dc,
                &bmi,
                DIB_RGB_COLORS,
                &mut bits,
                ptr::null_mut(),
                0,
            )
        };
        if dib.is_null() || bits.is_null() {
            if !dib.is_null() {
                unsafe {
                    let _ = DeleteObject(dib as _);
                }
            }
            return Err("CreateDIBSection failed for pill surface".to_string());
        }
        let old = unsafe { SelectObject(self.mem_dc, dib as _) };
        self.dib = dib;
        self.dib_bits = bits as *mut u8;
        self.dib_size = (w, h);
        self.old_bmp = old;
        Ok(())
    }
}

impl PillSurface for WindowsPillSurface {
    fn placement(&self) -> PillPlacement {
        PillPlacement::AnchoredBottomCenter {
            backend: "win32-layered-popup".to_string(),
        }
    }

    fn present(&mut self, pixmap: &Pixmap, _logical_w: u32, _logical_h: u32) -> Result<(), String> {
        let w = pixmap.width() as i32;
        let h = pixmap.height() as i32;
        if w <= 0 || h <= 0 {
            return Ok(());
        }
        self.ensure_dib(w, h)?;

        let screen_w = unsafe { GetSystemMetrics(SM_CXSCREEN) };
        let screen_h = unsafe { GetSystemMetrics(SM_CYSCREEN) };
        let dst_pt = POINT {
            x: (screen_w - w) / 2,
            y: (screen_h - h - self.config.bottom_margin_px).max(0),
        };
        let src_pt = POINT { x: 0, y: 0 };
        let size = SIZE { cx: w, cy: h };
        let rect = (dst_pt.x, dst_pt.y, w, h);
        let geometry_changed = !self.visible || self.last_rect != Some(rect);

        unsafe {
            let src = pixmap.data();
            let dst = std::slice::from_raw_parts_mut(self.dib_bits, src.len());
            // Convert premultiplied RGBA -> premultiplied BGRA.
            for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                d[0] = s[2];
                d[1] = s[1];
                d[2] = s[0];
                d[3] = s[3];
            }
            let blend = BLENDFUNCTION {
                BlendOp: AC_SRC_OVER as u8,
                BlendFlags: 0,
                SourceConstantAlpha: 255,
                AlphaFormat: AC_SRC_ALPHA as u8,
            };
            let ppt_dst = if geometry_changed {
                &dst_pt as *const POINT
            } else {
                ptr::null()
            };
            let psize = if geometry_changed {
                &size as *const SIZE
            } else {
                ptr::null()
            };
            if UpdateLayeredWindow(
                self.hwnd,
                ptr::null_mut(),
                ppt_dst,
                psize,
                self.mem_dc,
                &src_pt,
                COLORREF::default(),
                &blend,
                ULW_ALPHA,
            ) == 0
            {
                self.last_rect = None;
                log::warn!("UpdateLayeredWindow failed for Windows pill");
            } else {
                self.last_rect = Some(rect);
                if !self.visible {
                    let _ = ShowWindow(self.hwnd, SW_SHOWNOACTIVATE);
                    self.visible = true;
                }
            }
        }
        Ok(())
    }

    fn hide(&mut self) -> Result<(), String> {
        if self.visible {
            unsafe {
                let _ = ShowWindow(self.hwnd, SW_HIDE);
            }
            self.visible = false;
        }
        Ok(())
    }

    fn pump_messages(&mut self) {
        unsafe {
            let mut msg: MSG = std::mem::zeroed();
            while PeekMessageW(&mut msg, ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }
}

impl Drop for WindowsPillSurface {
    fn drop(&mut self) {
        self.release_dib();
        unsafe {
            if !self.mem_dc.is_null() {
                let _ = DeleteDC(self.mem_dc);
                self.mem_dc = ptr::null_mut();
            }
            if !self.hwnd.is_null() {
                let _ = DestroyWindow(self.hwnd);
            }
        }
    }
}
