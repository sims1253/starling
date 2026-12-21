//! Windows floating pill surface using a layered, topmost, non-activating,
//! click-through popup window with `WDA_EXCLUDEFROMCAPTURE` screen-share
//! exclusion.

use std::ptr;

use tiny_skia::Pixmap;
use windows_sys::Win32::Foundation::{COLORREF, HWND, POINT, SIZE};
use windows_sys::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, SelectObject, AC_SRC_ALPHA,
    AC_SRC_OVER, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, BLENDFUNCTION, DIB_RGB_COLORS,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DestroyWindow, GetSystemMetrics, SetWindowDisplayAffinity, ShowWindow,
    UpdateLayeredWindow, SM_CXSCREEN, SM_CYSCREEN, SW_HIDE, SW_SHOWNOACTIVATE, ULW_ALPHA,
    WDA_EXCLUDEFROMCAPTURE, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
    WS_EX_TRANSPARENT, WS_POPUP,
};

use crate::surface::{PillPlacement, PillSurface, PillSurfaceConfig};

pub struct WindowsPillSurface {
    hwnd: HWND,
    config: PillSurfaceConfig,
}

impl WindowsPillSurface {
    pub fn new(config: PillSurfaceConfig) -> Result<Self, String> {
        let mut ex_style = WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_LAYERED;
        if config.click_through {
            ex_style |= WS_EX_TRANSPARENT;
        }
        let class_name: Vec<u16> = "STATIC\0".encode_utf16().collect();
        let title: Vec<u16> = "Starling Pill\0".encode_utf16().collect();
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
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        if hwnd.is_null() {
            return Err("CreateWindowExW failed for pill window".to_string());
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
        Ok(Self { hwnd, config })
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
        let screen_w = unsafe { GetSystemMetrics(SM_CXSCREEN) };
        let screen_h = unsafe { GetSystemMetrics(SM_CYSCREEN) };
        let dst_pt = POINT {
            x: (screen_w - w) / 2,
            y: (screen_h - h - self.config.bottom_margin_px).max(0),
        };
        let src_pt = POINT { x: 0, y: 0 };
        let size = SIZE { cx: w, cy: h };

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

        unsafe {
            let mem_dc = CreateCompatibleDC(ptr::null_mut());
            if mem_dc.is_null() {
                return Err("CreateCompatibleDC failed".to_string());
            }
            let mut bits: *mut std::ffi::c_void = ptr::null_mut();
            let dib = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, ptr::null_mut(), 0);
            if !dib.is_null() {
                if !bits.is_null() {
                    let src = pixmap.data();
                    let dst = std::slice::from_raw_parts_mut(bits as *mut u8, src.len());
                    // Convert premultiplied RGBA → premultiplied BGRA.
                    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                        d[0] = s[2];
                        d[1] = s[1];
                        d[2] = s[0];
                        d[3] = s[3];
                    }
                    let old = SelectObject(mem_dc, dib);
                    let blend = BLENDFUNCTION {
                        BlendOp: AC_SRC_OVER as u8,
                        BlendFlags: 0,
                        SourceConstantAlpha: 255,
                        AlphaFormat: AC_SRC_ALPHA as u8,
                    };
                    if UpdateLayeredWindow(
                        self.hwnd,
                        ptr::null_mut(),
                        &dst_pt,
                        &size,
                        mem_dc,
                        &src_pt,
                        COLORREF::default(),
                        &blend,
                        ULW_ALPHA,
                    ) == 0
                    {
                        log::warn!("UpdateLayeredWindow failed for Windows pill");
                    }
                    let _ = SelectObject(mem_dc, old);
                }
                let _ = DeleteObject(dib);
            }
            let _ = DeleteDC(mem_dc);
            let _ = ShowWindow(self.hwnd, SW_SHOWNOACTIVATE);
        }
        Ok(())
    }

    fn hide(&mut self) -> Result<(), String> {
        unsafe {
            let _ = ShowWindow(self.hwnd, SW_HIDE);
        }
        Ok(())
    }

    fn pump_messages(&mut self) {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            DispatchMessageW, PeekMessageW, TranslateMessage, MSG, PM_REMOVE,
        };
        unsafe {
            let mut msg: MSG = std::mem::zeroed();
            while PeekMessageW(&mut msg, self.hwnd, 0, 0, PM_REMOVE) != 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }
}

impl Drop for WindowsPillSurface {
    fn drop(&mut self) {
        unsafe {
            let _ = DestroyWindow(self.hwnd);
        }
    }
}
