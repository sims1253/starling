//! OS clipboard save/write/conditional-restore backend for
//! `starling_insertion::paste::ClipboardAccess`.

use starling_insertion::paste::{ClipboardAccess, ClipboardSnapshot};
use starling_insertion::InsertError;

/// Default system clipboard implementation.
///
/// - **Linux Wayland:** uses `wl-paste` / `wl-copy` when installed, with a
///   content FNV-1a change token.
/// - **Linux X11:** uses `xclip` (or `xsel`) when installed, with a content
///   FNV-1a change token.
/// - **macOS:** uses `NSPasteboard` via `pbpaste`/`pbcopy` (or returns an
///   honest error if unavailable).
/// - **Windows:** uses Win32 `OpenClipboard` + `GetClipboardSequenceNumber`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClipboard;

impl SystemClipboard {
    pub fn new() -> Self {
        Self
    }
}

fn content_token(text: Option<&str>) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    match text {
        None => hash ^= 0x01,
        Some(s) => {
            hash ^= 0x02;
            for b in s.as_bytes() {
                hash ^= u64::from(*b);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    hash
}

#[cfg(target_os = "linux")]
impl ClipboardAccess for SystemClipboard {
    fn save(&self) -> Result<ClipboardSnapshot, InsertError> {
        let text = read_linux_clipboard()?;
        let token = content_token(text.as_deref());
        Ok(ClipboardSnapshot { text, token })
    }

    fn write_text(&self, text: &str) -> Result<u64, InsertError> {
        write_linux_clipboard(text)?;
        Ok(content_token(Some(text)))
    }

    fn restore_if_unchanged(
        &self,
        snapshot: &ClipboardSnapshot,
        written_token: u64,
    ) -> Result<bool, InsertError> {
        let current = read_linux_clipboard()?;
        if content_token(current.as_deref()) != written_token {
            return Ok(false);
        }
        match &snapshot.text {
            Some(previous) => write_linux_clipboard(previous)?,
            // Do not overwrite/clear non-text clipboard contents (images, files, RTF).
            None => return Ok(false),
        }
        Ok(true)
    }
}

#[cfg(target_os = "linux")]
fn read_linux_clipboard() -> Result<Option<String>, InsertError> {
    use std::process::Command;

    if crate::shortcut::wayland_session() {
        let out = Command::new("wl-paste")
            .args(["--no-newline", "--type", "text/plain;charset=utf-8"])
            .output()
            .map_err(|e| InsertError::Unavailable {
                reason: format!("wl-paste unavailable ({e})"),
            })?;
        if out.status.success() {
            return Ok(Some(String::from_utf8_lossy(&out.stdout).into_owned()));
        }
        return Ok(None);
    }

    let out = Command::new("xclip")
        .args(["-selection", "clipboard", "-o"])
        .output();
    match out {
        Ok(out) if out.status.success() => {
            return Ok(Some(String::from_utf8_lossy(&out.stdout).into_owned()));
        }
        Ok(_) => return Ok(None),
        Err(_) => {}
    }

    let out = Command::new("xsel")
        .args(["--clipboard", "--output"])
        .output()
        .map_err(|e| InsertError::Unavailable {
            reason: format!("neither xclip nor xsel is available ({e})"),
        })?;
    if out.status.success() {
        Ok(Some(String::from_utf8_lossy(&out.stdout).into_owned()))
    } else {
        Ok(None)
    }
}

#[cfg(target_os = "linux")]
fn write_linux_clipboard(text: &str) -> Result<(), InsertError> {
    use std::io::Write;
    use std::process::{Command, Stdio};

        let mut child = if crate::shortcut::wayland_session() {
        Command::new("wl-copy")
            .args(["--type", "text/plain;charset=utf-8"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| InsertError::Unavailable {
                reason: format!("wl-copy unavailable ({e})"),
            })?
    } else {
        Command::new("xclip")
            .args(["-selection", "clipboard", "-in"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .or_else(|_| {
                Command::new("xsel")
                    .args(["--clipboard", "--input"])
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
            })
            .map_err(|e| InsertError::Unavailable {
                reason: format!("neither xclip nor xsel is available ({e})"),
            })?
    };
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(text.as_bytes())
            .map_err(|e| InsertError::Rejected {
                reason: format!("failed writing to clipboard tool: {e}"),
            })?;
    }
    let status = child.wait().map_err(|e| InsertError::Rejected {
        reason: format!("clipboard tool failed: {e}"),
    })?;
    if !status.success() {
        return Err(InsertError::Rejected {
            reason: format!("clipboard tool exited with {status}"),
        });
    }
    Ok(())
}


#[cfg(target_os = "macos")]
impl ClipboardAccess for SystemClipboard {
    fn save(&self) -> Result<ClipboardSnapshot, InsertError> {
        let out = std::process::Command::new("pbpaste")
            .output()
            .map_err(|e| InsertError::Unavailable {
                reason: format!("pbpaste unavailable ({e})"),
            })?;
        let text = if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).into_owned();
            (!s.is_empty()).then_some(s)
        } else {
            None
        };
        let token = content_token(text.as_deref());
        Ok(ClipboardSnapshot { text, token })
    }

    fn write_text(&self, text: &str) -> Result<u64, InsertError> {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let mut child = Command::new("pbcopy")
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| InsertError::Unavailable {
                reason: format!("pbcopy unavailable ({e})"),
            })?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(text.as_bytes())
                .map_err(|e| InsertError::Rejected {
                    reason: format!("pbcopy write failed: {e}"),
                })?;
        }
        let status = child.wait().map_err(|e| InsertError::Rejected {
            reason: format!("pbcopy failed: {e}"),
        })?;
        if !status.success() {
            return Err(InsertError::Rejected {
                reason: format!("pbcopy exited with {status}"),
            });
        }
        Ok(content_token(Some(text)))
    }

    fn restore_if_unchanged(
        &self,
        snapshot: &ClipboardSnapshot,
        written_token: u64,
    ) -> Result<bool, InsertError> {
        let current = self.save()?;
        if current.token != written_token {
            return Ok(false);
        }
        let text = match &snapshot.text {
            Some(prev) => prev.as_str(),
            // Preserve non-text clipboard entries (images, files, RTF).
            None => return Ok(false),
        };
        let _ = self.write_text(text)?;
        Ok(true)
    }
}

#[cfg(windows)]
impl ClipboardAccess for SystemClipboard {
    fn save(&self) -> Result<ClipboardSnapshot, InsertError> {
        use windows_sys::Win32::System::DataExchange::{
            CloseClipboard, GetClipboardData, GetClipboardSequenceNumber, OpenClipboard,
        };
        use windows_sys::Win32::System::Memory::{GlobalLock, GlobalSize, GlobalUnlock};
        const CF_UNICODETEXT: u32 = 13;

        unsafe {
            if OpenClipboard(std::ptr::null_mut()) == 0 {
                return Err(InsertError::Unavailable {
                    reason: "could not open Windows clipboard".to_string(),
                });
            }
            let seq = u64::from(GetClipboardSequenceNumber());
            let mut text = None;
            let handle = GetClipboardData(CF_UNICODETEXT);
            if !handle.is_null() {
                let max_units = (GlobalSize(handle) / std::mem::size_of::<u16>()).min(1 << 20);
                let ptr = GlobalLock(handle) as *const u16;
                if !ptr.is_null() && max_units > 0 {
                    let mut len = 0usize;
                    while len < max_units && *ptr.add(len) != 0 {
                        len += 1;
                    }
                    let slice = std::slice::from_raw_parts(ptr, len);
                    text = Some(String::from_utf16_lossy(slice));
                    let _ = GlobalUnlock(handle);
                }
            }
            let _ = CloseClipboard();
            Ok(ClipboardSnapshot { text, token: seq })
        }
    }

    fn write_text(&self, text: &str) -> Result<u64, InsertError> {
        use windows_sys::Win32::System::DataExchange::{
            CloseClipboard, EmptyClipboard, GetClipboardSequenceNumber, OpenClipboard,
            SetClipboardData,
        };
        use windows_sys::Win32::Foundation::GlobalFree;
        use windows_sys::Win32::System::Memory::{
            GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE,
        };
        const CF_UNICODETEXT: u32 = 13;

        let utf16: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
        let bytes = utf16.len() * std::mem::size_of::<u16>();

        unsafe {
            if OpenClipboard(std::ptr::null_mut()) == 0 {
                return Err(InsertError::Unavailable {
                    reason: "could not open Windows clipboard".to_string(),
                });
            }
            if EmptyClipboard() == 0 {
                let _ = CloseClipboard();
                return Err(InsertError::Rejected {
                    reason: "could not clear Windows clipboard".to_string(),
                });
            }
            let mem = GlobalAlloc(GMEM_MOVEABLE, bytes);
            if mem.is_null() {
                let _ = CloseClipboard();
                return Err(InsertError::Rejected {
                    reason: "out of memory allocating clipboard buffer".to_string(),
                });
            }
            let dst = GlobalLock(mem) as *mut u16;
            if dst.is_null() {
                let _ = GlobalFree(mem);
                let _ = CloseClipboard();
                return Err(InsertError::Rejected {
                    reason: "could not lock clipboard buffer".to_string(),
                });
            }
            std::ptr::copy_nonoverlapping(utf16.as_ptr(), dst, utf16.len());
            let _ = GlobalUnlock(mem);
            if SetClipboardData(CF_UNICODETEXT, mem).is_null() {
                let _ = GlobalFree(mem);
                let _ = CloseClipboard();
                return Err(InsertError::Rejected {
                    reason: "could not set Windows clipboard text".to_string(),
                });
            }
            let seq = u64::from(GetClipboardSequenceNumber());
            let _ = CloseClipboard();
            Ok(seq)
        }
    }

    fn restore_if_unchanged(
        &self,
        snapshot: &ClipboardSnapshot,
        written_token: u64,
    ) -> Result<bool, InsertError> {
        use windows_sys::Win32::System::DataExchange::{
            CloseClipboard, GetClipboardSequenceNumber, OpenClipboard,
        };
        let Some(prev) = snapshot.text.as_deref() else {
            // Preserve non-text clipboard formats (images, files, RTF).
            return Ok(false);
        };
        // Check sequence number inside OpenClipboard to eliminate TOCTOU races.
        let unchanged = unsafe {
            if OpenClipboard(std::ptr::null_mut()) == 0 {
                return Err(InsertError::Unavailable {
                    reason: "could not open Windows clipboard to restore".to_string(),
                });
            }
            let current = u64::from(GetClipboardSequenceNumber());
            let _ = CloseClipboard();
            current == written_token
        };
        if !unchanged {
            return Ok(false);
        }
        let _ = self.write_text(prev)?;
        Ok(true)
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
impl ClipboardAccess for SystemClipboard {
    fn save(&self) -> Result<ClipboardSnapshot, InsertError> {
        Err(InsertError::Unavailable {
            reason: "system clipboard is not supported on this platform".to_string(),
        })
    }

    fn write_text(&self, _text: &str) -> Result<u64, InsertError> {
        Err(InsertError::Unavailable {
            reason: "system clipboard is not supported on this platform".to_string(),
        })
    }

    fn restore_if_unchanged(
        &self,
        _snapshot: &ClipboardSnapshot,
        _written_token: u64,
    ) -> Result<bool, InsertError> {
        Ok(false)
    }
}
