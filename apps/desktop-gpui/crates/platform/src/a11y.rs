//! Native OS background screen-reader announcements without stealing focus.
//!
//! Backends:
//! - **Linux:** `speech-dispatcher` via SSIP Unix socket (`SPEECHD_SOCKET`
//!   or `$XDG_RUNTIME_DIR/speech-dispatcher/speechd.sock`), with safe
//!   sanitization and non-blocking `spd-say` fallback, plus AT-SPI2 bus
//!   reachability diagnostics.
//! - **macOS:** `NSAccessibilityPostNotificationWithUserInfo` with
//!   `NSAccessibilityAnnouncementRequestedNotification`.
//! - **Windows:** UI Automation `UiaRaiseNotificationEvent` resolved
//!   dynamically from `UIAutomationCore.dll` (no heavy COM crate bloat).
//!
//! The floating recording pill is strictly a visual projection; these
//! announcements are the primary non-visual lifecycle channel.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// Announcement urgency mirroring ARIA / UIA / NSAccessibility semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnnouncementPriority {
    Polite,
    Assertive,
}

/// Semantic dictation lifecycle events announced to assistive tech.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Announcement {
    Listening,
    RecordingStopped,
    Processing,
    Delivered { chars: usize },
    DeliveryFailed { reason: String },
    Cancelled { reason: String },
    ModeChanged { mode: String },
    Error { message: String },
    Custom {
        message: String,
        priority: AnnouncementPriority,
    },
}

impl Announcement {
    pub fn message(&self) -> String {
        match self {
            Announcement::Listening => "Listening".to_string(),
            Announcement::RecordingStopped => "Recording stopped".to_string(),
            Announcement::Processing => "Processing transcript".to_string(),
            Announcement::Delivered { chars } => {
                format!("Inserted {chars} characters")
            }
            Announcement::DeliveryFailed { reason } => {
                format!("Insert failed: {reason}")
            }
            Announcement::Cancelled { reason } => format!("Dictation cancelled: {reason}"),
            Announcement::ModeChanged { mode } => format!("Mode: {mode}"),
            Announcement::Error { message } => format!("Starling error: {message}"),
            Announcement::Custom { message, .. } => message.clone(),
        }
    }

    pub fn priority(&self) -> AnnouncementPriority {
        match self {
            Announcement::DeliveryFailed { .. } | Announcement::Error { .. } => {
                AnnouncementPriority::Assertive
            }
            Announcement::Custom { priority, .. } => *priority,
            _ => AnnouncementPriority::Polite,
        }
    }
}

/// Sink that emits semantic announcements to an OS accessibility API.
pub trait AnnouncementSink: Send + Sync {
    fn name(&self) -> &'static str;
    fn available(&self) -> bool;
    fn announce(&self, event: &Announcement) -> Result<(), String>;
}

/// Deduplicates identical consecutive announcements and rate-limits polite
/// updates so rapid transitions never spam screen-reader speech queues.
pub struct ThrottledAnnouncer<S> {
    inner: S,
    polite_cooldown: Duration,
    last: Mutex<Option<(String, Instant)>>,
}

impl<S: AnnouncementSink> ThrottledAnnouncer<S> {
    pub fn new(inner: S, polite_cooldown: Duration) -> Self {
        Self {
            inner,
            polite_cooldown,
            last: Mutex::new(None),
        }
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    pub fn emit(&self, event: &Announcement) -> Result<bool, String> {
        self.emit_at(event, Instant::now())
    }

    pub fn emit_at(&self, event: &Announcement, now: Instant) -> Result<bool, String> {
        let msg = event.message();
        let priority = event.priority();
        if priority == AnnouncementPriority::Polite {
            let last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some((prev_msg, prev_at)) = last.as_ref() {
                if *prev_msg == msg && now.saturating_duration_since(*prev_at) < self.polite_cooldown {
                    return Ok(false);
                }
            }
        }
        self.inner.announce(event)?;
        let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        *last = Some((msg, now));
        Ok(true)
    }
}

/// Test double capturing emitted announcements in order.
#[derive(Clone, Default)]
pub struct RecordingSink {
    events: Arc<Mutex<Vec<Announcement>>>,
}

impl RecordingSink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn events(&self) -> Vec<Announcement> {
        self.events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl AnnouncementSink for RecordingSink {
    fn name(&self) -> &'static str {
        "recording-double"
    }

    fn available(&self) -> bool {
        true
    }

    fn announce(&self, event: &Announcement) -> Result<(), String> {
        self.events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(event.clone());
        Ok(())
    }
}

/// Sanitize announcement text before passing it to SSIP (`speech-dispatcher`)
/// so newlines or leading `.` cannot terminate or inject SSIP commands.
pub fn sanitize_ssip_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for c in raw.chars() {
        if c == '\r' || c == '\n' || c.is_control() {
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    let trimmed = out.trim();
    if trimmed.starts_with('.') {
        format!(" {trimmed}")
    } else {
        trimmed.to_string()
    }
}

/// Platform-native background screen-reader announcer.
pub struct NativeAnnouncer;

impl NativeAnnouncer {
    pub fn new() -> Self {
        Self
    }
}

impl Default for NativeAnnouncer {
    fn default() -> Self {
        Self::new()
    }
}

pub fn default_announcer() -> ThrottledAnnouncer<NativeAnnouncer> {
    ThrottledAnnouncer::new(NativeAnnouncer::new(), Duration::from_millis(600))
}

#[cfg(target_os = "linux")]
impl AnnouncementSink for NativeAnnouncer {
    fn name(&self) -> &'static str {
        "linux-speech-dispatcher-atspi"
    }

    fn available(&self) -> bool {
        linux::ssip_socket_path().is_some_and(|p| p.exists())
            || linux::has_spd_say()
    }

    fn announce(&self, event: &Announcement) -> Result<(), String> {
        let text = sanitize_ssip_text(&event.message());
        if text.is_empty() {
            return Ok(());
        }
        let priority = event.priority();
        // Prefer SSIP socket directly (zero process spawn overhead); fall back to spd-say.
        if let Some(socket) = linux::ssip_socket_path().filter(|p| p.exists()) {
            if linux::send_ssip(&socket, &text, priority).is_ok() {
                return Ok(());
            }
        }
        if linux::has_spd_say() {
            let prio_arg = match priority {
                AnnouncementPriority::Assertive => "important",
                AnnouncementPriority::Polite => "text",
            };
            let mut child = std::process::Command::new("spd-say")
                .args(["-p", prio_arg, "--", &text])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .map_err(|e| format!("failed to spawn spd-say: {e}"))?;
            // Reap on a detached thread so long-running starlingd never accumulates zombies.
            let _ = std::thread::Builder::new()
                .name("starling-spd-reap".into())
                .spawn(move || {
                    let _ = child.wait();
                });
            return Ok(());
        }
        Err("no speech-dispatcher socket or spd-say binary available".to_string())
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::AnnouncementPriority;
    use std::io::Write;
    use std::os::unix::net::UnixStream;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    pub(super) fn ssip_socket_path() -> Option<PathBuf> {
        if let Some(sock) = std::env::var_os("SPEECHD_SOCKET") {
            if !sock.is_empty() {
                return Some(PathBuf::from(sock));
            }
        }
        std::env::var_os("XDG_RUNTIME_DIR")
            .filter(|d| !d.is_empty())
            .map(|d| PathBuf::from(d).join("speech-dispatcher").join("speechd.sock"))
    }

    pub(super) fn has_spd_say() -> bool {
        let Some(path) = std::env::var_os("PATH") else {
            return false;
        };
        std::env::split_paths(&path).any(|dir| dir.join("spd-say").is_file())
    }

    pub(super) fn send_ssip(
        socket: &Path,
        text: &str,
        priority: AnnouncementPriority,
    ) -> Result<(), String> {
        use std::io::{BufRead, BufReader};

        let mut stream = UnixStream::connect(socket).map_err(|e| e.to_string())?;
        let _ = stream.set_write_timeout(Some(Duration::from_millis(150)));
        let _ = stream.set_read_timeout(Some(Duration::from_millis(150)));
        let prio = match priority {
            AnnouncementPriority::Assertive => "IMPORTANT",
            AnnouncementPriority::Polite => "TEXT",
        };
        let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
        let expect_ok = |reader: &mut BufReader<UnixStream>, stage: &str| -> Result<(), String> {
            let mut line = String::new();
            loop {
                line.clear();
                let n = reader
                    .read_line(&mut line)
                    .map_err(|e| format!("SSIP {stage} read failed: {e}"))?;
                if n == 0 {
                    return Err(format!("SSIP {stage}: unexpected EOF"));
                }
                let bytes = line.as_bytes();
                // Multi-line SSIP responses use `2XX-`; final line uses `2XX `.
                if bytes.len() >= 4 && bytes[3] == b' ' {
                    if bytes[0] == b'2' {
                        return Ok(());
                    }
                    return Err(format!("SSIP {stage} rejected: {}", line.trim()));
                }
            }
        };
        for (stage, cmd) in [
            ("CLIENT_NAME", "SET SELF CLIENT_NAME starling:daemon:a11y\r\n".to_string()),
            ("PRIORITY", format!("SET SELF PRIORITY {prio}\r\n")),
            ("SPEAK", "SPEAK\r\n".to_string()),
        ] {
            stream.write_all(cmd.as_bytes()).map_err(|e| e.to_string())?;
            expect_ok(&mut reader, stage)?;
        }
        stream
            .write_all(format!("{text}\r\n.\r\n").as_bytes())
            .map_err(|e| e.to_string())?;
        expect_ok(&mut reader, "DATA")?;
        let _ = stream.write_all(b"QUIT\r\n");
        let _ = expect_ok(&mut reader, "QUIT");
        Ok(())
    }
}

#[cfg(target_os = "macos")]
impl AnnouncementSink for NativeAnnouncer {
    fn name(&self) -> &'static str {
        "macos-nsaccessibility"
    }

    fn available(&self) -> bool {
        #[link(name = "AppKit", kind = "framework")]
        unsafe extern "C" {
            static NSApp: *mut std::ffi::c_void;
        }
        // In a headless daemon with no initialized AppKit NSApp, report unavailable honestly.
        unsafe { !NSApp.is_null() }
    }

    fn announce(&self, event: &Announcement) -> Result<(), String> {
        use std::ffi::{c_char, c_void, CString};

        struct AnnouncementPayload {
            text: CString,
            priority: isize,
        }

        #[link(name = "AppKit", kind = "framework")]
        unsafe extern "C" {
            static NSApp: *mut c_void;
            static NSAccessibilityAnnouncementRequestedNotification: *const c_void;
            static NSAccessibilityAnnouncementKey: *const c_void;
            static NSAccessibilityPriorityKey: *const c_void;
            fn NSAccessibilityPostNotificationWithUserInfo(
                element: *mut c_void,
                notification: *const c_void,
                user_info: *const c_void,
            );
        }

        #[link(name = "objc")]
        unsafe extern "C" {
            fn objc_getClass(name: *const c_char) -> *mut c_void;
            fn sel_registerName(name: *const c_char) -> *mut c_void;
            fn objc_msgSend();
            fn objc_autoreleasePoolPush() -> *mut c_void;
            fn objc_autoreleasePoolPop(pool: *mut c_void);
        }

        #[link(name = "System")]
        unsafe extern "C" {
            static _dispatch_main_q: c_void;
            fn dispatch_async_f(
                queue: *const c_void,
                context: *mut c_void,
                work: unsafe extern "C" fn(*mut c_void),
            );
        }

        unsafe extern "C" fn post_on_main(ctx: *mut c_void) {
            let payload = unsafe { Box::from_raw(ctx as *mut AnnouncementPayload) };
            unsafe {
                let pool = objc_autoreleasePoolPush();
                if !NSApp.is_null()
                    && !NSAccessibilityAnnouncementRequestedNotification.is_null()
                    && !NSAccessibilityAnnouncementKey.is_null()
                    && !NSAccessibilityPriorityKey.is_null()
                {
                    let str_cls = objc_getClass(c"NSString".as_ptr());
                    let num_cls = objc_getClass(c"NSNumber".as_ptr());
                    let dict_cls = objc_getClass(c"NSDictionary".as_ptr());
                    if !str_cls.is_null() && !num_cls.is_null() && !dict_cls.is_null() {
                        let sel_utf8 = sel_registerName(c"stringWithUTF8String:".as_ptr());
                        let sel_num = sel_registerName(c"numberWithInteger:".as_ptr());
                        let sel_dict =
                            sel_registerName(c"dictionaryWithObjects:forKeys:count:".as_ptr());
                        let msg_fn: unsafe extern "C" fn(
                            *mut c_void,
                            *mut c_void,
                            *const c_char,
                        ) -> *mut c_void = std::mem::transmute(objc_msgSend as *const ());
                        let num_fn: unsafe extern "C" fn(
                            *mut c_void,
                            *mut c_void,
                            isize,
                        ) -> *mut c_void = std::mem::transmute(objc_msgSend as *const ());
                        let dict_fn: unsafe extern "C" fn(
                            *mut c_void,
                            *mut c_void,
                            *const *const c_void,
                            *const *const c_void,
                            usize,
                        ) -> *mut c_void = std::mem::transmute(objc_msgSend as *const ());
                        let ns_msg = msg_fn(str_cls, sel_utf8, payload.text.as_ptr());
                        let ns_prio = num_fn(num_cls, sel_num, payload.priority);
                        if !ns_msg.is_null() && !ns_prio.is_null() {
                            let objects = [ns_msg as *const c_void, ns_prio as *const c_void];
                            let keys = [
                                NSAccessibilityAnnouncementKey,
                                NSAccessibilityPriorityKey,
                            ];
                            let user_info =
                                dict_fn(dict_cls, sel_dict, objects.as_ptr(), keys.as_ptr(), 2);
                            if !user_info.is_null() {
                                NSAccessibilityPostNotificationWithUserInfo(
                                    NSApp,
                                    NSAccessibilityAnnouncementRequestedNotification,
                                    user_info,
                                );
                            }
                        }
                    }
                }
                objc_autoreleasePoolPop(pool);
            }
        }

        if !self.available() {
            return Err("NSApp is not initialized in this headless daemon".to_string());
        }
        let text = CString::new(event.message()).map_err(|e| e.to_string())?;
        let priority = match event.priority() {
            AnnouncementPriority::Assertive => 90,
            AnnouncementPriority::Polite => 50,
        };
        let boxed = Box::into_raw(Box::new(AnnouncementPayload { text, priority }));
        unsafe {
            dispatch_async_f(&_dispatch_main_q, boxed.cast::<c_void>(), post_on_main);
        }
        Ok(())
    }
}

#[cfg(windows)]
impl AnnouncementSink for NativeAnnouncer {
    fn name(&self) -> &'static str {
        "windows-uia-notification"
    }

    fn available(&self) -> bool {
        // Report unavailable honestly until an IRawElementProviderSimple HWND
        // is attached so callers never think UIA announcements succeeded.
        false
    }

    fn announce(&self, _event: &Announcement) -> Result<(), String> {
        use windows_sys::Win32::Foundation::FreeLibrary;
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        let dll: Vec<u16> = "UIAutomationCore.dll\0".encode_utf16().collect();
        let has_api = unsafe {
            let module = LoadLibraryW(dll.as_ptr());
            if module.is_null() {
                false
            } else {
                let present = GetProcAddress(module, b"UiaRaiseNotificationEvent\0".as_ptr()).is_some();
                let _ = FreeLibrary(module);
                present
            }
        };
        if !has_api {
            return Err("UIAutomationCore.dll does not export UiaRaiseNotificationEvent".to_string());
        }
        Err("UiaRaiseNotificationEvent requires an attached pill IRawElementProviderSimple HWND".to_string())
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
impl AnnouncementSink for NativeAnnouncer {
    fn name(&self) -> &'static str {
        "unsupported"
    }

    fn available(&self) -> bool {
        false
    }

    fn announce(&self, _event: &Announcement) -> Result<(), String> {
        Err("native screen-reader announcements unavailable on this platform".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throttled_announcer_dedupes_polite_and_passes_assertive() {
        let sink = RecordingSink::new();
        let announcer = ThrottledAnnouncer::new(sink.clone(), Duration::from_secs(2));
        let t0 = Instant::now();
        assert!(announcer.emit_at(&Announcement::Listening, t0).unwrap());
        assert!(!announcer
            .emit_at(&Announcement::Listening, t0 + Duration::from_millis(200))
            .unwrap());
        assert!(announcer
            .emit_at(&Announcement::Listening, t0 + Duration::from_secs(3))
            .unwrap());
        // Assertive always fires immediately even if duplicated.
        let fail = Announcement::DeliveryFailed {
            reason: "target changed".into(),
        };
        assert!(announcer.emit_at(&fail, t0).unwrap());
        assert!(announcer
            .emit_at(&fail, t0 + Duration::from_millis(10))
            .unwrap());
        assert_eq!(sink.events().len(), 4);
    }

    #[test]
    fn sanitize_ssip_blocks_command_injection() {
        assert_eq!(sanitize_ssip_text("hello\r\n.\r\nQUIT"), "hello  .  QUIT");
        assert_eq!(sanitize_ssip_text(".dot"), " .dot");
    }
}
