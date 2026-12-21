//! The macOS backend: identity from `AXUIElement` (Accessibility API),
//! typing through `CGEvent` with `set_string_from_utf16_unchecked` (chunked
//! to Quartz's 20-UTF-16-unit limit), and safe `Cmd+V` paste chord synthesis.
//!
//! # Identity
//!
//! A ref is `mac:<window_hash>:<ax_focus_hash>:<pid>` (all 32-bit hex except
//! decimal `pid`), fitting the crate's process-independent `parse_ref`
//! contract. Revalidation queries the system-wide Accessibility element for
//! the focused application's pid, focused window identity (excluding mutable
//! window titles so dirty-file title changes mid-typing never break
//! revalidation), and focused UI element identity.
//!
//! # Permissions
//!
//! Both `AXUIElement` inspection and `CGEventPost` require Accessibility
//! permission (`AXIsProcessTrusted()`). Without it, [`availability`]
//! returns `Err(InsertError::Unavailable)` with an actionable message
//! pointing at System Settings -> Privacy & Security -> Accessibility.
//!
//! # Surrounding text
//!
//! `surrounding_text` reads `AXValue` and `AXSelectedTextRange` from the
//! focused `AXUIElement`, after refusing any element whose `AXSubrole` is
//! `AXSecureTextField` (password fields are never read).

use std::ffi::c_void;
use std::ptr;

use core_foundation::base::{CFGetTypeID, CFRelease, CFRange, CFTypeID, CFTypeRef, TCFType};
use core_foundation::string::{CFString, CFStringRef};
use core_graphics::event::{CGEvent, CGEventFlags, CGEventTapLocation, CGKeyCode};
use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};

use crate::paste::PasteChord;
use crate::{
    deliver_in_chunks, format_ref, insertion_guards, merge_excluded_pids, parse_ref,
    wait_modifiers_released, weighed_segments, BackendKind, ChunkFailure, InsertError,
    InsertReceipt, InsertionBackend, Surrounding, SurroundingText, TargetCheck, TargetSnapshot,
};

/// Quartz `CGEventKeyboardSetUnicodeString` silently truncates strings
/// longer than 20 UTF-16 code units. Keep chunks strictly at or below 20
/// (surrogate pairs are never split by `weighed_segments`).
const MAC_CHUNK_UTF16_UNITS: usize = 20;

/// macOS virtual key codes (ANSI US layout).
const KVK_ANSI_V: CGKeyCode = 0x09;
const KVK_HELP_OR_INSERT: CGKeyCode = 0x72;

#[repr(C)]
struct __AXUIElement(c_void);
type AXUIElementRef = *const __AXUIElement;

#[repr(C)]
struct __AXValue(c_void);
type AXValueRef = *const __AXValue;

type AXError = i32;
const K_AX_ERROR_SUCCESS: AXError = 0;
const K_AX_VALUE_CF_RANGE_TYPE: u32 = 4;

#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    fn AXIsProcessTrusted() -> bool;
    fn AXUIElementCreateSystemWide() -> AXUIElementRef;
    fn AXUIElementGetTypeID() -> CFTypeID;
    fn AXUIElementCopyAttributeValue(
        element: AXUIElementRef,
        attribute: CFStringRef,
        value: *mut CFTypeRef,
    ) -> AXError;
    fn AXUIElementGetPid(element: AXUIElementRef, pid: *mut i32) -> AXError;
    fn AXValueGetTypeID() -> CFTypeID;
    fn AXValueGetValue(value: AXValueRef, the_type: u32, value_ptr: *mut c_void) -> bool;
    fn CFHash(cf: CFTypeRef) -> usize;
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGEventSourceFlagsState(state_id: u32) -> u64;
}

const TRACKED_MODIFIERS: [(u64, &str); 5] = [
    (CGEventFlags::CGEventFlagShift.bits(), "Shift"),
    (CGEventFlags::CGEventFlagControl.bits(), "Control"),
    (CGEventFlags::CGEventFlagAlternate.bits(), "Option"),
    (CGEventFlags::CGEventFlagCommand.bits(), "Command"),
    (CGEventFlags::CGEventFlagAlphaShift.bits(), "Caps Lock"),
];

/// Owned RAII wrapper around a `CFTypeRef` / `AXUIElementRef`.
struct OwnedCf(CFTypeRef);

impl OwnedCf {
    unsafe fn from_raw(ptr: CFTypeRef) -> Option<Self> {
        (!ptr.is_null()).then_some(Self(ptr))
    }

    fn as_ptr(&self) -> CFTypeRef {
        self.0
    }

    fn as_ax(&self) -> AXUIElementRef {
        self.0 as AXUIElementRef
    }
}

impl Drop for OwnedCf {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { CFRelease(self.0) };
        }
    }
}

fn new_event_source() -> Result<CGEventSource, InsertError> {
    CGEventSource::new(CGEventSourceStateID::HIDSystemState).map_err(|_| {
        InsertError::Unavailable {
            reason: "could not create a CoreGraphics event source".to_string(),
        }
    })
}

#[derive(Debug)]
pub struct MacOsBackend {
    excluded_pids: Vec<u32>,
}

impl Default for MacOsBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MacOsBackend {
    pub fn new() -> Self {
        Self::with_excluded_pids(Vec::new())
    }

    /// Refuse targets owned by any of `excluded_pids` or this process.
    pub fn with_excluded_pids(excluded_pids: Vec<u32>) -> Self {
        Self {
            excluded_pids: merge_excluded_pids(excluded_pids),
        }
    }

    fn chunk_check(&self, target_ref: &str) -> Result<(), InsertError> {
        wait_modifiers_released(|| Ok(held_modifier_names()))?;
        match live_target(target_ref)? {
            LiveTarget::Same { live_pid } if self.excluded_pids.contains(&live_pid) => {
                Err(InsertError::TargetIsStarling)
            }
            LiveTarget::Same { .. } => Ok(()),
            LiveTarget::Changed { actual } => Err(InsertError::TargetChanged {
                expected: target_ref.to_string(),
                actual,
            }),
            LiveTarget::Gone => Err(InsertError::TargetGone),
        }
    }
}

impl InsertionBackend for MacOsBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::MacOs
    }

    fn availability(&self) -> Result<(), InsertError> {
        if unsafe { AXIsProcessTrusted() } {
            Ok(())
        } else {
            Err(InsertError::Unavailable {
                reason: "Accessibility permission is not granted; enable Starling under \
                         System Settings -> Privacy & Security -> Accessibility"
                    .to_string(),
            })
        }
    }

    fn capture(&self) -> Result<TargetSnapshot, InsertError> {
        self.availability()?;
        let info = focused_info().ok_or_else(|| InsertError::Rejected {
            reason: "no focused macOS application or UI element".to_string(),
        })?;
        if self.excluded_pids.contains(&info.pid) {
            return Err(InsertError::TargetIsStarling);
        }
        Ok(TargetSnapshot {
            backend: BackendKind::MacOs,
            target_ref: format_ref(
                BackendKind::MacOs,
                info.window_hash,
                info.focus_hash,
                Some(info.pid),
            ),
            app: info.app,
            title: info.title,
            pid: Some(info.pid),
        })
    }

    fn revalidate(&self, target: &TargetSnapshot) -> Result<TargetCheck, InsertError> {
        Ok(match live_target(&target.target_ref)? {
            LiveTarget::Same { .. } => TargetCheck::Same,
            LiveTarget::Changed { actual } => TargetCheck::Changed {
                expected: target.target_ref.clone(),
                actual,
            },
            LiveTarget::Gone => TargetCheck::Gone,
        })
    }

    fn surrounding_text(&self, target: &TargetSnapshot) -> Surrounding {
        if !unsafe { AXIsProcessTrusted() } {
            return Surrounding::Unsupported;
        }
        let Some(info) = focused_info() else {
            return Surrounding::Unsupported;
        };
        let live_ref = format_ref(
            BackendKind::MacOs,
            info.window_hash,
            info.focus_hash,
            Some(info.pid),
        );
        if live_ref != target.target_ref {
            return Surrounding::Unsupported;
        }
        if info.subrole.as_deref() == Some("AXSecureTextField") {
            return Surrounding::Protected;
        }
        let Some(elem) = info.element else {
            return Surrounding::Unsupported;
        };
        let Some(value) = copy_string_attr(elem.as_ax(), "AXValue") else {
            return Surrounding::Unsupported;
        };
        let Some(range) = copy_range_attr(elem.as_ax(), "AXSelectedTextRange") else {
            return Surrounding::Unsupported;
        };
        let utf16: Vec<u16> = value.encode_utf16().collect();
        let start = (range.location.max(0) as usize).min(utf16.len());
        let len = range.length.max(0) as usize;
        let end = start.saturating_add(len).min(utf16.len());
        let before = String::from_utf16_lossy(&utf16[..start]);
        let after = String::from_utf16_lossy(&utf16[end..]);
        // Selected text is intentionally omitted from before/after so boundary
        // rules only inspect text strictly outside the selection; keep
        // selection None to preserve SurroundingText's range invariant.
        Surrounding::Text(SurroundingText {
            before,
            after,
            selection: None,
        })
    }

    fn insert(&self, target: &TargetSnapshot, text: &str) -> Result<InsertReceipt, InsertError> {
        self.insert_guarded(target, text, &|| None)
    }

    fn insert_guarded(
        &self,
        target: &TargetSnapshot,
        text: &str,
        stop: &dyn Fn() -> Option<InsertError>,
    ) -> Result<InsertReceipt, InsertError> {
        self.availability()?;
        insertion_guards(text, target.pid, &self.excluded_pids)?;
        if parse_ref(&target.target_ref).is_none() {
            return Err(InsertError::Rejected {
                reason: format!("malformed target ref: {}", target.target_ref),
            });
        }
        let segments = weighed_segments(text, MAC_CHUNK_UTF16_UNITS, char::len_utf16);
        deliver_in_chunks(
            text.chars().count(),
            &segments,
            || {
                if let Some(error) = stop() {
                    return Err(error);
                }
                self.chunk_check(&target.target_ref)?;
                stop().map_or(Ok(()), Err)
            },
            |segment, ()| {
                let units: Vec<u16> = segment.encode_utf16().collect();
                let down_src = new_event_source().map_err(|cause| ChunkFailure {
                    delivered: 0,
                    cause,
                })?;
                let up_src = new_event_source().map_err(|cause| ChunkFailure {
                    delivered: 0,
                    cause,
                })?;
                let down = CGEvent::new_keyboard_event(down_src, 0, true).map_err(|_| {
                    ChunkFailure {
                        delivered: 0,
                        cause: InsertError::Rejected {
                            reason: "could not construct CGEvent key-down".to_string(),
                        },
                    }
                })?;
                let up = CGEvent::new_keyboard_event(up_src, 0, false).map_err(|_| {
                    ChunkFailure {
                        delivered: 0,
                        cause: InsertError::Rejected {
                            reason: "could not construct CGEvent key-up".to_string(),
                        },
                    }
                })?;
                // Clear inherited modifier flags so synthetic Unicode text is
                // never interpreted as keyboard shortcuts; only attach the
                // UTF-16 payload to key-down (matching Quartz best practice).
                down.set_flags(CGEventFlags::CGEventFlagNull);
                up.set_flags(CGEventFlags::CGEventFlagNull);
                down.set_string_from_utf16_unchecked(&units);
                down.post(CGEventTapLocation::HID);
                up.post(CGEventTapLocation::HID);
                Ok(())
            },
        )
    }

    fn send_paste_chord(
        &self,
        target: &TargetSnapshot,
        chord: PasteChord,
        stop: &dyn Fn() -> Option<InsertError>,
    ) -> Result<(), InsertError> {
        self.availability()?;
        if target
            .pid
            .is_some_and(|pid| self.excluded_pids.contains(&pid))
        {
            return Err(InsertError::TargetIsStarling);
        }
        if let Some(error) = stop() {
            return Err(error);
        }
        self.chunk_check(&target.target_ref)?;
        if let Some(error) = stop() {
            return Err(error);
        }
        let (keycode, flags) = match chord {
            PasteChord::CmdV => (KVK_ANSI_V, CGEventFlags::CGEventFlagCommand),
            PasteChord::CtrlV => (KVK_ANSI_V, CGEventFlags::CGEventFlagControl),
            PasteChord::ShiftInsert => (KVK_HELP_OR_INSERT, CGEventFlags::CGEventFlagShift),
        };
        let down = CGEvent::new_keyboard_event(new_event_source()?, keycode, true).map_err(|_| {
            InsertError::Rejected {
                reason: "could not construct paste key-down event".to_string(),
            }
        })?;
        let up = CGEvent::new_keyboard_event(new_event_source()?, keycode, false).map_err(|_| {
            InsertError::Rejected {
                reason: "could not construct paste key-up event".to_string(),
            }
        })?;
        down.set_flags(flags);
        up.set_flags(flags);
        down.post(CGEventTapLocation::HID);
        up.post(CGEventTapLocation::HID);
        Ok(())
    }
}

struct FocusedInfo {
    pid: u32,
    app: Option<String>,
    title: Option<String>,
    subrole: Option<String>,
    window_hash: u32,
    focus_hash: u32,
    element: Option<OwnedCf>,
}

enum LiveTarget {
    Same { live_pid: u32 },
    Changed { actual: String },
    Gone,
}

fn live_target(target_ref: &str) -> Result<LiveTarget, InsertError> {
    let Some((_, window_hash, focus_hash, captured_pid)) = parse_ref(target_ref) else {
        return Err(InsertError::Rejected {
            reason: format!("malformed target ref: {target_ref}"),
        });
    };
    let Some(info) = focused_info() else {
        return Ok(LiveTarget::Gone);
    };
    if captured_pid == Some(info.pid)
        && window_hash == info.window_hash
        && focus_hash == info.focus_hash
    {
        return Ok(LiveTarget::Same { live_pid: info.pid });
    }
    Ok(LiveTarget::Changed {
        actual: format_ref(
            BackendKind::MacOs,
            info.window_hash,
            info.focus_hash,
            Some(info.pid),
        ),
    })
}

fn held_modifier_names() -> Option<Vec<String>> {
    let flags = unsafe { CGEventSourceFlagsState(CGEventSourceStateID::HIDSystemState as u32) };
    let held: Vec<String> = TRACKED_MODIFIERS
        .iter()
        .filter(|(bit, _)| flags & bit != 0)
        .map(|(_, name)| (*name).to_string())
        .collect();
    (!held.is_empty()).then_some(held)
}

fn focused_info() -> Option<FocusedInfo> {
    let system = unsafe { OwnedCf::from_raw(AXUIElementCreateSystemWide() as CFTypeRef) }?;
    let app_elem = copy_ax_element_attr(system.as_ax(), "AXFocusedApplication")?;
    let mut raw_pid: i32 = 0;
    if unsafe { AXUIElementGetPid(app_elem.as_ax(), &mut raw_pid) } != K_AX_ERROR_SUCCESS
        || raw_pid <= 0
    {
        return None;
    }
    let pid = raw_pid as u32;
    let app = copy_string_attr(app_elem.as_ax(), "AXTitle");
    let win_elem = copy_ax_element_attr(app_elem.as_ax(), "AXFocusedWindow");
    let title = win_elem
        .as_ref()
        .and_then(|w| copy_string_attr(w.as_ax(), "AXTitle"));
    let focus_elem = copy_ax_element_attr(app_elem.as_ax(), "AXFocusedUIElement");
    let subrole = focus_elem
        .as_ref()
        .and_then(|e| copy_string_attr(e.as_ax(), "AXSubrole"));
    let role = focus_elem
        .as_ref()
        .and_then(|e| copy_string_attr(e.as_ax(), "AXRole"));
    let identifier = focus_elem
        .as_ref()
        .and_then(|e| copy_string_attr(e.as_ax(), "AXIdentifier"));

    // Use CFHash for AXUIElement identity (CFEqual-consistent) and exclude
    // mutable window title so edits (e.g. " — Edited") do not break chunking.
    let win_cf_hash = win_elem
        .as_ref()
        .map(|w| unsafe { CFHash(w.as_ptr()) } as u64)
        .unwrap_or(0);
    let focus_cf_hash = focus_elem
        .as_ref()
        .map(|e| unsafe { CFHash(e.as_ptr()) } as u64)
        .unwrap_or(0);
    let window_hash = fnv1a_32_nonzero(&[
        &pid.to_le_bytes(),
        &win_cf_hash.to_le_bytes(),
        app.as_deref().unwrap_or("").as_bytes(),
    ]);
    let focus_hash = fnv1a_32_nonzero(&[
        &pid.to_le_bytes(),
        &focus_cf_hash.to_le_bytes(),
        role.as_deref().unwrap_or("").as_bytes(),
        subrole.as_deref().unwrap_or("").as_bytes(),
        identifier.as_deref().unwrap_or("").as_bytes(),
    ]);

    Some(FocusedInfo {
        pid,
        app,
        title,
        subrole,
        window_hash,
        focus_hash,
        element: focus_elem,
    })
}

fn fnv1a_32_nonzero(parts: &[&[u8]]) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for part in parts {
        for &byte in *part {
            hash ^= u32::from(byte);
            hash = hash.wrapping_mul(0x0100_0193);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash.max(1)
}

fn copy_ax_attr(element: AXUIElementRef, attr: &str) -> Option<OwnedCf> {
    let name = CFString::new(attr);
    let mut value: CFTypeRef = ptr::null();
    let err = unsafe {
        AXUIElementCopyAttributeValue(element, name.as_concrete_TypeRef(), &mut value)
    };
    if err != K_AX_ERROR_SUCCESS {
        return None;
    }
    unsafe { OwnedCf::from_raw(value) }
}

fn copy_ax_element_attr(element: AXUIElementRef, attr: &str) -> Option<OwnedCf> {
    let value = copy_ax_attr(element, attr)?;
    (unsafe { CFGetTypeID(value.as_ptr()) } == unsafe { AXUIElementGetTypeID() }).then_some(value)
}

fn copy_string_attr(element: AXUIElementRef, attr: &str) -> Option<String> {
    let value = copy_ax_attr(element, attr)?;
    let cf_type_id = unsafe { CFGetTypeID(value.as_ptr()) };
    if cf_type_id != unsafe { CFString::type_id() } {
        return None;
    }
    let cf_str = unsafe { CFString::wrap_under_get_rule(value.as_ptr() as CFStringRef) };
    Some(cf_str.to_string())
}

fn copy_range_attr(element: AXUIElementRef, attr: &str) -> Option<CFRange> {
    let value = copy_ax_attr(element, attr)?;
    if unsafe { CFGetTypeID(value.as_ptr()) } != unsafe { AXValueGetTypeID() } {
        return None;
    }
    let mut range = CFRange {
        location: 0,
        length: 0,
    };
    let ok = unsafe {
        AXValueGetValue(
            value.as_ptr() as AXValueRef,
            K_AX_VALUE_CF_RANGE_TYPE,
            (&mut range as *mut CFRange).cast(),
        )
    };
    ok.then_some(range)
}
