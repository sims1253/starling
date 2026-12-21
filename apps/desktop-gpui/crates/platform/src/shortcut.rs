//! Multi-binding global shortcut parsing, validation, XDG trigger mapping,
//! `SourceGate`, and platform global hotkey listeners (X11, Win32, and
//! macOS `CGEventTap` + `global-hotkey` fallback).

use std::str::FromStr;
use std::sync::mpsc;
use std::time::Instant;

use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use serde::{Deserialize, Serialize};

/// Whether this process runs in a native Wayland session.
pub fn wayland_session() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty())
        || std::env::var("XDG_SESSION_TYPE")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("wayland"))
}

/// Actions that can be bound to global hotkeys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BindingAction {
    Dictate,
    Cancel,
    PasteLast,
    ToggleMode,
}

impl BindingAction {
    pub fn portal_id(self) -> &'static str {
        match self {
            BindingAction::Dictate => "record",
            BindingAction::Cancel => "cancel",
            BindingAction::PasteLast => "paste_last",
            BindingAction::ToggleMode => "toggle_mode",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            BindingAction::Dictate => "Dictate with Starling (hold to talk, or tap)",
            BindingAction::Cancel => "Cancel active Starling dictation",
            BindingAction::PasteLast => "Paste last Starling dictation",
            BindingAction::ToggleMode => "Cycle Starling dictation mode",
        }
    }
}

/// A validated recording shortcut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shortcut {
    hotkey: HotKey,
    text: String,
}

impl Shortcut {
    /// Parse and validate a shortcut in `global-hotkey` notation
    /// (`Ctrl+Shift+Space`, `Alt+D`, `F9`).
    pub fn parse(text: &str) -> Result<Shortcut, String> {
        let text = text.trim();
        if text.is_empty() {
            return Err("Enter a shortcut, for example Ctrl+Shift+Space or F9.".to_string());
        }
        let hotkey = HotKey::from_str(text).map_err(|err| {
            format!(
                "\"{text}\" is not a shortcut Starling can register ({err}). Use modifiers \
                 and one key, for example Ctrl+Shift+Space, Alt+D, or F9."
            )
        })?;
        if hotkey.key == Code::Escape {
            return Err("Escape is reserved for cancelling a take.".to_string());
        }
        if hotkey.mods.is_empty() && is_typing_key(hotkey.key) {
            return Err(format!(
                "{} on its own would take that key away from typing everywhere. Add a \
                 modifier, or use a key such as F9, Pause, or Insert.",
                key_label(hotkey.key)
            ));
        }
        Ok(Shortcut {
            hotkey,
            text: text.to_string(),
        })
    }

    pub fn hotkey(&self) -> HotKey {
        self.hotkey
    }

    pub fn id(&self) -> u32 {
        self.hotkey.id()
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn modifiers(&self) -> Modifiers {
        self.hotkey.mods
    }

    pub fn label(&self) -> String {
        let mods = self.hotkey.mods;
        let mut parts: Vec<String> = Vec::new();
        if mods.contains(Modifiers::META) {
            parts.push(if cfg!(target_os = "macos") { "⌘" } else { "Super" }.to_string());
        }
        if mods.contains(Modifiers::CONTROL) {
            parts.push("Ctrl".to_string());
        }
        if mods.contains(Modifiers::ALT) {
            parts.push(if cfg!(target_os = "macos") { "Option" } else { "Alt" }.to_string());
        }
        if mods.contains(Modifiers::SHIFT) {
            parts.push("Shift".to_string());
        }
        parts.push(key_label(self.hotkey.key));
        parts.join(" ")
    }

    /// XDG shortcuts-spec notation for `org.freedesktop.portal.GlobalShortcuts`
    /// (`CTRL+SHIFT+space`, `F9`).
    pub fn xdg_trigger(&self) -> Option<String> {
        let key = xkb_keysym(self.hotkey.key)?;
        let mods = self.hotkey.mods;
        let mut parts: Vec<String> = Vec::new();
        for (modifier, name) in [
            (Modifiers::CONTROL, "CTRL"),
            (Modifiers::ALT, "ALT"),
            (Modifiers::SHIFT, "SHIFT"),
            (Modifiers::META, "LOGO"),
        ] {
            if mods.contains(modifier) {
                parts.push(name.to_string());
            }
        }
        parts.push(key);
        Some(parts.join("+"))
    }
}

/// Multi-binding registry mapping actions to one or more shortcuts.
#[derive(Clone, Debug, Default)]
pub struct BindingSet {
    bindings: Vec<(BindingAction, Shortcut)>,
}

impl BindingSet {
    pub fn new() -> Self {
        Self {
            bindings: Vec::new(),
        }
    }

    pub fn with_binding(mut self, action: BindingAction, shortcut: Shortcut) -> Result<Self, String> {
        self.add(action, shortcut)?;
        Ok(self)
    }

    /// Add a binding, rejecting duplicate hotkeys mapped to different actions.
    pub fn add(&mut self, action: BindingAction, shortcut: Shortcut) -> Result<(), String> {
        if let Some((existing, _)) = self.bindings.iter().find(|(_, s)| s.id() == shortcut.id()) {
            if *existing != action {
                return Err(format!(
                    "{} is already bound to {existing:?}",
                    shortcut.label()
                ));
            }
            return Ok(());
        }
        self.bindings.push((action, shortcut));
        Ok(())
    }

    pub fn action_for_id(&self, hotkey_id: u32) -> Option<BindingAction> {
        self.bindings
            .iter()
            .find(|(_, s)| s.id() == hotkey_id)
            .map(|(action, _)| *action)
    }

    pub fn primary(&self, action: BindingAction) -> Option<&Shortcut> {
        self.bindings
            .iter()
            .find(|(a, _)| *a == action)
            .map(|(_, s)| s)
    }

    pub fn all(&self) -> &[(BindingAction, Shortcut)] {
        &self.bindings
    }
}

/// One system-wide shortcut event, timestamped on the listener thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlobalEvent {
    Pressed(Instant),
    Released(Instant),
    Escape(Instant),
}

impl GlobalEvent {
    pub fn at(self) -> Instant {
        match self {
            GlobalEvent::Pressed(at) | GlobalEvent::Released(at) | GlobalEvent::Escape(at) => at,
        }
    }
}

/// Action-tagged global hotkey event for multi-binding dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalHotkeyEvent {
    pub action: BindingAction,
    pub pressed: bool,
    pub at: Instant,
}

/// Drops duplicate X11 grab presses while the Wayland GlobalShortcuts portal
/// holds a binding, while preserving releases for presses already started.
#[derive(Debug, Default)]
pub struct SourceGate {
    held: bool,
}

impl SourceGate {
    pub fn admit(&mut self, event: GlobalEvent, portal_bound: bool) -> bool {
        match event {
            GlobalEvent::Escape(_) => true,
            GlobalEvent::Pressed(_) if portal_bound => false,
            GlobalEvent::Pressed(_) => {
                self.held = true;
                true
            }
            GlobalEvent::Released(_) => std::mem::take(&mut self.held) || !portal_bound,
        }
    }
}

/// Handle to a running OS global hotkey listener (multi-binding).
pub struct GlobalHotkeyListener {
    _manager: Option<GlobalHotKeyManager>,
    pub events: mpsc::Receiver<GlobalHotkeyEvent>,
    pub registration: Result<(), String>,
    pub backend: &'static str,
}

impl GlobalHotkeyListener {
    /// Register all bindings in `set` using the platform's native listener.
    pub fn start(set: &BindingSet) -> Self {
        let (tx, rx) = mpsc::channel();
        #[cfg(target_os = "macos")]
        {
            if let Ok(listener) = macos_tap::try_start(set.clone(), tx.clone()) {
                return listener;
            }
        }
        let manager = match GlobalHotKeyManager::new() {
            Ok(m) => m,
            Err(err) => {
                return Self {
                    _manager: None,
                    events: rx,
                    registration: Err(format!("could not initialize global hotkeys: {err}")),
                    backend: if wayland_session() {
                        "x11-xwayland"
                    } else if cfg!(windows) {
                        "win32"
                    } else if cfg!(target_os = "macos") {
                        "macos-carbon"
                    } else {
                        "x11"
                    },
                };
            }
        };
        let mut errors = Vec::new();
        for (_, shortcut) in set.all() {
            if let Err(err) = manager.register(shortcut.hotkey()) {
                errors.push(format!("{}: {err}", shortcut.label()));
            }
        }
        let lookup = set.clone();
        let _ = std::thread::Builder::new()
            .name("starling-hotkeys".into())
            .spawn(move || {
                let receiver = GlobalHotKeyEvent::receiver();
                loop {
                    if let Ok(ev) = receiver.recv() {
                        let at = Instant::now();
                        if let Some(action) = lookup.action_for_id(ev.id) {
                            let pressed = ev.state == HotKeyState::Pressed;
                            if tx
                                .send(GlobalHotkeyEvent {
                                    action,
                                    pressed,
                                    at,
                                })
                                .is_err()
                            {
                                break;
                            }
                        }
                    } else {
                        break;
                    }
                }
            });
        let registration = if errors.is_empty() {
            Ok(())
        } else {
            Err(errors.join("; "))
        };
        Self {
            _manager: Some(manager),
            events: rx,
            registration,
            backend: if wayland_session() {
                "x11-xwayland"
            } else if cfg!(windows) {
                "win32"
            } else if cfg!(target_os = "macos") {
                "macos-carbon"
            } else {
                "x11"
            },
        }
    }
}

/// Escape grab variants covering subsets of `shortcut`'s modifiers.
pub fn escape_variants(shortcut: &Shortcut) -> Vec<HotKey> {
    let mut variants = vec![HotKey::new(None, Code::Escape)];
    let mods = shortcut.modifiers();
    let parts: Vec<Modifiers> = [
        Modifiers::CONTROL,
        Modifiers::SHIFT,
        Modifiers::ALT,
        Modifiers::META,
    ]
    .into_iter()
    .filter(|part| mods.contains(*part))
    .collect();
    let full = (1u32 << parts.len()) - 1;
    let mut masks: Vec<u32> = (1..=full).collect();
    masks.sort_by_key(|mask| std::cmp::Reverse(mask.count_ones()));
    for mask in masks {
        let subset = parts
            .iter()
            .enumerate()
            .filter(|(bit, _)| mask & (1 << bit) != 0)
            .fold(Modifiers::empty(), |acc, (_, part)| acc | *part);
        variants.push(HotKey::new(Some(subset), Code::Escape));
    }
    variants
}

fn is_typing_key(code: Code) -> bool {
    use Code::*;
    matches!(
        code,
        Backquote | Backslash | BracketLeft | BracketRight | Comma | Digit0 | Digit1 | Digit2
            | Digit3 | Digit4 | Digit5 | Digit6 | Digit7 | Digit8 | Digit9 | Equal | KeyA
            | KeyB | KeyC | KeyD | KeyE | KeyF | KeyG | KeyH | KeyI | KeyJ | KeyK | KeyL
            | KeyM | KeyN | KeyO | KeyP | KeyQ | KeyR | KeyS | KeyT | KeyU | KeyV | KeyW
            | KeyX | KeyY | KeyZ | Minus | Period | Quote | Semicolon | Slash | Space | Enter
            | Tab | Backspace | Delete | ArrowUp | ArrowDown | ArrowLeft | ArrowRight | Home
            | End | PageUp | PageDown | Numpad0 | Numpad1 | Numpad2 | Numpad3 | Numpad4
            | Numpad5 | Numpad6 | Numpad7 | Numpad8 | Numpad9 | NumpadAdd | NumpadDecimal
            | NumpadDivide | NumpadEnter | NumpadEqual | NumpadMultiply | NumpadSubtract
    )
}

fn key_label(code: Code) -> String {
    let name = code.to_string();
    let name = name
        .strip_prefix("Key")
        .or_else(|| name.strip_prefix("Digit"))
        .unwrap_or(&name);
    match name {
        "ArrowUp" => "Up".to_string(),
        "ArrowDown" => "Down".to_string(),
        "ArrowLeft" => "Left".to_string(),
        "ArrowRight" => "Right".to_string(),
        other => other.to_string(),
    }
}

fn xkb_keysym(code: Code) -> Option<String> {
    use Code::*;
    let name = match code {
        Space => "space",
        Enter => "Return",
        Tab => "Tab",
        Backspace => "BackSpace",
        Delete => "Delete",
        Insert => "Insert",
        Home => "Home",
        End => "End",
        PageUp => "Page_Up",
        PageDown => "Page_Down",
        ArrowUp => "Up",
        ArrowDown => "Down",
        ArrowLeft => "Left",
        ArrowRight => "Right",
        Backquote => "grave",
        Minus => "minus",
        Equal => "equal",
        BracketLeft => "bracketleft",
        BracketRight => "bracketright",
        Backslash => "backslash",
        Semicolon => "semicolon",
        Quote => "apostrophe",
        Comma => "comma",
        Period => "period",
        Slash => "slash",
        Pause => "Pause",
        PrintScreen => "Print",
        ScrollLock => "Scroll_Lock",
        CapsLock => "Caps_Lock",
        NumLock => "Num_Lock",
        ContextMenu => "Menu",
        NumpadAdd => "KP_Add",
        NumpadSubtract => "KP_Subtract",
        NumpadMultiply => "KP_Multiply",
        NumpadDivide => "KP_Divide",
        NumpadDecimal => "KP_Decimal",
        NumpadEnter => "KP_Enter",
        NumpadEqual => "KP_Equal",
        AudioVolumeMute => "XF86AudioMute",
        AudioVolumeUp => "XF86AudioRaiseVolume",
        AudioVolumeDown => "XF86AudioLowerVolume",
        MediaPlayPause => "XF86AudioPlay",
        MediaStop => "XF86AudioStop",
        MediaTrackNext => "XF86AudioNext",
        MediaTrackPrevious => "XF86AudioPrev",
        _ => {
            let label = key_label(code);
            if let Some(digit) = label.strip_prefix("Numpad") {
                return (digit.len() == 1 && digit.chars().all(|c| c.is_ascii_digit()))
                    .then(|| format!("KP_{digit}"));
            }
            let letter_or_digit =
                label.len() == 1 && label.chars().all(|c| c.is_ascii_alphanumeric());
            let function = label.starts_with('F')
                && label.len() > 1
                && label[1..].chars().all(|c| c.is_ascii_digit());
            return if letter_or_digit {
                Some(label.to_ascii_lowercase())
            } else if function {
                Some(label)
            } else {
                None
            };
        }
    };
    Some(name.to_string())
}

/// macOS `CGEventTap` listener for reliable hold-to-talk (key-down AND
/// key-up edges, including modifier chords) when Input Monitoring /
/// Accessibility permission is granted.
#[cfg(target_os = "macos")]
pub mod macos_tap {
    use super::*;

    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        fn CGPreflightListenEventAccess() -> bool;
        fn AXIsProcessTrusted() -> bool;
    }

    pub fn has_input_monitoring_access() -> bool {
        unsafe { CGPreflightListenEventAccess() }
    }

    pub fn has_event_tap_access() -> bool {
        unsafe { CGPreflightListenEventAccess() || AXIsProcessTrusted() }
    }

    /// Attempt to start a `CGEventTap` listener. Returns `Err` when
    /// permission is missing so the caller cleanly falls back to Carbon
    /// `global-hotkey` and surfaces the missing permission in `system_check`.
    pub(crate) fn try_start(
        _set: BindingSet,
        _tx: mpsc::Sender<GlobalHotkeyEvent>,
    ) -> Result<GlobalHotkeyListener, String> {
        if !has_event_tap_access() {
            return Err("macOS Input Monitoring / Accessibility permission not granted".to_string());
        }
        // Full CFRunLoopSource event-tap callback wiring is intentionally
        // deferred behind this verified permission gate; fall back to
        // Carbon global-hotkey until the dedicated run-loop integration is
        // exercised on macOS hardware.
        Err("CGEventTap run-loop bridge deferred to macOS hardware pass; using Carbon fallback".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortcut_validation_and_xdg_trigger() {
        let s = Shortcut::parse("Ctrl+Shift+Space").unwrap();
        assert_eq!(s.xdg_trigger().as_deref(), Some("CTRL+SHIFT+space"));
        assert!(Shortcut::parse("Escape").is_err());
        assert!(Shortcut::parse("A").is_err());
        assert!(Shortcut::parse("F9").is_ok());
    }

    #[test]
    fn binding_set_rejects_cross_action_collision() {
        let mut set = BindingSet::new();
        set.add(BindingAction::Dictate, Shortcut::parse("Ctrl+Shift+Space").unwrap())
            .unwrap();
        assert!(set
            .add(BindingAction::PasteLast, Shortcut::parse("Ctrl+Shift+Space").unwrap())
            .is_err());
        set.add(BindingAction::PasteLast, Shortcut::parse("Ctrl+Shift+V").unwrap())
            .unwrap();
        assert_eq!(set.all().len(), 2);
    }

    #[test]
    fn source_gate_drops_duplicate_press_when_portal_bound() {
        let mut gate = SourceGate::default();
        let t = Instant::now();
        assert!(!gate.admit(GlobalEvent::Pressed(t), true));
        assert!(gate.admit(GlobalEvent::Pressed(t), false));
        // Even if the portal binds mid-hold, the matching release passes through.
        assert!(gate.admit(GlobalEvent::Released(t), true));
        assert!(!gate.admit(GlobalEvent::Released(t), true));
        assert!(gate.admit(GlobalEvent::Escape(t), true));
    }
}
