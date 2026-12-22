//! Multi-binding global shortcut parsing, validation, XDG trigger mapping,
//! and one [`GlobalHotkeyListener`] over every platform's mechanism: the
//! GlobalShortcuts portal on Wayland, and otherwise an X11, Win32 or macOS grab.

use std::str::FromStr;
use std::sync::{mpsc, Arc, Mutex, PoisonError};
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

/// Action-tagged global hotkey event for multi-binding dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalHotkeyEvent {
    pub action: BindingAction,
    pub pressed: bool,
    pub at: Instant,
}

/// Where a shortcut stands when the desktop, not Starling, owns the keys.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DesktopShortcut {
    /// The desktop has not answered yet; its dialog may be open.
    Waiting,
    /// `trigger` is the desktop's own wording, or empty if it gave none.
    Bound { trigger: String },
    /// The user assigned no key.
    Declined,
    Failed { reason: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ListenerEvent {
    Key(GlobalHotkeyEvent),
    Desktop(DesktopShortcut),
}

enum Source {
    /// Keys granted to this process by X11, Win32 or macOS.
    Grab {
        manager: GlobalHotKeyManager,
        /// Shared with the event thread, which is the process's only reader of
        /// `GlobalHotKeyEvent` and so must outlive every rebind.
        bindings: Arc<Mutex<BindingSet>>,
        granted: Vec<HotKey>,
    },
    #[cfg(target_os = "linux")]
    Portal(crate::portal::Portal),
    Unavailable(String),
}

/// A running system-wide shortcut listener (multi-binding). Use it on the
/// thread that started it.
pub struct GlobalHotkeyListener {
    source: Source,
    pub events: mpsc::Receiver<ListenerEvent>,
    /// Why some keys of the initial set are not active, if any.
    pub registration: Result<(), String>,
    /// `portal`, `x11`, `x11-xwayland`, `win32` or `macos-carbon`.
    pub backend: &'static str,
}

impl GlobalHotkeyListener {
    /// Binds `set`. On Wayland the desktop's portal is used if there is one; it
    /// may show a dialog, which `ask_desktop: false` holds back until
    /// [`Self::configure`]. An X11 grab is the fallback, and only sees keys
    /// while an XWayland window is focused.
    pub fn start(set: &BindingSet, ask_desktop: bool) -> Self {
        let (tx, events) = mpsc::channel();
        #[cfg(target_os = "linux")]
        if wayland_session() {
            if let Some(portal) = crate::portal::Portal::start(set, ask_desktop, tx.clone()) {
                return Self {
                    source: Source::Portal(portal),
                    events,
                    registration: Ok(()),
                    backend: "portal",
                };
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = ask_desktop;
        let backend = if cfg!(windows) {
            "win32"
        } else if cfg!(target_os = "macos") {
            "macos-carbon"
        } else if wayland_session() {
            "x11-xwayland"
        } else {
            "x11"
        };
        let (source, registration) = match GlobalHotKeyManager::new() {
            Ok(manager) => grab(manager, set, tx),
            Err(err) => {
                let reason = format!("could not initialize global hotkeys: {err}");
                (Source::Unavailable(reason.clone()), Err(reason))
            }
        };
        Self {
            source,
            events,
            registration,
            backend,
        }
    }

    /// Replaces every binding with `set`. New shortcuts are grabbed before old
    /// ones are released, so on an error the previous bindings keep working.
    pub fn rebind(&mut self, set: &BindingSet) -> Result<(), String> {
        let (manager, bindings, granted) = match &mut self.source {
            Source::Grab {
                manager,
                bindings,
                granted,
            } => (manager, bindings, granted),
            #[cfg(target_os = "linux")]
            Source::Portal(_) => return Err("your desktop manages this shortcut".to_string()),
            Source::Unavailable(reason) => return Err(reason.clone()),
        };
        let wanted: Vec<HotKey> = set.all().iter().map(|(_, s)| s.hotkey()).collect();
        let mut added = Vec::new();
        for (_, shortcut) in set.all() {
            let hotkey = shortcut.hotkey();
            if granted.contains(&hotkey) {
                continue;
            }
            if let Err(err) = manager.register(hotkey) {
                for hotkey in added {
                    let _ = manager.unregister(hotkey);
                }
                return Err(refusal(shortcut, &err));
            }
            added.push(hotkey);
        }
        *bindings.lock().unwrap_or_else(PoisonError::into_inner) = set.clone();
        for old in granted.iter().filter(|old| !wanted.contains(old)) {
            if let Err(err) = manager.unregister(*old) {
                log::warn!("could not release the previous shortcut {old}: {err}");
            }
        }
        *granted = wanted;
        Ok(())
    }

    /// Opens the desktop's shortcut dialog, where the desktop owns the keys.
    /// The outcome arrives as [`ListenerEvent::Desktop`].
    pub fn configure(&self) -> Result<(), String> {
        match &self.source {
            #[cfg(target_os = "linux")]
            Source::Portal(portal) => portal.configure(),
            _ => Err("this desktop has no shortcut dialog for apps".to_string()),
        }
    }
}

fn refusal(shortcut: &Shortcut, err: &global_hotkey::Error) -> String {
    match err {
        global_hotkey::Error::AlreadyRegistered(_) => {
            format!("another app already uses {}", shortcut.label())
        }
        err => format!("{}: {err}", shortcut.label()),
    }
}

fn grab(
    manager: GlobalHotKeyManager,
    set: &BindingSet,
    events: mpsc::Sender<ListenerEvent>,
) -> (Source, Result<(), String>) {
    let mut errors = Vec::new();
    let mut granted = Vec::new();
    for (_, shortcut) in set.all() {
        match manager.register(shortcut.hotkey()) {
            Ok(()) => granted.push(shortcut.hotkey()),
            Err(err) => errors.push(refusal(shortcut, &err)),
        }
    }
    let bindings = Arc::new(Mutex::new(set.clone()));
    let lookup = bindings.clone();
    let _ = std::thread::Builder::new()
        .name("starling-hotkeys".into())
        .spawn(move || {
            while let Ok(ev) = GlobalHotKeyEvent::receiver().recv() {
                let at = Instant::now();
                let action = lookup
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .action_for_id(ev.id);
                let Some(action) = action else { continue };
                let key = GlobalHotkeyEvent {
                    action,
                    pressed: ev.state == HotKeyState::Pressed,
                    at,
                };
                if events.send(ListenerEvent::Key(key)).is_err() {
                    break;
                }
            }
        });
    let registration = if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("; "))
    };
    let source = Source::Grab {
        manager,
        bindings,
        granted,
    };
    (source, registration)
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

/// Whether macOS lets Starling observe keys system-wide.
#[cfg(target_os = "macos")]
pub fn has_input_monitoring_access() -> bool {
    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        fn CGPreflightListenEventAccess() -> bool;
    }
    unsafe { CGPreflightListenEventAccess() }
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
        // The desktop UI records DOM `KeyboardEvent.code` names.
        assert_eq!(
            Shortcut::parse("Ctrl+Alt+Super+KeyD").unwrap().id(),
            Shortcut::parse("Ctrl+Alt+Super+D").unwrap().id()
        );
        for code in ["Digit1", "Backquote", "ArrowUp", "NumpadAdd"] {
            Shortcut::parse(&format!("Ctrl+{code}")).unwrap();
        }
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
}
