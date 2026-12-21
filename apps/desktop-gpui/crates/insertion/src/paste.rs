//! Clipboard-backed paste fallback, terminal-safe `Shift+Insert` chord
//! selection, and explicit "paste last dictation" storage.
//!
//! Direct synthetic typing (`InsertionBackend::insert`) never touches the
//! clipboard. When a caller explicitly falls back to clipboard paste (for
//! example multiline text, an app where synthetic typing failed, or an
//! explicit "paste last dictation" gesture), [`paste_with_clipboard_restore`]
//! saves the current clipboard, writes the dictation text, sends the target's
//! safe paste chord (`Shift+Insert` for terminals, `Cmd+V` on macOS,
//! `Ctrl+V` elsewhere), waits for the target to read it, and restores the
//! previous clipboard **only** if nobody changed the clipboard in between.

use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::{BackendKind, InsertError, InsertReceipt, InsertionBackend, TargetCheck, TargetSnapshot};

/// Evidence string returned when text was delivered via clipboard + paste chord.
pub const EVIDENCE_PASTE_CHORD: &str = "clipboard_paste_chord_sent";

/// Default settle delay after sending a paste chord before restoring the
/// user's previous clipboard contents.
pub const DEFAULT_PASTE_RESTORE_DELAY: Duration = Duration::from_millis(180);

/// Default maximum age for a stored "last dictation" entry before callers
/// should treat it as expired (zero disables expiry).
pub const DEFAULT_LAST_DICTATION_TTL: Duration = Duration::from_secs(60 * 60);

/// Key chord used to trigger paste in the focused target application.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PasteChord {
    /// `Ctrl+V` — standard on Linux/Windows GUI applications.
    CtrlV,
    /// `Cmd+V` — standard on macOS (including terminals).
    CmdV,
    /// `Shift+Insert` — terminal-safe on Linux/Windows, where `Ctrl+V`
    /// is often readline `quoted-insert` or ignored by terminal emulators.
    ShiftInsert,
}

impl PasteChord {
    pub fn label(self) -> &'static str {
        match self {
            PasteChord::CtrlV => "Ctrl+V",
            PasteChord::CmdV => "Cmd+V",
            PasteChord::ShiftInsert => "Shift+Insert",
        }
    }
}

/// Known terminal emulator identifiers (lowercase substrings matched on
/// whole token boundaries against `app_id` / `WM_CLASS` / exe name).
const TERMINAL_APP_TOKENS: &[&str] = &[
    "alacritty",
    "kitty",
    "wezterm",
    "ghostty",
    "foot",
    "gnome-terminal",
    "konsole",
    "xterm",
    "urxvt",
    "rxvt",
    "tilix",
    "terminator",
    "guake",
    "yakuake",
    "st",
    "warp",
    "rio",
    "contour",
    "hyper",
    "tabby",
    "xfce4-terminal",
    "mate-terminal",
    "lxterminal",
    "sakura",
    "terminology",
    "cool-retro-term",
    "windowsterminal",
    "wt",
    "conemu",
    "mintty",
    "powershell",
    "pwsh",
    "cmd",
    "alacritty.exe",
    "kitty.exe",
    "wezterm-gui.exe",
    "wt.exe",
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "mintty.exe",
];

/// Returns `true` when `app_id` or `title` identifies a terminal emulator
/// where `Shift+Insert` is safer than `Ctrl+V` (on Linux/Windows).
pub fn is_terminal_app(app_id: Option<&str>, title: Option<&str>) -> bool {
    if let Some(app) = app_id {
        let lower = app.trim().to_ascii_lowercase();
        if !lower.is_empty() && matches_terminal_token(&lower) {
            return true;
        }
        // Reverse-DNS ids such as `org.gnome.Terminal` or `org.wezfurlong.wezterm`.
        if let Some(tail) = lower.rsplit('.').next() {
            if matches_terminal_token(tail) || tail == "terminal" {
                return true;
            }
        }
        if lower.contains("gnome-terminal")
            || lower.contains("xfce4-terminal")
            || lower.contains("mate-terminal")
            || lower.contains("windows terminal")
            || lower.contains("wezterm")
            || lower.contains("alacritty")
            || lower.contains("ghostty")
            || lower.contains("konsole")
        {
            return true;
        }
    }
    if let Some(title) = title {
        let lower = title.trim().to_ascii_lowercase();
        if lower == "terminal"
            || lower.ends_with("— terminal")
            || lower.ends_with("- terminal")
            || lower.contains("windows powershell")
            || lower.contains("command prompt")
        {
            return true;
        }
    }
    false
}

/// Short terminal tokens matched only as whole executable/leaf names so
/// identifiers like `st.editor.app` or `my_cmd_gui` never false-positive.
const EXACT_ONLY_TERMINAL_TOKENS: &[&str] = &["st", "wt", "cmd", "rio"];

fn matches_terminal_token(value: &str) -> bool {
    let basename = value.rsplit(['/', '\\']).next().unwrap_or(value);
    let leaf = basename.strip_suffix(".exe").unwrap_or(basename);
    if TERMINAL_APP_TOKENS.contains(&basename) || TERMINAL_APP_TOKENS.contains(&leaf) {
        return true;
    }
    leaf.split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .any(|tok| {
            !EXACT_ONLY_TERMINAL_TOKENS.contains(&tok) && TERMINAL_APP_TOKENS.contains(&tok)
        })
}

/// Choose the safest paste chord for `target` on `backend`.
///
/// macOS always uses `Cmd+V` (both GUI apps and terminals bind `Cmd+V`
/// cleanly). Linux and Windows use `Shift+Insert` for terminal emulators
/// and `Ctrl+V` elsewhere.
pub fn preferred_paste_chord(
    backend: BackendKind,
    app_id: Option<&str>,
    title: Option<&str>,
) -> PasteChord {
    match backend {
        BackendKind::MacOs => PasteChord::CmdV,
        BackendKind::X11 | BackendKind::Windows | BackendKind::Wayland | BackendKind::Fake => {
            if is_terminal_app(app_id, title) {
                PasteChord::ShiftInsert
            } else {
                PasteChord::CtrlV
            }
        }
    }
}

/// A saved clipboard value plus an opaque change token (e.g. macOS
/// `NSPasteboard.changeCount`, Windows `GetClipboardSequenceNumber`, or
/// a content digest on platforms without a sequence counter).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipboardSnapshot {
    pub text: Option<String>,
    pub token: u64,
}

/// Minimal clipboard abstraction for safe save/write/restore during
/// clipboard-backed paste fallback.
pub trait ClipboardAccess: Send + Sync {
    /// Save the current clipboard contents and change token.
    fn save(&self) -> Result<ClipboardSnapshot, InsertError>;
    /// Write `text` to the clipboard and return the resulting change token
    /// (used to decide whether restoring later is safe).
    fn write_text(&self, text: &str) -> Result<u64, InsertError>;
    /// Restore `snapshot` **only** if the current clipboard change token
    /// still equals `written_token`. Returns `Ok(true)` if restored,
    /// `Ok(false)` if skipped because the user/app modified the clipboard.
    fn restore_if_unchanged(
        &self,
        snapshot: &ClipboardSnapshot,
        written_token: u64,
    ) -> Result<bool, InsertError>;
}

/// Outcome of a clipboard-backed paste attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PasteOutcome {
    pub receipt: InsertReceipt,
    pub chord: PasteChord,
    /// `true` if the previous clipboard was restored; `false` if skipped
    /// because another process modified the clipboard during the paste window.
    pub clipboard_restored: bool,
    /// Non-fatal error if restoring the clipboard failed after pasting.
    pub restore_error: Option<String>,
}

/// Deliver `text` into `target` via clipboard save → write → paste chord →
/// conditional restore.
///
/// Safety invariants:
/// - Refuses empty text and refuses if `target` is invalid/gone/changed.
/// - On backends where `verifies_target()` is `true`, calls `revalidate`
///   before writing to the clipboard so a stale target never churns the
///   user's clipboard.
/// - Restores the previous clipboard *only* if its change token still
///   matches what `write_text` produced.
pub fn paste_with_clipboard_restore(
    backend: &dyn InsertionBackend,
    clipboard: &dyn ClipboardAccess,
    target: &TargetSnapshot,
    text: &str,
    chord_override: Option<PasteChord>,
    restore_delay: Duration,
    stop: &dyn Fn() -> Option<InsertError>,
) -> Result<PasteOutcome, InsertError> {
    if text.is_empty() {
        return Err(InsertError::Rejected {
            reason: "empty text: nothing to paste".to_string(),
        });
    }
    if let Some(error) = stop() {
        return Err(error);
    }
    if backend.verifies_target() {
        match backend.revalidate(target)? {
            TargetCheck::Same => {}
            TargetCheck::Changed { expected, actual } => {
                return Err(InsertError::TargetChanged { expected, actual });
            }
            TargetCheck::Gone => return Err(InsertError::TargetGone),
        }
    }

    let chord = chord_override.unwrap_or_else(|| {
        preferred_paste_chord(
            backend.kind(),
            target.app.as_deref(),
            target.title.as_deref(),
        )
    });

    let saved = clipboard.save()?;
    let written_token = clipboard.write_text(text)?;

    let send_result = backend.send_paste_chord(target, chord, stop);
    if let Err(err) = send_result {
        // Best-effort restore immediately since we did not paste.
        let _ = clipboard.restore_if_unchanged(&saved, written_token);
        return Err(err);
    }

    if !restore_delay.is_zero() {
        std::thread::sleep(restore_delay);
    }

    let (clipboard_restored, restore_error) = match clipboard.restore_if_unchanged(&saved, written_token) {
        Ok(restored) => (restored, None),
        Err(err) => (false, Some(err.message())),
    };

    Ok(PasteOutcome {
        receipt: InsertReceipt {
            evidence: EVIDENCE_PASTE_CHORD,
        },
        chord,
        clipboard_restored,
        restore_error,
    })
}

/// One remembered dictation for explicit "paste last dictation".
#[derive(Clone, PartialEq, Eq)]
pub struct LastDictationEntry {
    pub text: String,
    pub stored_id: Option<String>,
    pub mode: Option<String>,
    pub recorded_at: Instant,
}

impl std::fmt::Debug for LastDictationEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LastDictationEntry")
            .field("text_len", &self.text.len())
            .field("stored_id", &self.stored_id)
            .field("mode", &self.mode)
            .field("recorded_at", &self.recorded_at)
            .finish()
    }
}

/// Thread-safe holder for the most recent finalized dictation text.
///
/// "Paste last dictation" must always capture a **fresh** target after the
/// user switches focus to the desired window — never re-target the window
/// where the dictation originally started.
#[derive(Debug)]
pub struct LastDictation {
    inner: Mutex<Option<LastDictationEntry>>,
    ttl: Duration,
}

impl Default for LastDictation {
    fn default() -> Self {
        Self::new(DEFAULT_LAST_DICTATION_TTL)
    }
}

impl LastDictation {
    pub fn new(ttl: Duration) -> Self {
        Self {
            inner: Mutex::new(None),
            ttl,
        }
    }

    /// Record the latest non-empty finalized dictation.
    pub fn record(&self, text: impl Into<String>, stored_id: Option<String>, mode: Option<String>) {
        self.record_at(text, stored_id, mode, Instant::now());
    }

    pub fn record_at(
        &self,
        text: impl Into<String>,
        stored_id: Option<String>,
        mode: Option<String>,
        at: Instant,
    ) {
        let text = text.into();
        if text.is_empty() {
            return;
        }
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = Some(LastDictationEntry {
            text,
            stored_id,
            mode,
            recorded_at: at,
        });
    }

    /// Peek the latest entry if present and not expired.
    pub fn peek(&self) -> Option<LastDictationEntry> {
        self.peek_at(Instant::now())
    }

    pub fn peek_at(&self, now: Instant) -> Option<LastDictationEntry> {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = guard.as_ref()?;
        if !self.ttl.is_zero() && now.saturating_duration_since(entry.recorded_at) > self.ttl {
            *guard = None;
            return None;
        }
        Some(entry.clone())
    }

    /// Clear the remembered dictation (for privacy or explicit user action).
    pub fn clear(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = None;
    }
}

/// In-memory [`ClipboardAccess`] test double.
#[derive(Debug, Default)]
pub struct MemoryClipboard {
    state: Mutex<MemoryClipboardState>,
}

#[derive(Debug, Default)]
struct MemoryClipboardState {
    text: Option<String>,
    token: u64,
    writes: Vec<String>,
    restores: usize,
    restore_skips: usize,
}

impl MemoryClipboard {
    pub fn new(initial: Option<&str>) -> Self {
        Self {
            state: Mutex::new(MemoryClipboardState {
                text: initial.map(str::to_string),
                token: 1,
                ..Default::default()
            }),
        }
    }

    pub fn current_text(&self) -> Option<String> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .text
            .clone()
    }

    /// Simulate another app changing the clipboard mid-paste.
    pub fn external_overwrite(&self, text: impl Into<String>) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.text = Some(text.into());
        state.token += 1;
    }

    pub fn stats(&self) -> (usize, usize, Vec<String>) {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        (state.restores, state.restore_skips, state.writes.clone())
    }
}

impl ClipboardAccess for MemoryClipboard {
    fn save(&self) -> Result<ClipboardSnapshot, InsertError> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(ClipboardSnapshot {
            text: state.text.clone(),
            token: state.token,
        })
    }

    fn write_text(&self, text: &str) -> Result<u64, InsertError> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.text = Some(text.to_string());
        state.token += 1;
        state.writes.push(text.to_string());
        Ok(state.token)
    }

    fn restore_if_unchanged(
        &self,
        snapshot: &ClipboardSnapshot,
        written_token: u64,
    ) -> Result<bool, InsertError> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.token != written_token {
            state.restore_skips += 1;
            return Ok(false);
        }
        state.text = snapshot.text.clone();
        state.token += 1;
        state.restores += 1;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{FakeBackend, FakeTarget};
    use std::sync::Arc;

    #[test]
    fn terminal_detection_selects_shift_insert_on_linux_and_windows() {
        for app in [
            "kitty",
            "Alacritty",
            "org.wezfurlong.wezterm",
            "com.mitchellh.ghostty",
            "gnome-terminal-server",
            "org.gnome.Terminal",
            "konsole",
            "xterm",
            "foot",
            "WindowsTerminal.exe",
            "wt.exe",
            "powershell.exe",
        ] {
            assert!(is_terminal_app(Some(app), None), "{app} should be terminal");
            assert_eq!(
                preferred_paste_chord(BackendKind::X11, Some(app), None),
                PasteChord::ShiftInsert
            );
            assert_eq!(
                preferred_paste_chord(BackendKind::Windows, Some(app), None),
                PasteChord::ShiftInsert
            );
            assert_eq!(
                preferred_paste_chord(BackendKind::MacOs, Some(app), None),
                PasteChord::CmdV
            );
        }

        for app in ["firefox", "Google-chrome", "Code", "Obsidian", "Slack", "studio"] {
            assert!(
                !is_terminal_app(Some(app), None),
                "{app} should NOT be terminal"
            );
            assert_eq!(
                preferred_paste_chord(BackendKind::X11, Some(app), None),
                PasteChord::CtrlV
            );
        }
    }

    #[test]
    fn paste_restores_clipboard_when_unchanged_and_skips_if_user_copied() {
        let fake = Arc::new(FakeBackend::new());
        fake.focus(FakeTarget::named("kitty", "bash"));
        let target = fake.capture().unwrap();
        let clipboard = MemoryClipboard::new(Some("previous clipboard"));

        let outcome = paste_with_clipboard_restore(
            &fake,
            &clipboard,
            &target,
            "line one\nline two",
            None,
            Duration::ZERO,
            &|| None,
        )
        .unwrap();
        assert_eq!(outcome.chord, PasteChord::ShiftInsert);
        assert!(outcome.clipboard_restored);
        assert_eq!(clipboard.current_text().as_deref(), Some("previous clipboard"));

        // If another app changes the clipboard during paste, restore is skipped.
        let fake2 = Arc::new(FakeBackend::new());
        fake2.focus(FakeTarget::named("Code", "main.rs"));
        let target2 = fake2.capture().unwrap();
        let clipboard2 = Arc::new(MemoryClipboard::new(Some("old")));
        fake2.on_paste_chord({
            let cb = clipboard2.clone();
            move |_| {
                cb.external_overwrite("user copied this");
            }
        });
        let outcome2 = paste_with_clipboard_restore(
            &fake2,
            clipboard2.as_ref(),
            &target2,
            "dictated",
            None,
            Duration::ZERO,
            &|| None,
        )
        .unwrap();
        assert_eq!(outcome2.chord, PasteChord::CtrlV);
        assert!(!outcome2.clipboard_restored);
        assert_eq!(clipboard2.current_text().as_deref(), Some("user copied this"));
    }

    #[test]
    fn paste_refuses_changed_target_without_touching_clipboard() {
        let fake = Arc::new(FakeBackend::new());
        fake.focus(FakeTarget::named("Notes", "a"));
        let target = fake.capture().unwrap();
        fake.focus(FakeTarget::named("Slack", "b"));
        let clipboard = MemoryClipboard::new(Some("keep me"));

        let err = paste_with_clipboard_restore(
            &fake,
            &clipboard,
            &target,
            "secret",
            None,
            Duration::ZERO,
            &|| None,
        )
        .unwrap_err();
        assert!(matches!(err, InsertError::TargetChanged { .. }));
        assert_eq!(clipboard.current_text().as_deref(), Some("keep me"));
        assert!(clipboard.stats().2.is_empty());
    }

    #[test]
    fn last_dictation_respects_ttl_and_ignores_empty() {
        let last = LastDictation::new(Duration::from_secs(10));
        let t0 = Instant::now();
        last.record_at("hello world", Some("s1".into()), Some("direct".into()), t0);
        last.record_at("", None, None, t0);
        assert_eq!(last.peek_at(t0).unwrap().text, "hello world");
        assert!(last.peek_at(t0 + Duration::from_secs(11)).is_none());
        last.clear();
        assert!(last.peek_at(t0).is_none());
    }
}
