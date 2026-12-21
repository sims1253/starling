//! Active-app metadata inspection (app ID + window title **only**, never
//! screenshots or pixel capture).

use serde::{Deserialize, Serialize};
use starling_insertion::{BackendKind, Inserter, TargetSnapshot};

/// Metadata about the currently focused external window.
///
/// Privacy contract: Starling inspects only the application identifier,
/// window title, and process ID — never screenshots, pixel buffers, or
/// unrelated window contents.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveAppInfo {
    /// Application identifier (`WM_CLASS` on X11, exe name on Windows,
    /// app name on macOS). `None` when the compositor withholds it (Wayland).
    pub app_id: Option<String>,
    /// Window title, when reported by the OS.
    pub window_title: Option<String>,
    /// Owning process ID, when reported by the OS.
    pub pid: Option<u32>,
    /// Display backend that answered the query (`x11`, `wayland`, `windows`, `macos`).
    pub backend: String,
    /// Whether this metadata can reliably verify target identity across calls.
    pub verifies_identity: bool,
    /// Whether the target looks like a terminal emulator where `Shift+Insert`
    /// should be preferred over `Ctrl+V` on Linux/Windows.
    pub is_terminal: bool,
}

impl ActiveAppInfo {
    pub fn from_snapshot(snapshot: &TargetSnapshot) -> Self {
        let is_terminal = starling_insertion::paste::is_terminal_app(
            snapshot.app.as_deref(),
            snapshot.title.as_deref(),
        );
        Self {
            app_id: snapshot.app.clone(),
            window_title: snapshot.title.clone(),
            pid: snapshot.pid,
            backend: snapshot.backend.scheme().to_string(),
            verifies_identity: snapshot.backend != BackendKind::Wayland,
            is_terminal,
        }
    }

    /// Concise display label suitable for the pill context badge (e.g. `"kitty"`).
    pub fn badge_label(&self) -> Option<String> {
        let raw = self.app_id.as_deref()?.trim();
        if raw.is_empty() {
            return None;
        }
        // Strip executable extension first so `WindowsTerminal.exe` doesn't split to `exe`.
        let raw = raw
            .strip_suffix(".exe")
            .or_else(|| raw.strip_suffix(".EXE"))
            .unwrap_or(raw);
        // Shorten reverse-DNS IDs like `org.gnome.Terminal` → `Terminal`.
        let short = raw.rsplit('.').next().unwrap_or(raw);
        (!short.is_empty()).then(|| short.to_string())
    }
}

/// Query the currently focused external app's metadata via `inserter`.
/// Returns `None` if no backend is available or no window has focus.
pub fn query_active_app(inserter: &Inserter) -> Option<ActiveAppInfo> {
    let snapshot = inserter.capture().ok()?;
    let mut info = ActiveAppInfo::from_snapshot(&snapshot);
    info.verifies_identity = inserter.verifies(&snapshot);
    Some(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn badge_label_shortens_reverse_dns_and_exe() {
        let info = ActiveAppInfo {
            app_id: Some("org.wezfurlong.wezterm".into()),
            window_title: Some("bash".into()),
            pid: Some(42),
            backend: "x11".into(),
            verifies_identity: true,
            is_terminal: true,
        };
        assert_eq!(info.badge_label().as_deref(), Some("wezterm"));

        let win = ActiveAppInfo {
            app_id: Some("WindowsTerminal.exe".into()),
            ..info
        };
        assert_eq!(win.badge_label().as_deref(), Some("WindowsTerminal"));
    }
}
