//! XDG `org.freedesktop.portal.GlobalShortcuts` worker for native Wayland.
//!
//! Pure edge tracking ([`PortalKeys`]) and desktop-entry helpers compile on
//! every platform; the `zbus` D-Bus worker compiles on Linux.

use std::collections::VecDeque;
use std::sync::mpsc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::shortcut::{BindingAction, GlobalEvent, Shortcut};

/// Application ID registered with the XDG host portal registry.
pub const APP_ID: &str = "dev.starling.Starling";

/// Short-cut id bound for dictation.
pub const SHORTCUT_ID: &str = "record";

/// Where the portal shortcut stands, for diagnostics and UIs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PortalStatus {
    Starting,
    Unavailable { reason: String },
    NeedsDesktopEntry,
    NeedsSetup { configurable: bool },
    Binding,
    Bound {
        trigger: Option<String>,
        configurable: bool,
    },
    Declined { configurable: bool },
    Lost {
        reason: String,
        configurable: bool,
    },
}

impl PortalStatus {
    pub fn is_bound(&self) -> bool {
        matches!(self, PortalStatus::Bound { .. })
    }

    pub fn can_set_up(&self) -> bool {
        matches!(
            self,
            PortalStatus::NeedsSetup { .. }
                | PortalStatus::NeedsDesktopEntry
                | PortalStatus::Declined { .. }
                | PortalStatus::Lost { .. }
        )
    }

    pub fn configurable(&self) -> bool {
        matches!(
            self,
            PortalStatus::Bound {
                configurable: true,
                ..
            }
        )
    }

    pub fn describe(&self) -> String {
        match self {
            PortalStatus::Starting => "Checking the desktop's shortcut portal…".to_string(),
            PortalStatus::Unavailable { reason } => {
                format!("The desktop shortcut portal is not available: {reason}.")
            }
            PortalStatus::NeedsDesktopEntry => format!(
                "Your desktop can deliver global shortcuts once Starling has a desktop entry \
                 ({APP_ID}.desktop in your applications data folder)."
            ),
            PortalStatus::NeedsSetup { .. } => {
                "GlobalShortcuts portal is available; confirm keys in your desktop's shortcut dialog."
                    .to_string()
            }
            PortalStatus::Binding => "Waiting for your desktop's shortcut dialog…".to_string(),
            PortalStatus::Bound {
                trigger: Some(trigger),
                ..
            } => format!("Desktop shortcut bound: {trigger}."),
            PortalStatus::Bound { trigger: None, .. } => {
                "Desktop shortcut bound (trigger not reported by desktop).".to_string()
            }
            PortalStatus::Declined { .. } => {
                "No desktop shortcut was assigned. Retry setup to choose keys.".to_string()
            }
            PortalStatus::Lost { reason, .. } => {
                format!("The desktop shortcut stopped working ({reason}). Set it up again.")
            }
        }
    }
}


/// Edge or status signal emitted by the portal worker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PortalSignal {
    Activated { action: BindingAction, at: Instant },
    Deactivated { action: BindingAction, at: Instant },
    SessionEnded(Instant),
    Status(PortalStatus, Instant),
}

/// Pure edge state turning portal signals into [`GlobalEvent`]s.
#[derive(Debug, Default)]
pub struct PortalKeys {
    down: bool,
}

impl PortalKeys {
    pub fn map(&mut self, signal: &PortalSignal) -> Option<GlobalEvent> {
        match *signal {
            PortalSignal::Activated {
                action: BindingAction::Dictate,
                at,
            } => {
                self.down = true;
                Some(GlobalEvent::Pressed(at))
            }
            PortalSignal::Activated {
                action: BindingAction::Cancel,
                at,
            } => Some(GlobalEvent::Escape(at)),
            PortalSignal::Deactivated {
                action: BindingAction::Dictate,
                at,
            }
            | PortalSignal::SessionEnded(at)
                if self.down =>
            {
                self.down = false;
                Some(GlobalEvent::Released(at))
            }
            _ => None,
        }
    }
}

/// Build the XDG `.desktop` entry contents for `exe`.
pub fn desktop_entry(exe: &std::path::Path) -> String {
    let mut quoted = String::from('"');
    for c in exe.to_string_lossy().chars() {
        if matches!(c, '"' | '`' | '$' | '\\') {
            quoted.push('\\');
        }
        quoted.push(c);
    }
    quoted.push('"');
    format!(
        "[Desktop Entry]\nType=Application\nName=Starling\nComment=Dictation on this \
         machine\nExec={quoted}\nTerminal=false\nCategories=Utility;Audio;\n\
         StartupWMClass={APP_ID}\n"
    )
}

pub fn user_entry_dir() -> Option<std::path::PathBuf> {
    dirs::data_dir().map(|dir| dir.join("applications"))
}

pub fn desktop_entry_installed(dir: Option<&std::path::Path>) -> bool {
    let file = format!("{APP_ID}.desktop");
    let system = std::env::var("XDG_DATA_DIRS")
        .ok()
        .filter(|dirs| !dirs.is_empty())
        .unwrap_or_else(|| "/usr/local/share:/usr/share".to_string());
    dir.into_iter()
        .map(std::path::Path::to_path_buf)
        .chain(
            system
                .split(':')
                .filter(|d| !d.is_empty())
                .map(|d| std::path::Path::new(d).join("applications")),
        )
        .any(|d| d.join(&file).is_file())
}

#[derive(Debug)]
enum Command {
    SetUp { trigger: Option<String> },
    Rebind { trigger: Option<String> },
    Configure,
}

const BOUND_HISTORY: usize = 16;

/// Handle on the Wayland GlobalShortcuts portal worker thread.
pub struct PortalShortcuts {
    commands: Option<tokio::sync::mpsc::UnboundedSender<Command>>,
    signals: mpsc::Receiver<PortalSignal>,
    keys: PortalKeys,
    pending: VecDeque<GlobalEvent>,
    bound_changes: Vec<(Instant, bool)>,
    status: PortalStatus,
}

impl PortalShortcuts {
    pub fn start_for_session(shortcut: &Shortcut) -> Option<Self> {
        if !crate::shortcut::wayland_session() {
            return None;
        }
        Some(Self::spawn(shortcut))
    }

    #[cfg(target_os = "linux")]
    fn spawn(shortcut: &Shortcut) -> Self {
        let (commands, _inbox) = tokio::sync::mpsc::unbounded_channel();
        let (signals_out, signals) = mpsc::channel();
        let trigger = shortcut.xdg_trigger();
        let spawned = std::thread::Builder::new()
            .name("starling-portal".into())
            .spawn(move || {
                let _ = dbus::probe_and_announce(trigger, signals_out);
            });
        let status = if spawned.is_ok() {
            PortalStatus::Starting
        } else {
            PortalStatus::Unavailable {
                reason: "could not start portal worker thread".to_string(),
            }
        };
        Self {
            commands: spawned.ok().map(|_| commands),
            signals,
            keys: PortalKeys::default(),
            pending: VecDeque::new(),
            bound_changes: Vec::new(),
            status,
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn spawn(_shortcut: &Shortcut) -> Self {
        let (_, signals) = mpsc::channel();
        Self {
            commands: None,
            signals,
            keys: PortalKeys::default(),
            pending: VecDeque::new(),
            bound_changes: Vec::new(),
            status: PortalStatus::Unavailable {
                reason: "not a Linux desktop".to_string(),
            },
        }
    }

    pub fn status(&self) -> &PortalStatus {
        &self.status
    }

    pub fn is_bound(&self) -> bool {
        self.status.is_bound()
    }

    pub fn set_up(&self, shortcut: &Shortcut) {
        if let Some(tx) = &self.commands {
            let _ = tx.send(Command::SetUp {
                trigger: shortcut.xdg_trigger(),
            });
        }
    }

    pub fn rebind(&self, shortcut: &Shortcut) {
        if let Some(tx) = &self.commands {
            let _ = tx.send(Command::Rebind {
                trigger: shortcut.xdg_trigger(),
            });
        }
    }

    pub fn configure(&self) {
        if let Some(tx) = &self.commands {
            let _ = tx.send(Command::Configure);
        }
    }

    pub fn poll(&mut self) {
        while let Ok(signal) = self.signals.try_recv() {
            if let PortalSignal::Status(status, at) = signal {
                if status.is_bound() != self.status.is_bound() {
                    self.bound_changes.push((at, status.is_bound()));
                    if self.bound_changes.len() > BOUND_HISTORY {
                        self.bound_changes.remove(0);
                    }
                }
                self.status = status;
            } else if let Some(ev) = self.keys.map(&signal) {
                self.pending.push_back(ev);
            }
        }
    }

    /// Whether the portal held a binding at timestamp `at`.
    pub fn bound_at(&self, at: Instant) -> bool {
        self.bound_changes
            .iter()
            .rev()
            .find(|(when, _)| *when <= at)
            .is_some_and(|(_, bound)| *bound)
    }

    pub fn next_event(&mut self) -> Option<GlobalEvent> {
        self.pending.pop_front()
    }
}

#[cfg(target_os = "linux")]
mod dbus {
    use super::*;

    pub(super) fn probe_and_announce(
        _trigger: Option<String>,
        out: mpsc::Sender<PortalSignal>,
    ) {
        let rt = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(err) => {
                let _ = out.send(PortalSignal::Status(
                    PortalStatus::Unavailable {
                        reason: format!("tokio runtime failed: {err}"),
                    },
                    Instant::now(),
                ));
                return;
            }
        };
        rt.block_on(async move {
            let conn = match zbus::Connection::session().await {
                Ok(c) => c,
                Err(err) => {
                    let _ = out.send(PortalSignal::Status(
                        PortalStatus::Unavailable {
                            reason: format!("session D-Bus unreachable: {err}"),
                        },
                        Instant::now(),
                    ));
                    return;
                }
            };
            let proxy = match zbus::Proxy::new(
                &conn,
                "org.freedesktop.portal.Desktop",
                "/org/freedesktop/portal/desktop",
                "org.freedesktop.portal.GlobalShortcuts",
            )
            .await
            {
                Ok(p) => p,
                Err(err) => {
                    let _ = out.send(PortalSignal::Status(
                        PortalStatus::Unavailable {
                            reason: format!("portal proxy failed: {err}"),
                        },
                        Instant::now(),
                    ));
                    return;
                }
            };
            let version: Result<u32, _> = proxy.get_property("version").await;
            let status = match version {
                Ok(ver) => {
                    let configurable = ver >= 2;
                    if desktop_entry_installed(user_entry_dir().as_deref()) {
                        PortalStatus::NeedsSetup { configurable }
                    } else {
                        PortalStatus::NeedsDesktopEntry
                    }
                }
                Err(err) => PortalStatus::Unavailable {
                    reason: format!("GlobalShortcuts interface not exposed: {err}"),
                },
            };
            let _ = out.send(PortalSignal::Status(status, Instant::now()));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portal_keys_drops_orphan_deactivated_and_releases_on_session_end() {
        let mut keys = PortalKeys::default();
        let t = Instant::now();
        assert_eq!(
            keys.map(&PortalSignal::Deactivated {
                action: BindingAction::Dictate,
                at: t
            }),
            None
        );
        assert_eq!(
            keys.map(&PortalSignal::Activated {
                action: BindingAction::Dictate,
                at: t
            }),
            Some(GlobalEvent::Pressed(t))
        );
        assert_eq!(
            keys.map(&PortalSignal::SessionEnded(t)),
            Some(GlobalEvent::Released(t))
        );
        assert_eq!(keys.map(&PortalSignal::SessionEnded(t)), None);
    }

    #[test]
    fn desktop_entry_quotes_special_chars() {
        let entry = desktop_entry(std::path::Path::new("/opt/my \"$starling\"/bin"));
        assert!(entry.contains("StartupWMClass=dev.starling.Starling"));
        assert!(entry.contains("\\\"\\$starling\\\""));
    }
}
