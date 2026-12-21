//! Honest cross-OS diagnostics (`system_check`) for Starling's resident
//! layer: compositor capabilities, Wayland portal / virtual-keyboard /
//! layer-shell honesty (never silent failures), insertion backends,
//! accessibility/screen-reader announcements, sound server, and permissions.

use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::portal::PortalStatus;

/// Maximum duration for any single live probe.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Ok,
    Limited,
    Missing,
    Info,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CheckLine {
    pub topic: String,
    pub verdict: Verdict,
    pub summary: String,
    pub fix: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionFacts {
    pub os: String,
    pub session_type: Option<String>,
    pub wayland_display: bool,
    pub x11_display: bool,
    pub desktop: Option<String>,
    pub layer_shell_supported: Option<bool>,
}

impl SessionFacts {
    pub fn wayland(&self) -> bool {
        self.wayland_display || self.session_type.as_deref() == Some("wayland")
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PortalFacts {
    pub interfaces: Vec<String>,
    pub global_shortcuts_version: Option<u32>,
}

impl PortalFacts {
    pub fn has(&self, interface: &str) -> bool {
        self.interfaces.iter().any(|name| name == interface)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InsertionFacts {
    pub scheme: String,
    pub verifies_target: bool,
    pub available: bool,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioFacts {
    pub pipewire: bool,
    pub pulse: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MacOsPermissionFacts {
    pub accessibility: bool,
    pub input_monitoring: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Facts {
    pub session: SessionFacts,
    pub portal: Option<Result<PortalFacts, String>>,
    pub insertion: Vec<InsertionFacts>,
    pub atspi: Option<Result<(), String>>,
    pub speech_dispatcher: Option<bool>,
    pub audio: Option<Result<AudioFacts, String>>,
    pub shortcut_registration: Option<Result<(), String>>,
    pub portal_status: Option<PortalStatus>,
    pub macos_permissions: Option<MacOsPermissionFacts>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemCheckReport {
    pub ok: bool,
    pub lines: Vec<CheckLine>,
}

fn line(topic: &str, verdict: Verdict, summary: impl Into<String>, fix: Option<&str>) -> CheckLine {
    CheckLine {
        topic: topic.to_string(),
        verdict,
        summary: summary.into(),
        fix: fix.map(str::to_string),
    }
}

/// Pure evaluation from gathered [`Facts`] to a structured [`SystemCheckReport`].
pub fn evaluate(facts: &Facts) -> SystemCheckReport {
    let mut lines = Vec::new();
    let desktop = facts
        .session
        .desktop
        .clone()
        .filter(|d| !d.is_empty())
        .unwrap_or_else(|| "this desktop".to_string());

    // 1. Session & compositor
    if facts.session.os == "linux" {
        if facts.session.wayland() {
            if facts.session.x11_display {
                lines.push(line(
                    "Session",
                    Verdict::Ok,
                    format!("Wayland ({desktop}) with XWayland."),
                    None,
                ));
            } else {
                lines.push(line(
                    "Session",
                    Verdict::Limited,
                    format!("Wayland ({desktop}) without XWayland (DISPLAY unset)."),
                    Some("Enable XWayland or rely on the desktop GlobalShortcuts portal."),
                ));
            }
            // Honest overlay placement check (never silent Wayland failure).
            match facts.session.layer_shell_supported {
                Some(true) => lines.push(line(
                    "Floating pill",
                    Verdict::Limited,
                    "zwlr_layer_shell_v1 is available, but native Wayland wl_shm pill \
                     presentation is not yet wired; relying on screen-reader / CLI status.",
                    Some("Use X11 or rely on OS screen-reader announcements and `starling status` until wl_shm presentation lands."),
                )),
                Some(false) => lines.push(line(
                    "Floating pill",
                    Verdict::Limited,
                    format!(
                        "{desktop} does not expose wlr-layer-shell; pill position is compositor-managed \
                         and cannot be pinned bottom-center or guaranteed click-through."
                    ),
                    Some(
                        "On GNOME Wayland, rely on OS screen-reader announcements, CLI status, or \
                         a GNOME Shell extension for pinned overlay positioning."
                    ),
                )),
                None => lines.push(line(
                    "Floating pill",
                    Verdict::Info,
                    "Overlay layer-shell support was not probed.",
                    None,
                )),
            }
        } else if facts.session.x11_display {
            lines.push(line(
                "Session",
                Verdict::Ok,
                format!("X11 ({desktop})."),
                None,
            ));
        } else {
            lines.push(line(
                "Session",
                Verdict::Missing,
                "No graphical session found (WAYLAND_DISPLAY and DISPLAY are both unset).",
                Some("Start starlingd from inside your desktop session."),
            ));
        }
    } else if facts.session.os == "macos" {
        lines.push(line("Session", Verdict::Ok, "macOS desktop session.", None));
        if let Some(perms) = &facts.macos_permissions {
            lines.push(if perms.accessibility {
                line("Accessibility permission", Verdict::Ok, "Granted.", None)
            } else {
                line(
                    "Accessibility permission",
                    Verdict::Missing,
                    "Not granted: AXUIElement verification and CGEvent typing are blocked.",
                    Some("Enable Starling under System Settings → Privacy & Security → Accessibility."),
                )
            });
            lines.push(if perms.input_monitoring {
                line("Input Monitoring", Verdict::Ok, "Granted.", None)
            } else {
                line(
                    "Input Monitoring",
                    Verdict::Limited,
                    "Not granted: global hotkeys fall back to Carbon (limited hold-to-talk).",
                    Some("Enable Starling under System Settings → Privacy & Security → Input Monitoring."),
                )
            });
        }
    } else if facts.session.os == "windows" {
        lines.push(line("Session", Verdict::Ok, "Windows desktop session.", None));
    }

    // 2. Global shortcuts
    if facts.session.wayland() {
        let portal_ok = facts
            .portal
            .as_ref()
            .and_then(|r| r.as_ref().ok())
            .and_then(|p| p.global_shortcuts_version);
        match (portal_ok, &facts.portal_status) {
            (Some(ver), Some(status @ PortalStatus::Bound { .. })) => lines.push(line(
                "System-wide shortcut",
                Verdict::Ok,
                format!("GlobalShortcuts portal v{ver}. {}", status.describe()),
                None,
            )),
            (Some(ver), Some(status)) => lines.push(line(
                "System-wide shortcut",
                Verdict::Limited,
                format!("GlobalShortcuts portal v{ver}: {}", status.describe()),
                Some("Complete desktop shortcut binding or bind a compositor hotkey to `starling --toggle`."),
            )),
            (Some(ver), None) => lines.push(line(
                "System-wide shortcut",
                Verdict::Limited,
                format!("GlobalShortcuts portal v{ver} present, not yet bound."),
                Some("Run shortcut setup or bind a compositor hotkey to `starling --toggle`."),
            )),
            (None, _) => lines.push(line(
                "System-wide shortcut",
                Verdict::Missing,
                format!("{desktop} exposes no usable GlobalShortcuts portal."),
                Some("Bind a compositor shortcut directly to `starling --toggle` (hold/tap works via CLI or XWayland)."),
            )),
        }
    } else {
        match &facts.shortcut_registration {
            Some(Ok(())) => lines.push(line(
                "System-wide shortcut",
                Verdict::Ok,
                "Global hotkey registered.",
                None,
            )),
            Some(Err(reason)) => lines.push(line(
                "System-wide shortcut",
                Verdict::Missing,
                format!("Global hotkey registration failed: {reason}"),
                Some("Choose another shortcut not held by another app."),
            )),
            None => lines.push(line(
                "System-wide shortcut",
                Verdict::Info,
                "Global hotkey registration not checked.",
                None,
            )),
        }
    }

    // 3. Insertion backends
    let active = facts.insertion.iter().find(|b| b.available);
    match active {
        None => lines.push(line(
            "Text insertion",
            Verdict::Missing,
            "No text insertion backend is available.",
            Some("Use clipboard copy / paste-last, or grant required OS permissions."),
        )),
        Some(b) if facts.session.wayland() && b.scheme == "x11" => lines.push(line(
            "Text insertion",
            Verdict::Limited,
            "X11 typing only (reaches XWayland apps, not native Wayland apps).",
            Some("Use a compositor with zwp_virtual_keyboard_v1 or clipboard paste fallback."),
        )),
        Some(b) if !b.verifies_target => lines.push(line(
            "Text insertion",
            Verdict::Limited,
            format!("{} backend cannot verify which window has focus.", b.scheme),
            Some("Enable allow-unverified opt-in or confirm focus before pasting."),
        )),
        Some(b) => lines.push(line(
            "Text insertion",
            Verdict::Ok,
            format!("Active backend: {} (target verification enabled).", b.scheme),
            None,
        )),
    }

    // 4. Accessibility announcements
    if facts.session.os == "linux" {
        match (&facts.atspi, facts.speech_dispatcher) {
            (Some(Ok(())), Some(true)) => lines.push(line(
                "Screen-reader announcements",
                Verdict::Ok,
                "AT-SPI2 bus and speech-dispatcher are both reachable.",
                None,
            )),
            (_, Some(true)) => lines.push(line(
                "Screen-reader announcements",
                Verdict::Ok,
                "speech-dispatcher is reachable for background announcements.",
                None,
            )),
            (Some(Ok(())), _) => lines.push(line(
                "Screen-reader announcements",
                Verdict::Limited,
                "AT-SPI2 bus reachable, but speech-dispatcher socket/spd-say not found.",
                Some("Install speech-dispatcher for spoken lifecycle announcements."),
            )),
            _ => lines.push(line(
                "Screen-reader announcements",
                Verdict::Limited,
                "Neither AT-SPI2 nor speech-dispatcher is reachable.",
                Some("Install at-spi2-core and speech-dispatcher for non-visual feedback."),
            )),
        }
    }

    // 5. Sound server
    if let Some(Ok(audio)) = &facts.audio {
        lines.push(if audio.pipewire || audio.pulse {
            line("Sound server", Verdict::Ok, "Audio server socket reachable.", None)
        } else {
            line(
                "Sound server",
                Verdict::Limited,
                "No PipeWire or PulseAudio socket detected; falling back to ALSA.",
                Some("Start PipeWire or PulseAudio for reliable mic routing."),
            )
        });
    }

    let ok = !lines.iter().any(|l| l.verdict == Verdict::Missing);
    SystemCheckReport { ok, lines }
}

/// Probe the live OS environment (bounded, safe to run from CLI or daemon).
pub fn gather() -> Facts {
    let inserter = starling_insertion::Inserter::for_this_session();
    let insertion: Vec<InsertionFacts> = inserter
        .availability()
        .into_iter()
        .map(|b| InsertionFacts {
            scheme: b.kind.scheme().to_string(),
            verifies_target: b.verifies_target,
            available: b.availability.is_ok(),
            error: b.availability.err().map(|e| e.message()),
        })
        .collect();

    let session = SessionFacts {
        os: std::env::consts::OS.to_string(),
        session_type: std::env::var("XDG_SESSION_TYPE").ok().filter(|v| !v.is_empty()),
        wayland_display: std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty()),
        x11_display: std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty()),
        desktop: std::env::var("XDG_CURRENT_DESKTOP").ok().filter(|v| !v.is_empty()),
        layer_shell_supported: probe_layer_shell(),
    };

    let speech_dispatcher = {
        use crate::a11y::AnnouncementSink;
        Some(crate::a11y::NativeAnnouncer::new().available())
    };

    #[cfg(target_os = "macos")]
    let macos_permissions = Some(MacOsPermissionFacts {
        accessibility: insertion.iter().any(|b| b.available),
        input_monitoring: crate::shortcut::macos_tap::has_input_monitoring_access(),
    });
    #[cfg(not(target_os = "macos"))]
    let macos_permissions = None;

    #[cfg(target_os = "linux")]
    let audio = {
        let runtime = std::env::var_os("XDG_RUNTIME_DIR").map(std::path::PathBuf::from);
        let pipewire = runtime
            .as_ref()
            .is_some_and(|d| d.join("pipewire-0").exists());
        let pulse = runtime
            .as_ref()
            .is_some_and(|d| d.join("pulse").join("native").exists());
        Some(Ok(AudioFacts { pipewire, pulse }))
    };
    #[cfg(not(target_os = "linux"))]
    let audio = None;

    let (portal, atspi) = std::thread::scope(|s| {
        let p = s.spawn(probe_portal);
        let a = s.spawn(probe_atspi);
        (p.join().unwrap_or(None), a.join().unwrap_or(None))
    });

    Facts {
        session,
        portal,
        insertion,
        atspi,
        speech_dispatcher,
        audio,
        shortcut_registration: None,
        portal_status: None,
        macos_permissions,
    }
}

#[cfg(target_os = "linux")]
fn probe_layer_shell() -> Option<bool> {
    if !crate::shortcut::wayland_session() {
        return None;
    }
    let desktop = std::env::var("XDG_CURRENT_DESKTOP")
        .unwrap_or_default()
        .to_ascii_lowercase();
    // GNOME Mutter intentionally does not implement zwlr_layer_shell_v1.
    if desktop.contains("gnome") {
        return Some(false);
    }
    if desktop.contains("hyprland")
        || desktop.contains("sway")
        || desktop.contains("river")
        || desktop.contains("niri")
        || desktop.contains("cosmic")
        || desktop.contains("kde")
    {
        return Some(true);
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn probe_layer_shell() -> Option<bool> {
    None
}

#[cfg(target_os = "linux")]
fn probe_portal() -> Option<Result<PortalFacts, String>> {
    if !crate::shortcut::wayland_session() {
        return None;
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = std::thread::Builder::new()
        .name("starling-portal-probe".into())
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build();
            let res = match rt {
                Ok(rt) => rt.block_on(async {
                    let conn = zbus::Connection::session()
                        .await
                        .map_err(|e| e.to_string())?;
                    let proxy = zbus::Proxy::new(
                        &conn,
                        "org.freedesktop.portal.Desktop",
                        "/org/freedesktop/portal/desktop",
                        "org.freedesktop.portal.GlobalShortcuts",
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                    let ver: Option<u32> = proxy.get_property("version").await.ok();
                    let mut interfaces = Vec::new();
                    if ver.is_some() {
                        interfaces.push("org.freedesktop.portal.GlobalShortcuts".to_string());
                    }
                    Ok(PortalFacts {
                        interfaces,
                        global_shortcuts_version: ver,
                    })
                }),
                Err(e) => Err(e.to_string()),
            };
            let _ = tx.send(res);
        });
    match rx.recv_timeout(PROBE_TIMEOUT) {
        Ok(res) => Some(res),
        Err(_) => Some(Err("portal probe timed out".to_string())),
    }
}

#[cfg(not(target_os = "linux"))]
fn probe_portal() -> Option<Result<PortalFacts, String>> {
    None
}

#[cfg(target_os = "linux")]
fn probe_atspi() -> Option<Result<(), String>> {
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = std::thread::Builder::new()
        .name("starling-atspi-probe".into())
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build();
            let res = match rt {
                Ok(rt) => rt.block_on(async {
                    let conn = zbus::Connection::session()
                        .await
                        .map_err(|e| e.to_string())?;
                    let proxy = zbus::Proxy::new(
                        &conn,
                        "org.a11y.Bus",
                        "/org/a11y/bus",
                        "org.a11y.Bus",
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                    let _addr: String = proxy
                        .call("GetAddress", &())
                        .await
                        .map_err(|e| e.to_string())?;
                    Ok(())
                }),
                Err(e) => Err(e.to_string()),
            };
            let _ = tx.send(res);
        });
    match rx.recv_timeout(PROBE_TIMEOUT) {
        Ok(res) => Some(res),
        Err(_) => Some(Err("AT-SPI probe timed out".to_string())),
    }
}

#[cfg(not(target_os = "linux"))]
fn probe_atspi() -> Option<Result<(), String>> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gnome_wayland_reports_honest_layer_shell_and_portal_limitations() {
        let facts = Facts {
            session: SessionFacts {
                os: "linux".into(),
                session_type: Some("wayland".into()),
                wayland_display: true,
                x11_display: true,
                desktop: Some("GNOME".into()),
                layer_shell_supported: Some(false),
            },
            portal: Some(Ok(PortalFacts::default())),
            insertion: vec![InsertionFacts {
                scheme: "x11".into(),
                verifies_target: true,
                available: true,
                error: None,
            }],
            atspi: Some(Ok(())),
            speech_dispatcher: Some(false),
            audio: Some(Ok(AudioFacts {
                pipewire: true,
                pulse: true,
            })),
            ..Default::default()
        };
        let report = evaluate(&facts);
        assert!(!report.ok);
        let pill = report.lines.iter().find(|l| l.topic == "Floating pill").unwrap();
        assert_eq!(pill.verdict, Verdict::Limited);
        assert!(pill.summary.contains("compositor-managed"));
        let ins = report.lines.iter().find(|l| l.topic == "Text insertion").unwrap();
        assert_eq!(ins.verdict, Verdict::Limited);
        assert!(ins.summary.contains("XWayland"));
    }
}
