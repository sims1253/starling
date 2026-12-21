//! Versioned local IPC protocol (`v = 1`) for the Starling resident layer.
//!
//! Wire framing: `u32` big-endian byte length followed by UTF-8 JSON.
//! Every frame length is checked against [`MAX_FRAME_BYTES`] before
//! allocation so a misbehaving peer cannot exhaust daemon memory.

use std::io::{self, Read, Write};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use starling_pill::PillThemeMode;
use starling_platform::ActiveAppInfo;

/// Frozen wire protocol revision.
pub const PROTOCOL_VERSION: u32 = 1;

/// Maximum serialized IPC frame size (256 KiB).
pub const MAX_FRAME_BYTES: usize = 256 * 1024;

/// High-level resident daemon state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DaemonPhase {
    #[default]
    Idle,
    Starting,
    Listening,
    Finishing,
    Processing,
    Delivering,
    Delivered,
    Failed,
    Cancelled,
}

impl DaemonPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            DaemonPhase::Idle => "idle",
            DaemonPhase::Starting => "starting",
            DaemonPhase::Listening => "listening",
            DaemonPhase::Finishing => "finishing",
            DaemonPhase::Processing => "processing",
            DaemonPhase::Delivering => "delivering",
            DaemonPhase::Delivered => "delivered",
            DaemonPhase::Failed => "failed",
            DaemonPhase::Cancelled => "cancelled",
        }
    }
}

/// Complete status snapshot returned by `status --json` and pushed on state changes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct DaemonStatus {
    pub protocol_version: u32,
    pub pid: u32,
    pub phase: DaemonPhase,
    pub active_take: Option<u64>,
    pub elapsed_ms: u64,
    pub mode: String,
    pub last_dictation_available: bool,
    pub live_preview: String,
    pub stable_words: usize,
    pub active_app_id: Option<String>,
    pub active_window_title: Option<String>,
    pub pill_placement: String,
    pub pill_placement_reason: Option<String>,
    pub shortcut_backend: String,
    pub a11y_backend: String,
    pub a11y_available: bool,
    pub allow_unverified: bool,
    /// Whether real audio capture + inference engine are attached to this daemon.
    /// `false` in the foundation build unless a capture/engine host is wired.
    pub audio_attached: bool,
    pub resident_rss_bytes: Option<u64>,
}

/// Commands sent from `starling` CLI, `starling-pill`, or the Electron UI to `starlingd`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum ResidentCommand {
    Toggle,
    Start,
    Stop,
    Cancel,
    PasteLast,
    SetMode { mode: String },
    Status,
    SystemCheck,
    Subscribe,
    ExportSchema,
    Shutdown,
}

/// Client → Daemon request envelope.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ResidentRequest {
    pub v: u32,
    pub id: String,
    pub command: ResidentCommand,
}

impl ResidentRequest {
    pub fn new(id: impl Into<String>, command: ResidentCommand) -> Self {
        Self {
            v: PROTOCOL_VERSION,
            id: id.into(),
            command,
        }
    }
}

/// Diagnostic line serialized over IPC (mirrors `starling_platform::CheckLine`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct CheckLineDto {
    pub topic: String,
    pub verdict: String,
    pub summary: String,
    pub fix: Option<String>,
}

impl CheckLineDto {
    pub fn from_check(line: &starling_platform::CheckLine) -> Self {
        let verdict = match line.verdict {
            starling_platform::Verdict::Ok => "ok",
            starling_platform::Verdict::Limited => "limited",
            starling_platform::Verdict::Missing => "missing",
            starling_platform::Verdict::Info => "info",
        };
        Self {
            topic: line.topic.clone(),
            verdict: verdict.to_string(),
            summary: line.summary.clone(),
            fix: line.fix.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct SystemCheckDto {
    pub ok: bool,
    pub lines: Vec<CheckLineDto>,
}

impl SystemCheckDto {
    pub fn from_report(report: &starling_platform::SystemCheckReport) -> Self {
        Self {
            ok: report.ok,
            lines: report.lines.iter().map(CheckLineDto::from_check).collect(),
        }
    }
}

/// Active app summary DTO (app ID + window title only; never screenshots).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ActiveAppDto {
    pub app_id: Option<String>,
    pub window_title: Option<String>,
    pub pid: Option<u32>,
    pub backend: String,
    pub is_terminal: bool,
}

impl ActiveAppDto {
    pub fn from_info(info: &ActiveAppInfo) -> Self {
        Self {
            app_id: info.app_id.clone(),
            window_title: info.window_title.clone(),
            pid: info.pid,
            backend: info.backend.clone(),
            is_terminal: info.is_terminal,
        }
    }
}

/// Semantic events pushed from `starlingd` to subscribed clients.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum ResidentEvent {
    StateChanged {
        status: DaemonStatus,
    },
    AudioLevel {
        level: f32,
        elapsed_ms: u64,
    },
    LiveText {
        text: String,
        stable_words: usize,
    },
    ActiveApp {
        app: Option<ActiveAppDto>,
    },
    ModeChanged {
        mode: String,
    },
    Announcement {
        message: String,
        priority: String,
    },
    DeliveryResult {
        ok: bool,
        evidence: Option<String>,
        paste_chord: Option<String>,
        clipboard_restored: Option<bool>,
        error: Option<String>,
    },
    PillConfig {
        theme: String,
        click_through: bool,
        screen_share_excluded: bool,
    },
    Error {
        code: String,
        message: String,
    },
}

impl ResidentEvent {
    pub fn pill_config(theme: PillThemeMode, click_through: bool, screen_share_excluded: bool) -> Self {
        let name = match theme {
            PillThemeMode::Dark => "dark",
            PillThemeMode::Light => "light",
            PillThemeMode::HighContrast => "high_contrast",
        };
        Self::PillConfig {
            theme: name.to_string(),
            click_through,
            screen_share_excluded,
        }
    }
}

/// Replies to a specific [`ResidentRequest`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum ResidentReply {
    Ack {
        ok: bool,
        message: Option<String>,
    },
    Status {
        status: DaemonStatus,
    },
    SystemCheck {
        report: SystemCheckDto,
    },
    Subscribed {
        protocol: u32,
        status: DaemonStatus,
    },
    Schema {
        schema: serde_json::Value,
    },
    Error {
        code: String,
        message: String,
    },
}

/// Daemon → Client frame envelope carrying either a request reply or a pushed event.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum ResidentResponse {
    Reply {
        v: u32,
        id: String,
        reply: ResidentReply,
    },
    Event {
        v: u32,
        event: ResidentEvent,
    },
}

impl ResidentResponse {
    pub fn reply(id: impl Into<String>, reply: ResidentReply) -> Self {
        Self::Reply {
            v: PROTOCOL_VERSION,
            id: id.into(),
            reply,
        }
    }

    pub fn event(event: ResidentEvent) -> Self {
        Self::Event {
            v: PROTOCOL_VERSION,
            event,
        }
    }
}

/// Write one length-prefixed JSON frame.
pub fn write_frame<W: Write, T: Serialize>(writer: &mut W, value: &T) -> io::Result<()> {
    let bytes = serde_json::to_vec(value)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if bytes.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("frame exceeds {MAX_FRAME_BYTES} bytes"),
        ));
    }
    let len = (bytes.len() as u32).to_be_bytes();
    writer.write_all(&len)?;
    writer.write_all(&bytes)?;
    writer.flush()
}

/// Read one length-prefixed JSON frame, checking length before allocation.
/// Distinguishes an idle timeout before any header byte from a mid-frame timeout.
pub fn read_frame<R: Read, T: for<'de> Deserialize<'de>>(reader: &mut R) -> io::Result<T> {
    let mut header = [0u8; 4];
    match reader.read(&mut header[..1]) {
        Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "EOF")),
        Ok(_) => {}
        Err(e) => return Err(e),
    }
    reader.read_exact(&mut header[1..]).map_err(|e| {
        if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) {
            io::Error::new(e.kind(), format!("partial frame header timeout: {e}"))
        } else {
            e
        }
    })?;
    let len = u32::from_be_bytes(header) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid frame length {len} (max {MAX_FRAME_BYTES})"),
        ));
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).map_err(|e| {
        if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) {
            io::Error::new(e.kind(), format!("partial frame body timeout: {e}"))
        } else {
            e
        }
    })?;
    serde_json::from_slice(&buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_round_trips_and_rejects_oversized() {
        let req = ResidentRequest::new("r1", ResidentCommand::Toggle);
        let mut buf = Vec::new();
        write_frame(&mut buf, &req).unwrap();
        let decoded: ResidentRequest = read_frame(&mut &buf[..]).unwrap();
        assert_eq!(decoded, req);

        let bad_len = ((MAX_FRAME_BYTES + 1) as u32).to_be_bytes();
        let err = read_frame::<_, ResidentRequest>(&mut &bad_len[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }
}
