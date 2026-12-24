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

/// Non-destructive cleanup tier applied after raw ASR transcription.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CleanupTier {
    /// Immutable engine output (zero post-processing).
    Raw,
    /// Deterministic local polish (spoken commands, dictionary replacements, whitespace).
    #[default]
    Polish,
    /// Optional provider enhancement via `starling-processing` with timeout fallback to Polish/Raw.
    Enhanced,
}

impl CleanupTier {
    pub fn as_str(self) -> &'static str {
        match self {
            CleanupTier::Raw => "raw",
            CleanupTier::Polish => "polish",
            CleanupTier::Enhanced => "enhanced",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "raw" => Some(CleanupTier::Raw),
            "polish" => Some(CleanupTier::Polish),
            "enhanced" => Some(CleanupTier::Enhanced),
            _ => None,
        }
    }
}

/// How faithfully the model writes down what was said.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum DictationMode {
    /// Every word, including fillers and false starts.
    #[default]
    Direct,
    /// Without fillers and false starts.
    Clean,
}

impl DictationMode {
    pub fn as_str(self) -> &'static str {
        match self {
            DictationMode::Direct => "Direct",
            DictationMode::Clean => "Clean",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "direct" => Some(DictationMode::Direct),
            "clean" => Some(DictationMode::Clean),
            _ => None,
        }
    }

    /// The other mode, for the shortcut that switches between them.
    pub fn toggled(self) -> Self {
        match self {
            DictationMode::Direct => DictationMode::Clean,
            DictationMode::Clean => DictationMode::Direct,
        }
    }
}

/// Target for staged (non-delivering) recordings triggered from the desktop UI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StagedTarget {
    Scratch,
    Test,
}

impl StagedTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            StagedTarget::Scratch => "scratch",
            StagedTarget::Test => "test",
        }
    }
}

/// User dictionary entry applied during local Polish cleanup.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct DictionaryEntryDto {
    pub word: String,
    pub replacement: String,
}

/// Installation state for a pure-Rust engine model entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum ModelInstallDto {
    NotInstalled,
    Downloading { done: u64, total: u64 },
    Verifying,
    Installed,
    Failed { message: String },
}

/// Model catalog entry exposed over IPC v1 (`cohere2-nano`, `cohere2-2b`, `silero-vad`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ModelInfoDto {
    pub id: String,
    pub label: String,
    pub family: String,
    pub note: String,
    /// Size of the download.
    pub size_bytes: Option<u64>,
    /// What the installed model occupies, including the engine's GPU cache.
    pub disk_bytes: Option<u64>,
    /// Languages this model can be told to expect.
    pub languages: Vec<String>,
    pub recommended: bool,
    pub download_available: bool,
    pub installed_path: Option<String>,
    pub install: ModelInstallDto,
    pub active: bool,
    pub loaded: bool,
}

/// A microphone returned by `list_input_devices`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct InputDeviceDto {
    /// Value for `set_input_device`.
    pub id: String,
    pub label: String,
}

/// A compute device returned by `list_compute_devices`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ComputeDeviceDto {
    /// Selector value for `set_backend` (e.g. `"cpu-simd"`, `"cubecl-wgpu:discrete:0"`).
    pub id: String,
    /// Human-readable device label.
    pub label: String,
    /// Concrete backend runtime (e.g. `"cubecl-wgpu"`, `"cpu-simd"`).
    pub backend: String,
    /// Device category (`"cpu"`, `"discrete_gpu"`, `"integrated_gpu"`, `"virtual_gpu"`, `"gpu"`).
    pub kind: String,
}

/// One persisted version (Raw / Polish / Enhanced / re-process) of a take.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct TakeVersionDto {
    pub rev_id: String,
    pub text: String,
    pub model_id: Option<String>,
    pub mode: Option<String>,
    pub tier: CleanupTier,
    pub fallback_reason: Option<String>,
    pub created_utc: Option<String>,
}

/// History record returned by `list_history`, `get_take`, and `reprocess_take`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct HistoryTakeDto {
    pub id: String,
    pub created_utc: String,
    pub duration_ms: u64,
    pub sample_rate: u32,
    pub status: String,
    pub audio_format: String,
    pub raw_text: String,
    pub versions: Vec<TakeVersionDto>,
    pub peaks: Vec<f32>,
    pub problems: Vec<String>,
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
    pub mode: DictationMode,
    pub last_dictation_available: bool,
    pub live_preview: String,
    pub stable_words: usize,
    pub active_app_id: Option<String>,
    pub active_window_title: Option<String>,
    pub pill_placement: String,
    pub pill_placement_reason: Option<String>,
    #[serde(default = "default_true")]
    pub pill_enabled: bool,
    #[serde(default = "default_pill_theme")]
    pub pill_theme: String,
    pub shortcut_backend: String,
    /// Global dictation shortcut (e.g. `"Ctrl+Shift+Space"`). With the `portal`
    /// backend it is the desktop's wording, and empty when not known.
    pub hotkey: String,
    /// Why the shortcut is not active, when it is not.
    pub hotkey_error: Option<String>,
    /// Preferred microphone id; `None` follows the system default.
    pub input_device: Option<String>,
    /// Folder that receives a WAV copy of every take kept in history.
    pub audio_export_dir: Option<String>,
    /// Spoken language (e.g. `"en"`); `None` lets the model detect it.
    pub language: Option<String>,
    /// Days until a recording's audio is deleted; `None` keeps it. The
    /// transcript always stays.
    pub audio_retention_days: Option<u32>,
    /// Whether `starlingd` starts when the user logs in.
    pub start_at_login: bool,
    /// Shell command that toggles dictation, for desktops where Starling
    /// cannot register the shortcut itself.
    pub toggle_command: String,
    pub a11y_backend: String,
    pub a11y_available: bool,
    pub allow_unverified: bool,
    /// Whether real audio capture + inference engine are attached to this daemon.
    /// `false` only in `--preview-lifecycle` mode without an attached capture host.
    pub audio_attached: bool,
    /// Active selected model ID (e.g. `"cohere2-nano"`, `"cohere2-2b"`).
    #[serde(default)]
    pub active_model_id: Option<String>,
    /// Whether the active ASR model is currently resident in memory.
    #[serde(default)]
    pub model_loaded: bool,
    /// User-configured compute backend or device preference (`"auto"`, `"cpu-simd"`,
    /// `"cubecl-wgpu"`, `"cubecl-wgpu:discrete:0"`, etc.).
    #[serde(default = "default_auto")]
    pub backend_preference: String,
    /// Active compute backend (`"cubecl-wgpu"`, `"cubecl-vulkan"`, `"cubecl-metal"`,
    /// `"cubecl-cuda"`, `"cubecl-rocm"`, `"cpu-simd"`, or `"unloaded"`).
    #[serde(default = "default_unloaded")]
    pub engine_backend: String,
    /// Human-readable device description reported by `starling-engine`.
    #[serde(default)]
    pub engine_device: Option<String>,
    /// Active VAD backend (`"silero-vad-v5"`, `"energy-fallback"`, or `"disabled"`).
    #[serde(default = "default_vad_backend")]
    pub vad_backend: String,
    /// Whether VAD detected speech during the active/most recent take.
    #[serde(default)]
    pub vad_speech_detected: bool,
    /// Default non-destructive cleanup tier applied after transcription.
    #[serde(default)]
    pub cleanup_tier: CleanupTier,
    /// Set when the active take is a staged recording (no system delivery).
    #[serde(default)]
    pub staged_target: Option<StagedTarget>,
    /// Final transcript text from the most recent completed take (normal or staged).
    #[serde(default)]
    pub last_transcript: Option<String>,
    /// Count of installed pure-Rust ASR models available for immediate loading.
    #[serde(default)]
    pub models_available: usize,
    pub resident_rss_bytes: Option<u64>,
}

fn default_true() -> bool {
    true
}

fn default_pill_theme() -> String {
    "dark".to_string()
}

fn default_unloaded() -> String {
    "unloaded".to_string()
}

fn default_auto() -> String {
    "auto".to_string()
}

fn default_vad_backend() -> String {
    "disabled".to_string()
}

/// Commands sent from `starling` CLI, `starling-pill`, or the Electron UI to `starlingd`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum ResidentCommand {
    Toggle,
    Start,
    /// Start a staged recording (`scratch` or `test`) that transcribes and emits
    /// `final_transcript` without performing system text delivery.
    StartStaged { target: StagedTarget },
    Stop,
    Cancel,
    PasteLast,
    SetMode { mode: DictationMode },
    SetPill { enabled: bool, theme: String },
    SetCleanupTier { tier: CleanupTier },
    SetHotkey { hotkey: String },
    /// Opens the desktop's shortcut dialog, when `shortcutBackend` is `portal`.
    ConfigureHotkey,
    /// `None` follows the system default input.
    SetInputDevice { device: Option<String> },
    ListInputDevices,
    /// `None` stops exporting.
    SetAudioExportDir { path: Option<String> },
    /// `None` detects the language. Otherwise one of `ModelInfoDto::languages`.
    SetLanguage { language: Option<String> },
    /// `None` keeps recordings until they are deleted by hand.
    SetAudioRetention { days: Option<u32> },
    SetStartAtLogin { enabled: bool },
    GetDictionary,
    SetDictionary { entries: Vec<DictionaryEntryDto> },
    ListModels,
    SelectModel { model_id: String, backend: Option<String> },
    /// Sets the compute backend or specific device (`"auto"`, `"cpu-simd"`, `"cubecl-wgpu:discrete:0"`, etc.).
    SetBackend { backend: String },
    /// Lists selectable inference devices (discovered GPUs + CPU SIMD).
    ListComputeDevices,
    /// Registers a local checkpoint, or without `source_path` downloads the
    /// pinned one in the background and reports through `model_status`.
    InstallModel { model_id: String, source_path: Option<String> },
    /// Stops a download, keeping what arrived for the next `install_model`.
    CancelDownload { model_id: String },
    DeleteModel { model_id: String },
    LoadModel,
    UnloadModel,
    ListHistory { offset: usize, limit: usize },
    GetTake { capture_id: String },
    ReprocessTake {
        capture_id: String,
        model_id: Option<String>,
        mode: Option<DictationMode>,
        tier: Option<CleanupTier>,
    },
    DeleteTake { capture_id: String },
    /// Writes a take's audio to a temporary WAV that the caller reads and then
    /// removes. The next request may remove it too.
    GetTakeAudio { capture_id: String },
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
        mode: DictationMode,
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
    FinalTranscript {
        capture_id: Option<String>,
        staged_target: Option<StagedTarget>,
        raw_text: String,
        text: String,
        tier_used: CleanupTier,
        fallback_reason: Option<String>,
        model_id: Option<String>,
        mode: DictationMode,
        backend: String,
    },
    DictionaryChanged {
        entries: Vec<DictionaryEntryDto>,
    },
    ModelStatus {
        model_id: String,
        install: ModelInstallDto,
        active: bool,
        loaded: bool,
        backend: String,
        device: Option<String>,
    },
    HistoryUpdated {
        capture_id: String,
        action: String,
    },
    VadState {
        speech_detected: bool,
        probability: Option<f32>,
    },
    CleanupResult {
        capture_id: String,
        requested_tier: CleanupTier,
        used_tier: CleanupTier,
        fallback_reason: Option<String>,
    },
    /// The user quit Starling from the tray, so windows should close too.
    Quitting,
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
    Dictionary {
        entries: Vec<DictionaryEntryDto>,
    },
    InputDevices {
        devices: Vec<InputDeviceDto>,
    },
    ComputeDevices {
        devices: Vec<ComputeDeviceDto>,
    },
    Models {
        models: Vec<ModelInfoDto>,
        active_model_id: Option<String>,
        active_backend: String,
        active_device: Option<String>,
        model_loaded: bool,
    },
    History {
        takes: Vec<HistoryTakeDto>,
        total: usize,
        offset: usize,
    },
    Take {
        take: HistoryTakeDto,
    },
    TakeAudio {
        path: String,
    },
    Reprocessed {
        take: HistoryTakeDto,
        text: String,
        tier_used: CleanupTier,
        fallback_reason: Option<String>,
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
