//! `starling-resident` — the everyday resident layer for Starling Desktop:
//!
//! - [`protocol`] — frozen versioned (`v = 1`) local IPC wire format shared
//!   by `starlingd`, `starling` CLI, `starling-pill`, and the Electron +
//!   Effect UI main app.
//! - [`schema`] — JSON Schema exporter for `packages/contracts/resident-ipc/`.
//! - [`models`] — pure-Rust `starling-engine` model catalog (`cohere2-nano`,
//!   `cohere2-2b`, `silero-vad`) and persisted resident configuration.
//! - [`engine_worker`] — demand-loaded `starling-engine` (`cubecl` + SIMD CPU)
//!   worker with idle eviction, cancellation, and live chunked preview tracking.
//! - [`vad`] — pure-Rust Silero VAD v5 wrapper preserving manual hold/toggle.
//! - [`capture`] — `cpal` 16 kHz capture + fsynced journaling abstraction.
//! - [`cleanup`] — 3-tier non-destructive Raw / Polish / Enhanced pipeline.
//! - [`store`] — crash-safe `store_v2` history + FLAC persistence facade.
//! - [`download`] — verified, resumable model downloads.
//! - [`daemon`] — always-on OS-local IPC daemon (`starlingd`).
//! - [`client`] — synchronous IPC client used by `starling` CLI and tests.

pub mod auth;
pub mod capture;
pub mod cleanup;
pub mod client;
pub mod daemon;
pub mod download;
pub mod engine_worker;
pub mod gpu_probe;
pub mod models;
pub mod platform;
pub mod protocol;
pub mod schema;
pub mod store;
pub mod vad;

pub use client::ResidentClient;
pub use daemon::{default_socket_path, DaemonConfig, ResidentDaemon};
pub use protocol::{
    CleanupTier, ComputeDeviceDto, DaemonPhase, DaemonStatus, DictationMode, DictionaryEntryDto,
    HistoryTakeDto, InputDeviceDto, ModelInfoDto, ModelInstallDto, ResidentCommand, ResidentEvent,
    ResidentReply, ResidentRequest, ResidentResponse, StagedTarget, TakeVersionDto,
    MAX_FRAME_BYTES, PROTOCOL_VERSION,
};
pub use schema::export_contract_schema;
