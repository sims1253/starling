//! `starling-resident` — the everyday resident layer for Starling Desktop:
//!
//! - [`protocol`] — frozen versioned (`v = 1`) local IPC wire format shared
//!   by `starlingd`, `starling` CLI, `starling-pill`, and the Electron +
//!   Effect UI main app.
//! - [`schema`] — JSON Schema exporter for `packages/contracts/resident-ipc/`.
//! - [`daemon`] — always-on OS-local IPC daemon (`starlingd`) coordinating
//!   activation, focus-safe delivery, native screen-reader announcements,
//!   and the floating recording pill with 0 MB Electron running.
//! - [`client`] — synchronous IPC client used by `starling` CLI and tests.

pub mod client;
pub mod daemon;
pub mod protocol;
pub mod schema;

pub use client::ResidentClient;
pub use daemon::{default_socket_path, DaemonConfig, ResidentDaemon};
pub use protocol::{
    DaemonPhase, DaemonStatus, ResidentCommand, ResidentEvent, ResidentReply, ResidentRequest,
    ResidentResponse, MAX_FRAME_BYTES, PROTOCOL_VERSION,
};
pub use schema::export_contract_schema;
