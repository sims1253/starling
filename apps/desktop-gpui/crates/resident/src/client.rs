//! Synchronous IPC client for `starling` CLI, Electron helper, and tests.

use std::path::Path;
use std::time::Duration;

use starling_runtime_host::platform::{self, TransportConn};

use crate::protocol::{
    read_frame, write_frame, ResidentCommand, ResidentReply, ResidentRequest, ResidentResponse,
    PROTOCOL_VERSION,
};

pub struct ResidentClient {
    conn: Box<dyn TransportConn>,
    next_id: u64,
}

impl ResidentClient {
    pub fn connect(socket_path: &Path) -> Result<Self, String> {
        let conn = platform::connect(socket_path)
            .map_err(|e| format!("could not connect to starlingd at {}: {e}", socket_path.display()))?;
        let _ = conn.set_read_timeout(Some(Duration::from_secs(10)));
        let _ = conn.set_write_timeout(Some(Duration::from_secs(5)));
        Ok(Self { conn, next_id: 1 })
    }

    pub fn send(&mut self, command: ResidentCommand) -> Result<ResidentReply, String> {
        let long_running = matches!(
            command,
            ResidentCommand::ReprocessTake { .. } | ResidentCommand::LoadModel
        );
        if long_running {
            let _ = self.conn.set_read_timeout(Some(Duration::from_secs(600)));
        }
        let id = format!("cli-{}", self.next_id);
        self.next_id += 1;
        let req = ResidentRequest {
            v: PROTOCOL_VERSION,
            id: id.clone(),
            command,
        };
        let result = (|| {
            write_frame(&mut self.conn, &req).map_err(|e| format!("IPC write failed: {e}"))?;
            loop {
                let msg: ResidentResponse =
                    read_frame(&mut self.conn).map_err(|e| format!("IPC read failed: {e}"))?;
                match msg {
                    ResidentResponse::Reply {
                        id: reply_id,
                        reply,
                        ..
                    } if reply_id == id => return Ok(reply),
                    ResidentResponse::Event {
                        event: crate::protocol::ResidentEvent::Error { code, message },
                        ..
                    } => return Err(format!("{code}: {message}")),
                    ResidentResponse::Event { .. } => continue,
                    ResidentResponse::Reply { id: reply_id, .. } => {
                        return Err(format!("unexpected reply id {reply_id} (expected {id})"));
                    }
                }
            }
        })();
        if long_running {
            let _ = self.conn.set_read_timeout(Some(Duration::from_secs(10)));
        }
        result
    }

    pub fn read_event(&mut self) -> Result<ResidentResponse, String> {
        read_frame(&mut self.conn).map_err(|e| format!("IPC read failed: {e}"))
    }
}
