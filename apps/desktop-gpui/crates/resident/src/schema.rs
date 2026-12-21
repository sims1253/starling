//! Exports the frozen v1 resident IPC JSON Schema for the Electron + Effect
//! UI main app and external tooling.
//!
//! All definitions are generated from a single root [`ResidentContractBundle`]
//! so every `#/$defs/...` reference resolves cleanly in any Draft 2020-12
//! validator or code generator.

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::protocol::{
    DaemonStatus, ResidentCommand, ResidentEvent, ResidentReply, ResidentRequest, ResidentResponse,
    MAX_FRAME_BYTES, PROTOCOL_VERSION,
};

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
struct ResidentContractBundle {
    request: ResidentRequest,
    response: ResidentResponse,
    command: ResidentCommand,
    reply: ResidentReply,
    event: ResidentEvent,
    status: DaemonStatus,
}

/// Build the single self-contained Draft 2020-12 JSON Schema describing every
/// message in the resident IPC protocol.
pub fn export_contract_schema() -> Value {
    let mut schema = serde_json::to_value(schema_for!(ResidentContractBundle))
        .expect("contract schema serializes to JSON");
    if let Some(obj) = schema.as_object_mut() {
        obj.insert(
            "$id".to_string(),
            json!("https://starling.dev/schemas/resident-ipc.v1.schema.json"),
        );
        obj.insert(
            "title".to_string(),
            json!("Starling Resident IPC Protocol v1"),
        );
        obj.insert(
            "description".to_string(),
            json!(
                "Length-prefixed (u32 big-endian) JSON protocol between starlingd, \
                 starling CLI, starling-pill, and the Electron + Effect UI main app."
            ),
        );
        obj.insert("protocolVersion".to_string(), json!(PROTOCOL_VERSION));
        obj.insert(
            "framing".to_string(),
            json!({
                "header": "u32_be_length",
                "maxFrameBytes": MAX_FRAME_BYTES,
                "encoding": "utf-8-json"
            }),
        );
    }
    schema
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_refs<'a>(value: &'a Value, out: &mut Vec<&'a str>) {
        match value {
            Value::Object(map) => {
                if let Some(Value::String(r)) = map.get("$ref") {
                    out.push(r.as_str());
                }
                for v in map.values() {
                    collect_refs(v, out);
                }
            }
            Value::Array(items) => {
                for v in items {
                    collect_refs(v, out);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn exported_schema_has_no_broken_refs() {
        let schema = export_contract_schema();
        assert_eq!(schema["protocolVersion"], PROTOCOL_VERSION);
        let defs = schema["$defs"].as_object().expect("root $defs object");
        let mut refs = Vec::new();
        collect_refs(&schema, &mut refs);
        assert!(!refs.is_empty(), "expected internal $refs");
        for r in refs {
            let name = r
                .strip_prefix("#/$defs/")
                .unwrap_or_else(|| panic!("unexpected external or non-root $ref: {r}"));
            assert!(defs.contains_key(name), "broken $ref {r}");
        }
        // Verify camelCase fields appear inside ResidentEvent.
        let event_json = serde_json::to_string(&schema["$defs"]["ResidentEvent"]).unwrap();
        assert!(event_json.contains("elapsedMs"), "expected camelCase elapsedMs");
        assert!(event_json.contains("stableWords"), "expected camelCase stableWords");
        assert!(!event_json.contains("elapsed_ms"), "unexpected snake_case elapsed_ms");
    }

    #[test]
    fn committed_contract_schema_matches_export() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../packages/contracts/resident-ipc/resident-ipc.schema.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let committed: Value = serde_json::from_str(&text).expect("valid committed JSON schema");
        assert_eq!(
            committed,
            export_contract_schema(),
            "packages/contracts/resident-ipc/resident-ipc.schema.json is out of sync; regenerate with `starling schema`"
        );
    }
}
