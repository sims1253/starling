# Resident IPC Protocol Contract (v1)

Local authenticated IPC contract between Starling Desktop's always-on resident
layer (`starlingd`, `starling` CLI, `starling-pill`) and the on-demand
Electron + Effect UI main app.

## Transport & Security

- **Unix (Linux / macOS):** Unix domain socket under the per-user `0700`
  runtime directory (`$XDG_RUNTIME_DIR/starling/starling-resident.sock` or
  `/tmp/starling-runtime-<uid>/starling-resident.sock`), verified with
  `SO_PEERCRED` / `LOCAL_PEERCRED` (`PeerPolicy::same_user()`).
- **Windows:** Named pipe `\\.\pipe\starling-resident` with a restrictive
  current-user DACL.
- **Framing:** `u32` big-endian byte length followed by UTF-8 JSON.
  Frames larger than `256 KiB` (`262144` bytes) or zero-length frames are
  rejected before body allocation.
- **Versioning:** Every request carries `v: 1`; unsupported versions receive
  `Reply { reply: { type: "error", code: "unsupported_version", ... } }`.

## Regenerating the Schema

```bash
cd apps/desktop-gpui
cargo run -p starling-resident --bin starling -- schema > ../../packages/contracts/resident-ipc/resident-ipc.schema.json
```

See [`resident-ipc.schema.json`](./resident-ipc.schema.json) for the full
Draft 2020-12 JSON Schema covering `request`, `response`, `command`, `reply`,
`event`, and `status`.

## Process Model

Everyday dictation runs in `starlingd` (+ `starling-pill`) with **0 MB Electron
running**. The Electron + Effect UI main app connects on demand as a subscriber
and control client (`Subscribe`, `Status`, `SystemCheck`, `SetMode`,
`PasteLast`, etc.) and exits cleanly when closed.
