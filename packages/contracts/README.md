# Shared contracts

Language-independent schemas and test fixtures shared across Rust (`crates/`,
`apps/desktop-gpui/`), TypeScript (`apps/desktop/`), Kotlin (`apps/mobile/`),
and Swift (`apps/ios/`).

| Contract | Purpose |
| --- | --- |
| [`openapi.json`](openapi.json) | OpenAI-compatible HTTP/WebSocket API schema (see [`docs/api.md`](../../docs/api.md)) |
| [`resident-ipc/`](resident-ipc/README.md) | Resident IPC v1 wire schema between `starlingd` and `apps/desktop` |
| [`fidelity-corpus/`](fidelity-corpus/) | Synthetic regression fixtures for capture, ASR, and delivery |
| [`insertion-boundary/`](insertion-boundary/) | Cross-platform spacing and casing rules at the cursor boundary |
| [`mode-routing/`](mode-routing/) | Dictation modes, spoken commands, spoken instructions, and staging fixtures |

Resident IPC schema checks live in `apps/desktop/tests/contract.test.mjs` and
`apps/desktop/tests/resident.test.mjs`.
