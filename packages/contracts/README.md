# Shared contracts

Language-independent schemas and test fixtures shared across Rust (`crates/`,
`apps/desktop-gpui/`), TypeScript (`apps/desktop/`), Kotlin (`apps/mobile/`),
Swift (`apps/ios/`), C++ (`cpp/`, `backends/native/`), and Python (`tests/`).

| Contract | Purpose |
| --- | --- |
| [`openapi.json`](openapi.json) | HTTP/WebSocket API schema for `starling-serve` (see [`docs/api.md`](../../docs/api.md)) |
| [`resident-ipc/`](resident-ipc/README.md) | Resident IPC v1 wire schema between `starlingd` and `apps/desktop` |
| [`runtime-protocol/`](runtime-protocol/README.md) | Versioned state-machine protocol for `starling-runtime` and `starling-runtime-host` |
| [`capabilities/`](capabilities/README.md) | Server capability descriptor and client limits |
| [`fidelity-corpus/`](fidelity-corpus/) | Synthetic regression fixtures and mutant gates for capture, ASR, and delivery |
| [`insertion-boundary/`](insertion-boundary/) | Cross-platform spacing and casing rules at the cursor boundary |
| [`insight-events/`](insight-events/README.md) | Local dictation telemetry event schema and aggregation oracle |
| [`mode-routing/`](mode-routing/) | Dictation modes, spoken commands, spoken instructions, and staging fixtures |
| [`multilingual/`](multilingual/README.md) | Locale-aware number, quotation, and casing conformance rules |
| [`personalization/`](personalization/README.md) | Dictionary and vocabulary suggestion schemas |

Live HTTP contract tests live in `backends/native/tests/`; Resident IPC schema
checks live in `apps/desktop/tests/contract.test.mjs` and
`apps/desktop/tests/resident.test.mjs`.
