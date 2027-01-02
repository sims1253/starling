# Shared contracts

Language-independent schemas and test fixtures shared across Rust (`crates/`,
`apps/desktop-gpui/`), TypeScript (`apps/desktop/`), and Kotlin (`apps/mobile/`).

| Contract | Purpose |
| --- | --- |
| [`resident-ipc/`](resident-ipc/README.md) | Resident IPC v1 wire schema between `starlingd` and `apps/desktop` |
| [`fidelity-corpus/`](fidelity-corpus/) | Synthetic regression fixtures for capture, ASR, and delivery |
| [`insertion-boundary/`](insertion-boundary/) | Cross-platform spacing and casing rules at the cursor boundary |
| [`mode-routing/`](mode-routing/) | Dictation modes, spoken commands, spoken instructions, and staging fixtures |

Resident IPC schema checks live in `apps/desktop/tests/contract.test.mjs` and
`apps/desktop/tests/resident.test.mjs`.
