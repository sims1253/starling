# Domain glossary

## Take

One microphone capture, its optional live transcription session, and the
settlement of its saved audio and transcript. On Android, `TakeRecorder` owns
this lifetime. Stopping or canceling a take keeps ordinary audio on disk. A
take started in a private field is ephemeral and deleted once it settles.

## Recording

The stored audio and metadata identified by a recording ID. Retries attach new
transcript versions to the same recording. A recording survives its UI window,
keyboard, or recognition client.

## Staged draft

Editable text waiting for an explicit delivery action (Copy, Insert, or
Deliver). A draft can combine several takes, so it outlives any single capture.

## Resident daemon (`starlingd`)

The per-user Rust background process on desktop. It owns microphone capture,
global shortcuts, local history storage, the pure-Rust speech engine, and the
floating recording pill. The Electron UI connects to it over Resident IPC v1
and exits when its window closes.

## Floating pill (`starling-pill`)

The lightweight native recording indicator rendered by `starlingd` with
`tiny-skia` and `cosmic-text`. It mirrors capture state visually and is never
the only accessible control surface; screen-reader announcements and the
`starling` CLI expose the same state.

## Cleanup tier

The level of post-processing applied to a transcript: **Raw** keeps the exact
model output, **Polish** applies punctuation and dictionary rules, and
**Enhanced** applies heavier cleanup when configured. Raw text is always
retained alongside processed versions.
