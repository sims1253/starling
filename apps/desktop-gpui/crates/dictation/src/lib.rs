//! Dictation logic and IO without UI: audio prep, the transcription
//! client, storage v2, settings, the bundled engine, and capture.

pub mod audio;
pub mod client;
pub mod disk;
pub mod engine;
pub mod flac;
pub mod journal;
pub mod microphone;
pub mod process;
pub mod recorder;
pub mod settings;
pub mod storage;
pub mod store_v2;
pub mod speedcheck;
pub mod vocab_miner;
