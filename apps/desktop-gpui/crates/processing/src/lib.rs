//! `starling-processing` — insertion boundary rules, deterministic spoken
//! command transforms, and the processing provider contract.

pub mod boundary;
pub mod contract;
pub mod prompt;
pub mod providers;
pub mod transforms;

pub use starling_dictation::client::CancelToken;
