//! Pure-Rust desktop inference engine for Starling.
//!
//! Zero GGML and zero ONNX Runtime:
//! - Compute: [`backend::ComputeBackend`] backed by **`cubecl`** (Vulkan / Metal /
//!   CUDA / ROCm / WGPU) with a built-in pure-Rust SIMD CPU fallback (`pulp` + `faer`).
//! - Primary ASR: [`cohere2::Cohere2Model`] serving both
//!   `CohereLabs/cohere-transcribe-2.0-nano` (450M) and `CohereLabs/cohere-transcribe-2.0` (2B)
//!   from a single architecture definition.
//! - Reusable Conformer blocks: [`conformer`].
//! - Voice activity detection: pure-Rust Silero VAD ([`vad::SileroVad`]) behind
//!   [`traits::VadProvider`].

pub mod audio;
pub mod backend;
pub mod cohere2;
pub mod conformer;
pub mod loader;
pub mod tensor;
pub mod traits;
pub mod vad;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;

pub use backend::{BackendKind, BackendPreference, ComputeBackend, GpuQuantPolicy};
pub use traits::{
    AsrOptions, AsrProvider, Transcript, TranscriptMode, VadEvent, VadProvider, WordSpan,
};

/// Errors produced by loading, repacking, or executing models in `starling-engine`.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid model format: {0}")]
    Format(String),
    #[error("missing tensor: {0}")]
    MissingTensor(String),
    #[error("shape mismatch for {name}: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("unsupported dtype {dtype} for tensor {name}")]
    UnsupportedDtype { name: String, dtype: String },
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("backend error ({backend}): {message}")]
    Backend { backend: String, message: String },
    #[error("operation cancelled")]
    Cancelled,
}

/// Result alias for engine operations.
pub type Result<T> = std::result::Result<T, EngineError>;

/// Cooperative, lock-free cancellation handle shared across encoder, decoder,
/// and alignment calls.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
}

impl CancelToken {
    /// Creates an active (uncancelled) token.
    pub fn new() -> Self {
        Self::default()
    }

    /// Signals cancellation to any in-flight engine call observing this token.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }

    /// Returns `true` if cancellation has been requested.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    /// Returns `Err(EngineError::Cancelled)` if cancellation has been requested.
    #[inline]
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(EngineError::Cancelled)
        } else {
            Ok(())
        }
    }
}
