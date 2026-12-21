//! Seam for plugging `Phonon-2.5` / Parakeet TDT (FastConformer + TDT transducer head)
//! directly into `starling-engine` reusing [`crate::conformer::FastConformerEncoder`].

use crate::conformer::FastConformerConfig;
use crate::{CancelToken, Result};

/// Hyperparameters for a Token-and-Duration Transducer (TDT) decoder head.
#[derive(Debug, Clone)]
pub struct TdtConfig {
    pub encoder: FastConformerConfig,
    pub vocab_size: usize,
    pub blank_id: u32,
    pub durations: Vec<u32>,
    pub pred_hidden: usize,
    pub pred_layers: usize,
    pub joint_hidden: usize,
    pub max_symbols_per_step: usize,
}

/// Output of one greedy TDT joint step: emitted token id and frame duration skip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TdtStep {
    pub token_id: u32,
    pub duration_skip: u32,
}

/// Reusable interface for RNN-T / TDT transducer decoders running over
/// [`crate::conformer::FastConformerOutput::hidden`] frames.
pub trait TdtDecoderHead: Send + Sync {
    fn config(&self) -> &TdtConfig;

    /// Runs greedy TDT decoding over encoded frames `[n_frames, hidden_size]`,
    /// returning emitted `(token_id, encoder_frame_index)` pairs.
    fn decode_greedy(
        &self,
        encoder_hidden: &[f32],
        n_frames: usize,
        valid_frames: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<(u32, usize)>>;
}
