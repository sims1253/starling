//! Core provider traits decoupling Starling desktop code from model internals.

use crate::{CancelToken, EngineError, Result};

/// Decoding style token for models with native formatting modes (Cohere Transcribe 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TranscriptMode {
    /// Preserve filler words / hesitations / spoken disfluencies (`<|verbatim|>`).
    #[default]
    Verbatim,
    /// Normalized / cleaned transcript (`<|clean|>`).
    Clean,
}

/// Per-utterance ASR decoding options.
#[derive(Debug, Clone)]
pub struct AsrOptions {
    /// ISO language code (e.g. `"en"`, `"de"`), or `None` for automatic detection (`<|unklang|>`).
    pub language: Option<String>,
    /// Native formatting mode (`verbatim` vs `clean`).
    pub mode: TranscriptMode,
    /// Emit punctuation and capitalization (`<|pnc|>` vs `<|nopnc|>`).
    pub punctuation: bool,
    /// Run auxiliary alignment heads to populate [`Transcript::words`].
    pub word_timestamps: bool,
}

impl Default for AsrOptions {
    fn default() -> Self {
        Self {
            language: None,
            mode: TranscriptMode::Verbatim,
            punctuation: true,
            word_timestamps: false,
        }
    }
}

/// Byte span and timing metadata for a single recognized word (or CJK piece).
#[derive(Debug, Clone, PartialEq)]
pub struct WordSpan {
    /// UTF-8 byte start offset within [`Transcript::text`].
    pub byte_start: usize,
    /// UTF-8 byte end offset (exclusive) within [`Transcript::text`].
    pub byte_end: usize,
    /// Word start time in seconds from start of input PCM.
    pub start_s: f32,
    /// Word end time in seconds from start of input PCM.
    pub end_s: f32,
}

/// Result of transcribing an audio buffer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Transcript {
    pub text: String,
    /// Word-level timestamps, populated only when requested and supported by the model.
    pub words: Option<Vec<WordSpan>>,
}

/// Unified automatic speech recognition interface.
///
/// Implemented by [`crate::cohere2::Cohere2Model`] (both 450M nano and 2B) and
/// designed as the drop-in seam for `Phonon-2.5` / Parakeet TDT transducers.
pub trait AsrProvider: Send + Sync {
    /// Human-readable model identifier (e.g. `"cohere-transcribe-2.0-nano"`).
    fn model_name(&self) -> &str;

    /// Expected mono input sample rate in Hz (16_000 for Cohere2 and Parakeet).
    fn sample_rate(&self) -> u32;

    /// Supported ISO language codes, or empty if unrestricted/auto-only.
    fn supported_languages(&self) -> &[String];

    /// Whether this loaded checkpoint includes word-timestamp alignment heads.
    fn supports_word_timestamps(&self) -> bool;

    /// Transcribes mono `f32` PCM samples in `[-1.0, 1.0]`.
    fn transcribe(
        &self,
        pcm: &[f32],
        options: &AsrOptions,
        cancel: &CancelToken,
    ) -> Result<Transcript>;
}

/// Discrete state-machine output from a [`VadProvider`] segmenter.
#[derive(Debug, Clone, PartialEq)]
pub enum VadEvent {
    /// Speech onset detected at sample index `sample_offset`.
    SpeechStart {
        sample_offset: usize,
        probability: f32,
    },
    /// Speech offset detected covering `[start_sample, end_sample)`.
    SpeechEnd {
        start_sample: usize,
        end_sample: usize,
    },
}

/// Streaming voice activity detection interface.
///
/// Implemented by the pure-Rust [`crate::vad::SileroVad`] without ONNX Runtime.
pub trait VadProvider: Send {
    /// Expected mono input sample rate in Hz (16_000 for Silero VAD).
    fn sample_rate(&self) -> u32;

    /// Fixed frame window size in samples (512 for 16 kHz Silero v5).
    fn window_samples(&self) -> usize;

    /// Resets recurrent LSTM state and segmenter hysteresis counters.
    fn reset(&mut self);

    /// Evaluates one window of mono PCM samples and returns speech probability in `[0, 1]`.
    fn process_window(&mut self, samples: &[f32]) -> Result<f32>;

    /// Feeds arbitrary-length mono PCM chunks and emits speech start/end transitions.
    fn process_chunk(&mut self, samples: &[f32]) -> Result<Vec<VadEvent>>;

    /// Flushes any open speech segment at end-of-stream.
    fn flush(&mut self) -> Result<Vec<VadEvent>> {
        Ok(Vec::new())
    }
}

/// Options for streaming neural text-to-speech synthesis.
#[derive(Debug, Clone)]
pub struct TtsOptions {
    /// Voice identifier or speaker embedding key.
    pub voice: Option<String>,
    /// Optional ISO language code.
    pub language: Option<String>,
    /// Speaking rate multiplier (`1.0` = nominal).
    pub speed: f32,
}

impl Default for TtsOptions {
    fn default() -> Self {
        Self {
            voice: None,
            language: None,
            speed: 1.0,
        }
    }
}

/// A single streamed chunk of synthesized mono `f32` PCM audio.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioChunk {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub is_final: bool,
}

/// Future seam for pure-Rust neural TTS running on `cubecl`.
///
/// Implementations push incremental [`AudioChunk`] buffers into `on_chunk` and
/// stop promptly when `cancel` is triggered. Returning `Err(EngineError::Cancelled)`
/// cleanly aborts streaming without leaking device buffers.
pub trait SynthesisProvider: Send + Sync {
    /// Human-readable voice/model identifier.
    fn model_name(&self) -> &str;

    /// Output sample rate in Hz.
    fn sample_rate(&self) -> u32;

    /// Synthesizes `text` into streaming PCM chunks delivered to `on_chunk`.
    fn synthesize_streaming(
        &self,
        text: &str,
        options: &TtsOptions,
        cancel: &CancelToken,
        on_chunk: &mut dyn FnMut(AudioChunk) -> std::result::Result<(), EngineError>,
    ) -> Result<()>;
}
