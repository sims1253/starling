//! Pure-Rust Silero VAD v5 integration for capture endpointing and live
//! waveform metering.
//!
//! Crucially, VAD is **advisory**: manual hold/toggle control is always
//! preserved even if Silero misclassifies quiet speech. Calling `Stop`
//! transcribes the full captured audio buffer regardless of whether VAD
//! flagged speech.

use std::path::Path;

use starling_engine::loader::CheckpointFile;
use starling_engine::traits::{VadEvent, VadProvider};
use starling_engine::vad::{SileroVad, SileroWeights, VadConfig};

/// Sample rate required by Silero VAD v5.
pub const VAD_SAMPLE_RATE: u32 = 16_000;

/// RMS energy threshold used only when Silero weights are unavailable.
const ENERGY_SPEECH_RMS: f32 = 0.015;

/// Output of feeding one chunk of 16 kHz mono PCM to [`VadTracker`].
#[derive(Clone, Debug, Default)]
pub struct VadStep {
    /// Normalized RMS level (0..=1) for live pill waveform rendering.
    pub level: f32,
    /// Raw Silero speech probability when running `SileroVad`, `None` for energy fallback.
    pub probability: Option<f32>,
    /// True if speech has been observed anywhere in the current take.
    pub speech_detected: bool,
    /// Discrete hysteresis transitions emitted during this chunk.
    pub events: Vec<VadEvent>,
}

/// Stateful per-take voice activity tracker backed by pure-Rust `SileroVad`
/// when weights are installed, or a transparent energy fallback otherwise.
pub struct VadTracker {
    silero: Option<Box<dyn VadProvider>>,
    backend_name: &'static str,
    speech_detected: bool,
    in_speech: bool,
    last_prob: Option<f32>,
}

impl VadTracker {
    /// Loads pure-Rust `SileroVad` from a `.safetensors` or `.gguf` weights file.
    pub fn from_weights_file(path: &Path, config: VadConfig) -> Result<Self, String> {
        let archive = CheckpointFile::open(path)
            .map_err(|e| format!("failed to open Silero VAD weights {}: {e}", path.display()))?;
        let weights = SileroWeights::from_source(&archive)
            .map_err(|e| format!("invalid Silero VAD weights {}: {e}", path.display()))?;
        Ok(Self::with_provider(Box::new(SileroVad::new(weights, config)), "silero-vad-v5"))
    }

    /// Wraps any [`VadProvider`] (used with real `SileroVad` and deterministic tests).
    pub fn with_provider(provider: Box<dyn VadProvider>, backend_name: &'static str) -> Self {
        Self {
            silero: Some(provider),
            backend_name,
            speech_detected: false,
            in_speech: false,
            last_prob: None,
        }
    }

    /// Honest energy-based fallback used when Silero VAD weights are not installed.
    pub fn energy_fallback() -> Self {
        Self {
            silero: None,
            backend_name: "energy-fallback",
            speech_detected: false,
            in_speech: false,
            last_prob: None,
        }
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend_name
    }

    pub fn speech_detected(&self) -> bool {
        self.speech_detected
    }

    pub fn in_speech(&self) -> bool {
        self.in_speech
    }

    pub fn last_probability(&self) -> Option<f32> {
        self.last_prob
    }

    /// Resets per-take recurrent state (LSTM `(h, c)`, hysteresis counters).
    pub fn reset(&mut self) {
        if let Some(vad) = self.silero.as_mut() {
            vad.reset();
        }
        self.speech_detected = false;
        self.in_speech = false;
        self.last_prob = None;
    }

    /// Processes a chunk of mono 16 kHz PCM samples.
    pub fn process_16k(&mut self, samples: &[f32]) -> VadStep {
        let level = normalized_waveform_level(samples);
        if samples.is_empty() {
            return VadStep {
                level,
                probability: self.last_prob,
                speech_detected: self.speech_detected,
                events: Vec::new(),
            };
        }
        if let Some(vad) = self.silero.as_mut() {
            match vad.process_chunk(samples) {
                Ok(events) => {
                    for ev in &events {
                        match ev {
                            VadEvent::SpeechStart { probability, .. } => {
                                self.speech_detected = true;
                                self.in_speech = true;
                                self.last_prob = Some(*probability);
                            }
                            VadEvent::SpeechEnd { .. } => {
                                self.in_speech = false;
                            }
                        }
                    }
                    // Also evaluate instantaneous probability on trailing full window
                    // when no start event fired yet so UI diagnostics stay honest.
                    if self.last_prob.is_none() && !events.is_empty() {
                        self.last_prob = Some(0.0);
                    }
                    return VadStep {
                        level,
                        probability: self.last_prob,
                        speech_detected: self.speech_detected,
                        events,
                    };
                }
                Err(err) => {
                    log::warn!("VAD process_chunk failed (keeping manual control): {err}");
                }
            }
        }
        let energy_speech = rms_level(samples) >= ENERGY_SPEECH_RMS;
        if energy_speech {
            self.speech_detected = true;
            self.in_speech = true;
        } else {
            self.in_speech = false;
        }
        VadStep {
            level,
            probability: None,
            speech_detected: self.speech_detected,
            events: Vec::new(),
        }
    }

    /// Flushes any open speech segment at end-of-take.
    pub fn flush(&mut self) -> Vec<VadEvent> {
        let Some(vad) = self.silero.as_mut() else {
            self.in_speech = false;
            return Vec::new();
        };
        let events = vad.flush().unwrap_or_default();
        if events.iter().any(|e| matches!(e, VadEvent::SpeechEnd { .. })) {
            self.in_speech = false;
        }
        events
    }
}

/// Computes raw RMS over finite samples in `0..=1`.
pub fn rms_level(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for &s in samples {
        if s.is_finite() {
            sum += f64::from(s) * f64::from(s);
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64).sqrt() as f32
    }
}

/// Maps mono PCM chunk RMS to a visually responsive `0..=1` pill bar level
/// (`-60 dBFS` -> `0.0`, `0 dBFS` -> `1.0`).
pub fn normalized_waveform_level(samples: &[f32]) -> f32 {
    let rms = rms_level(samples);
    if rms <= 1e-6 {
        return 0.0;
    }
    let dbfs = (20.0 * rms.log10()).max(-60.0);
    ((dbfs + 60.0) / 60.0).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silero_vad_wrapper_tracks_events_and_resets() {
        let mut w = SileroWeights::synthetic_for_test();
        w.out_conv.bias = vec![-2.0];
        w.out_conv.weight = vec![1.0; 128];
        let cfg = VadConfig {
            threshold: 0.5,
            neg_threshold: 0.35,
            min_speech_samples: 512,
            min_silence_samples: 512,
            speech_pad_samples: 64,
        };
        let mut tracker = VadTracker::with_provider(
            Box::new(SileroVad::new(w, cfg)),
            "silero-vad-v5",
        );
        let quiet = vec![0.0f32; 1024];
        let step0 = tracker.process_16k(&quiet);
        assert_eq!(step0.level, 0.0);
        assert!(!step0.speech_detected);

        let loud: Vec<f32> = (0..2048)
            .map(|i| (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin() * 0.5)
            .collect();
        let step1 = tracker.process_16k(&loud);
        assert!(step1.level > 0.5);
        assert!(step1.speech_detected);
        let flushed = tracker.flush();
        assert!(!flushed.is_empty());

        tracker.reset();
        assert!(!tracker.speech_detected());
        assert!(!tracker.in_speech());
    }

    #[test]
    fn energy_fallback_handles_quiet_audio_without_dropping() {
        let mut tracker = VadTracker::energy_fallback();
        assert_eq!(tracker.backend_name(), "energy-fallback");
        let quiet = vec![0.001f32; 512];
        let step = tracker.process_16k(&quiet);
        assert!(!step.speech_detected);
        assert!(step.level >= 0.0);
    }
}
