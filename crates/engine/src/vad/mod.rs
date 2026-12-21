//! Pure-Rust Silero VAD v5 implementation (~240 LOC, zero ONNX Runtime).
//!
//! Architecture (16 kHz, 512-sample window with 64-sample lookback context):
//! - Right-reflection pad by 64 samples -> Conv1d STFT basis (`1 -> 258, k=256, s=128`)
//!   -> magnitude `sqrt(re^2 + im^2)` (`129` bins)
//! - 4-stage Conv1d encoder with ReLU: `129->128 (s=1)`, `128->64 (s=2)`,
//!   `64->64 (s=2)`, `64->128 (s=1)` (`k=3, p=1`)
//! - Single-layer LSTM cell (`in=128, hidden=128`, persistent `(h, c)`)
//! - ReLU -> linear projection (`128->1`) -> Sigmoid -> speech probability in `[0, 1]`
//!
//! **Weight convention:** `lstm_wi`, `lstm_wh`, and `lstm_b` use **PyTorch `LSTMCell`
//! gate ordering `(i, f, g, o)`** with pre-summed `bias = bias_ih + bias_hh` (`[4*H]`).
//! If exporting from upstream `silero_vad.onnx`, permute gates from ONNX `(i, o, f, c)`
//! to `(i, f, g, o)` and sum the two bias halves before saving.

use crate::backend::CpuSimdBackend;
use crate::loader::WeightSource;
use crate::traits::{VadEvent, VadProvider};
use crate::{EngineError, Result};

const SAMPLE_RATE: u32 = 16_000;
const WINDOW_SAMPLES: usize = 512;
const CONTEXT_SAMPLES: usize = 64;
const STFT_SIZE: usize = 256;
const STFT_HOP: usize = 128;
const STFT_BINS: usize = STFT_SIZE / 2 + 1; // 129
const LSTM_HIDDEN: usize = 128;
const STFT_FRAMES: usize =
    (CONTEXT_SAMPLES + WINDOW_SAMPLES + CONTEXT_SAMPLES - STFT_SIZE) / STFT_HOP + 1; // 4

/// Conv1d layer stored in `[out_c, in_c, k]` layout.
#[derive(Debug, Clone)]
pub struct Conv1dWeights {
    pub in_c: usize,
    pub out_c: usize,
    pub kernel: usize,
    pub stride: usize,
    pub padding: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Conv1dWeights {
    fn validate(&self, name: &str) -> Result<()> {
        let exp_w = self.out_c * self.in_c * self.kernel;
        if self.weight.len() != exp_w {
            return Err(EngineError::ShapeMismatch {
                name: format!("{name}.weight"),
                expected: vec![self.out_c, self.in_c, self.kernel],
                actual: vec![self.weight.len()],
            });
        }
        if self.bias.len() != self.out_c {
            return Err(EngineError::ShapeMismatch {
                name: format!("{name}.bias"),
                expected: vec![self.out_c],
                actual: vec![self.bias.len()],
            });
        }
        Ok(())
    }
}

/// Complete learned parameter set for Silero VAD v5.
///
/// LSTM weights/bias must follow **PyTorch `(i, f, g, o)`** gate order with combined
/// `bias = bias_ih + bias_hh` of length `4 * 128 = 512`.
#[derive(Debug, Clone)]
pub struct SileroWeights {
    /// Forward STFT basis `[258, 1, 256]` (first 129 real, last 129 imag).
    pub stft_basis: Vec<f32>,
    pub conv_enc: [Conv1dWeights; 4],
    /// LSTM input-to-hidden `[4*H, H]`, hidden-to-hidden `[4*H, H]`, and combined bias `[4*H]`.
    pub lstm_wi: Vec<f32>,
    pub lstm_wh: Vec<f32>,
    pub lstm_b: Vec<f32>,
    pub out_conv: Conv1dWeights,
}

impl SileroWeights {
    /// Validates all tensor dimensions before constructing [`SileroVad`].
    pub fn validate(&self) -> Result<()> {
        let exp_stft = STFT_BINS * 2 * STFT_SIZE;
        if self.stft_basis.len() != exp_stft {
            return Err(EngineError::ShapeMismatch {
                name: "stft.basis".into(),
                expected: vec![STFT_BINS * 2, 1, STFT_SIZE],
                actual: vec![self.stft_basis.len()],
            });
        }
        let specs = [
            ("encoder.0", 129, 128, 3),
            ("encoder.1", 128, 64, 3),
            ("encoder.2", 64, 64, 3),
            ("encoder.3", 64, 128, 3),
        ];
        for (c, (name, in_c, out_c, k)) in self.conv_enc.iter().zip(specs) {
            if c.in_c != in_c || c.out_c != out_c || c.kernel != k {
                return Err(EngineError::Format(format!("invalid {name} conv geometry")));
            }
            c.validate(name)?;
        }
        let exp_lstm_w = 4 * LSTM_HIDDEN * LSTM_HIDDEN;
        let exp_lstm_b = 4 * LSTM_HIDDEN;
        if self.lstm_wi.len() != exp_lstm_w || self.lstm_wh.len() != exp_lstm_w {
            return Err(EngineError::ShapeMismatch {
                name: "lstm.weight".into(),
                expected: vec![4 * LSTM_HIDDEN, LSTM_HIDDEN],
                actual: vec![self.lstm_wi.len()],
            });
        }
        if self.lstm_b.len() != exp_lstm_b {
            return Err(EngineError::ShapeMismatch {
                name: "lstm.bias".into(),
                expected: vec![exp_lstm_b],
                actual: vec![self.lstm_b.len()],
            });
        }
        self.out_conv.validate("decoder.out")?;
        if self.out_conv.in_c != LSTM_HIDDEN || self.out_conv.out_c != 1 {
            return Err(EngineError::Format("decoder.out must be 128->1".into()));
        }
        Ok(())
    }

    /// Loads and validates Silero VAD v5 weights from a Safetensors or GGUF archive.
    pub fn from_source(src: &dyn WeightSource) -> Result<Self> {
        let f = |name: &str| -> Result<Vec<f32>> { src.get_tensor_view(name)?.to_f32_vec() };
        let conv = |p: &str, in_c, out_c, kernel, stride, padding| -> Result<Conv1dWeights> {
            Ok(Conv1dWeights {
                in_c,
                out_c,
                kernel,
                stride,
                padding,
                weight: f(&format!("{p}.weight"))?,
                bias: f(&format!("{p}.bias"))?,
            })
        };
        let w = Self {
            stft_basis: f("stft.basis")?,
            conv_enc: [
                conv("encoder.0", 129, 128, 3, 1, 1)?,
                conv("encoder.1", 128, 64, 3, 2, 1)?,
                conv("encoder.2", 64, 64, 3, 2, 1)?,
                conv("encoder.3", 64, 128, 3, 1, 1)?,
            ],
            lstm_wi: f("lstm.weight_ih")?,
            lstm_wh: f("lstm.weight_hh")?,
            lstm_b: f("lstm.bias")?,
            out_conv: conv("decoder.out", 128, 1, 1, 1, 0)?,
        };
        w.validate()?;
        Ok(w)
    }

    /// Creates zero-mean deterministic weights for structural unit tests (DFT basis
    /// is exact Hann-windowed cosine/sine pairs).
    pub fn synthetic_for_test() -> Self {
        use std::f64::consts::PI;
        let mut stft_basis = vec![0.0f32; STFT_BINS * 2 * STFT_SIZE];
        for b in 0..STFT_BINS {
            for k in 0..STFT_SIZE {
                let win = 0.5 * (1.0 - (2.0 * PI * k as f64 / (STFT_SIZE - 1) as f64).cos());
                let ang = 2.0 * PI * (b as f64) * (k as f64) / (STFT_SIZE as f64);
                stft_basis[b * STFT_SIZE + k] = (win * ang.cos()) as f32;
                stft_basis[(STFT_BINS + b) * STFT_SIZE + k] = (-win * ang.sin()) as f32;
            }
        }
        let mk_conv = |in_c: usize, out_c: usize, k: usize, s: usize, p: usize| Conv1dWeights {
            in_c,
            out_c,
            kernel: k,
            stride: s,
            padding: p,
            weight: vec![0.01f32; out_c * in_c * k],
            bias: vec![0.0f32; out_c],
        };
        Self {
            stft_basis,
            conv_enc: [
                mk_conv(129, 128, 3, 1, 1),
                mk_conv(128, 64, 3, 2, 1),
                mk_conv(64, 64, 3, 2, 1),
                mk_conv(64, 128, 3, 1, 1),
            ],
            lstm_wi: vec![0.01f32; 4 * LSTM_HIDDEN * LSTM_HIDDEN],
            lstm_wh: vec![0.005f32; 4 * LSTM_HIDDEN * LSTM_HIDDEN],
            lstm_b: vec![0.0f32; 4 * LSTM_HIDDEN],
            out_conv: Conv1dWeights {
                in_c: 128,
                out_c: 1,
                kernel: 1,
                stride: 1,
                padding: 0,
                weight: vec![0.05f32; 128],
                bias: vec![-0.5f32],
            },
        }
    }
}

/// Hysteresis configuration for speech start/end segmentation.
#[derive(Debug, Clone)]
pub struct VadConfig {
    pub threshold: f32,
    pub neg_threshold: f32,
    pub min_speech_samples: usize,
    pub min_silence_samples: usize,
    pub speech_pad_samples: usize,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            neg_threshold: 0.35,
            min_speech_samples: 16_000 / 4,  // 250 ms
            min_silence_samples: 16_000 / 2, // 500 ms
            speech_pad_samples: 16_000 / 33, // ~30 ms
        }
    }
}

/// Pure-Rust stateful Silero VAD v5 engine implementing [`VadProvider`].
///
/// Reuses ping-pong scratch buffers across windows (zero heap allocations per window).
pub struct SileroVad {
    weights: SileroWeights,
    config: VadConfig,
    cpu: CpuSimdBackend,
    context: [f32; CONTEXT_SAMPLES],
    h: [f32; LSTM_HIDDEN],
    c: [f32; LSTM_HIDDEN],
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    remainder: Vec<f32>,
    sample_cursor: usize,
    in_speech: bool,
    pending_start: Option<usize>,
    pending_prob: f32,
    speech_start: usize,
    speech_run: usize,
    silence_run: usize,
}

impl SileroVad {
    pub fn new(weights: SileroWeights, config: VadConfig) -> Self {
        Self {
            weights,
            config,
            cpu: CpuSimdBackend::new(),
            context: [0.0; CONTEXT_SAMPLES],
            h: [0.0; LSTM_HIDDEN],
            c: [0.0; LSTM_HIDDEN],
            buf_a: vec![0.0; 129 * STFT_FRAMES],
            buf_b: vec![0.0; 128 * STFT_FRAMES],
            remainder: Vec::with_capacity(WINDOW_SAMPLES),
            sample_cursor: 0,
            in_speech: false,
            pending_start: None,
            pending_prob: 0.0,
            speech_start: 0,
            speech_run: 0,
            silence_run: 0,
        }
    }

    #[inline]
    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn conv1d_relu_into(
        cpu: &CpuSimdBackend,
        x: &[f32],
        t_in: usize,
        w: &Conv1dWeights,
        out: &mut [f32],
    ) -> usize {
        let t_out = (t_in + 2 * w.padding - w.kernel) / w.stride + 1;
        let col_len = w.in_c * w.kernel;
        // Stack im2col buffer for standard Silero VAD layers (max 129 * 3 = 387).
        let mut stack_col = [0.0f32; 512];
        let mut heap_col = Vec::new();
        let col = if col_len <= stack_col.len() {
            &mut stack_col[..col_len]
        } else {
            heap_col.resize(col_len, 0.0);
            &mut heap_col[..]
        };
        for t in 0..t_out {
            let base_in = (t * w.stride) as isize - w.padding as isize;
            for ic in 0..w.in_c {
                let xr = &x[ic * t_in..];
                let dst = &mut col[ic * w.kernel..(ic + 1) * w.kernel];
                for k in 0..w.kernel {
                    let ti = base_in + k as isize;
                    dst[k] = if ti >= 0 && (ti as usize) < t_in {
                        xr[ti as usize]
                    } else {
                        0.0
                    };
                }
            }
            for oc in 0..w.out_c {
                let wr = &w.weight[oc * col_len..(oc + 1) * col_len];
                let acc = w.bias[oc] + cpu.dot_f32(col, wr);
                out[oc * t_out + t] = acc.max(0.0);
            }
        }
        t_out
    }

    fn stft_mag_into(
        cpu: &CpuSimdBackend,
        stft_basis: &[f32],
        padded: &[f32],
        out: &mut [f32],
    ) -> usize {
        let frames = (padded.len() - STFT_SIZE) / STFT_HOP + 1;
        for f in 0..frames {
            let win = &padded[f * STFT_HOP..f * STFT_HOP + STFT_SIZE];
            for b in 0..STFT_BINS {
                let re_w = &stft_basis[b * STFT_SIZE..(b + 1) * STFT_SIZE];
                let im_w =
                    &stft_basis[(STFT_BINS + b) * STFT_SIZE..(STFT_BINS + b + 1) * STFT_SIZE];
                let (re, im) = cpu.dot_f32_dual(win, re_w, im_w);
                out[b * frames + f] = (re * re + im * im).sqrt();
            }
        }
        frames
    }

    fn lstm_step(&mut self, x: &[f32]) {
        let mut gates = [0.0f32; 4 * LSTM_HIDDEN];
        for g in 0..4 * LSTM_HIDDEN {
            let wi_row = &self.weights.lstm_wi[g * LSTM_HIDDEN..(g + 1) * LSTM_HIDDEN];
            let wh_row = &self.weights.lstm_wh[g * LSTM_HIDDEN..(g + 1) * LSTM_HIDDEN];
            gates[g] =
                self.weights.lstm_b[g] + self.cpu.dot_f32_pair_sum(wi_row, x, wh_row, &self.h);
        }
        for i in 0..LSTM_HIDDEN {
            let ing = Self::sigmoid(gates[i]);
            let fg = Self::sigmoid(gates[LSTM_HIDDEN + i]);
            let cg = gates[2 * LSTM_HIDDEN + i].tanh();
            let og = Self::sigmoid(gates[3 * LSTM_HIDDEN + i]);
            self.c[i] = fg * self.c[i] + ing * cg;
            self.h[i] = og * self.c[i].tanh();
        }
    }

    fn step_segmenter(
        &mut self,
        win_start: usize,
        win_end: usize,
        prob: f32,
        events: &mut Vec<VadEvent>,
    ) {
        if !self.in_speech {
            if prob >= self.config.threshold {
                if self.pending_start.is_none() {
                    self.pending_start = Some(win_start);
                    self.pending_prob = prob;
                    self.speech_run = 0;
                }
                self.speech_run += WINDOW_SAMPLES;
                if self.speech_run >= self.config.min_speech_samples {
                    let raw_start = self.pending_start.unwrap_or(win_start);
                    self.speech_start = raw_start.saturating_sub(self.config.speech_pad_samples);
                    self.in_speech = true;
                    self.silence_run = 0;
                    self.pending_start = None;
                    events.push(VadEvent::SpeechStart {
                        sample_offset: self.speech_start,
                        probability: self.pending_prob.max(prob),
                    });
                }
            } else {
                self.pending_start = None;
                self.speech_run = 0;
            }
        } else if prob < self.config.neg_threshold {
            self.silence_run += WINDOW_SAMPLES;
            if self.silence_run >= self.config.min_silence_samples {
                let raw_end = win_end.saturating_sub(self.silence_run);
                let end = raw_end
                    .saturating_add(self.config.speech_pad_samples)
                    .min(win_end);
                events.push(VadEvent::SpeechEnd {
                    start_sample: self.speech_start,
                    end_sample: end.max(self.speech_start),
                });
                self.in_speech = false;
                self.silence_run = 0;
                self.speech_run = 0;
            }
        } else {
            self.silence_run = 0;
        }
    }
}

impl VadProvider for SileroVad {
    fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    fn window_samples(&self) -> usize {
        WINDOW_SAMPLES
    }

    fn reset(&mut self) {
        self.context = [0.0; CONTEXT_SAMPLES];
        self.h = [0.0; LSTM_HIDDEN];
        self.c = [0.0; LSTM_HIDDEN];
        self.remainder.clear();
        self.sample_cursor = 0;
        self.in_speech = false;
        self.pending_start = None;
        self.pending_prob = 0.0;
        self.speech_start = 0;
        self.speech_run = 0;
        self.silence_run = 0;
    }

    fn process_window(&mut self, samples: &[f32]) -> Result<f32> {
        if samples.len() != WINDOW_SAMPLES {
            return Err(EngineError::InvalidInput(format!(
                "SileroVad expects {WINDOW_SAMPLES} samples, got {}",
                samples.len()
            )));
        }
        let mut padded = [0.0f32; CONTEXT_SAMPLES + WINDOW_SAMPLES + CONTEXT_SAMPLES];
        padded[..CONTEXT_SAMPLES].copy_from_slice(&self.context);
        padded[CONTEXT_SAMPLES..CONTEXT_SAMPLES + WINDOW_SAMPLES].copy_from_slice(samples);
        for i in 0..CONTEXT_SAMPLES {
            padded[CONTEXT_SAMPLES + WINDOW_SAMPLES + i] = samples[WINDOW_SAMPLES - 2 - i];
        }
        self.context
            .copy_from_slice(&samples[WINDOW_SAMPLES - CONTEXT_SAMPLES..]);

        let mut t = Self::stft_mag_into(
            &self.cpu,
            &self.weights.stft_basis,
            &padded,
            &mut self.buf_a,
        );
        t = Self::conv1d_relu_into(
            &self.cpu,
            &self.buf_a,
            t,
            &self.weights.conv_enc[0],
            &mut self.buf_b,
        );
        t = Self::conv1d_relu_into(
            &self.cpu,
            &self.buf_b,
            t,
            &self.weights.conv_enc[1],
            &mut self.buf_a,
        );
        t = Self::conv1d_relu_into(
            &self.cpu,
            &self.buf_a,
            t,
            &self.weights.conv_enc[2],
            &mut self.buf_b,
        );
        t = Self::conv1d_relu_into(
            &self.cpu,
            &self.buf_b,
            t,
            &self.weights.conv_enc[3],
            &mut self.buf_a,
        );

        let mut frame = [0.0f32; LSTM_HIDDEN];
        for fi in 0..t {
            for c in 0..LSTM_HIDDEN {
                frame[c] = self.buf_a[c * t + fi];
            }
            self.lstm_step(&frame);
        }

        let mut logit = self.weights.out_conv.bias[0];
        for i in 0..LSTM_HIDDEN {
            logit += self.h[i].max(0.0) * self.weights.out_conv.weight[i];
        }
        Ok(Self::sigmoid(logit))
    }

    fn process_chunk(&mut self, samples: &[f32]) -> Result<Vec<VadEvent>> {
        let mut events = Vec::new();
        let mut slice = samples;

        if !self.remainder.is_empty() {
            let need = WINDOW_SAMPLES - self.remainder.len();
            if slice.len() < need {
                self.remainder.extend_from_slice(slice);
                return Ok(events);
            }
            self.remainder.extend_from_slice(&slice[..need]);
            slice = &slice[need..];
            let mut win = [0.0f32; WINDOW_SAMPLES];
            win.copy_from_slice(&self.remainder);
            self.remainder.clear();
            let prob = self.process_window(&win)?;
            let win_start = self.sample_cursor;
            let win_end = win_start + WINDOW_SAMPLES;
            self.sample_cursor = win_end;
            self.step_segmenter(win_start, win_end, prob, &mut events);
        }

        let mut chunks = slice.chunks_exact(WINDOW_SAMPLES);
        for win in &mut chunks {
            let prob = self.process_window(win)?;
            let win_start = self.sample_cursor;
            let win_end = win_start + WINDOW_SAMPLES;
            self.sample_cursor = win_end;
            self.step_segmenter(win_start, win_end, prob, &mut events);
        }
        self.remainder.extend_from_slice(chunks.remainder());
        Ok(events)
    }

    fn flush(&mut self) -> Result<Vec<VadEvent>> {
        let mut events = Vec::new();
        if self.in_speech {
            let raw_end = self.sample_cursor.saturating_sub(self.silence_run);
            let end = raw_end
                .saturating_add(self.config.speech_pad_samples)
                .min(self.sample_cursor);
            events.push(VadEvent::SpeechEnd {
                start_sample: self.speech_start,
                end_sample: end.max(self.speech_start),
            });
            self.in_speech = false;
            self.silence_run = 0;
            self.speech_run = 0;
        }
        self.pending_start = None;
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segmenter_rejects_short_burst_and_trims_trailing_silence() {
        let mut vad = SileroVad::new(
            SileroWeights::synthetic_for_test(),
            VadConfig {
                threshold: 0.5,
                neg_threshold: 0.35,
                min_speech_samples: 1024,
                min_silence_samples: 1024,
                speech_pad_samples: 128,
            },
        );
        let mut evs = Vec::new();
        vad.step_segmenter(0, 512, 0.9, &mut evs);
        vad.step_segmenter(512, 1024, 0.1, &mut evs);
        vad.step_segmenter(1024, 1536, 0.1, &mut evs);
        assert!(evs.is_empty());

        for (s, e, p) in [
            (1536, 2048, 0.8),
            (2048, 2560, 0.8),
            (2560, 3072, 0.8),
            (3072, 3584, 0.1),
            (3584, 4096, 0.1),
        ] {
            vad.step_segmenter(s, e, p, &mut evs);
        }
        assert_eq!(
            evs,
            vec![
                VadEvent::SpeechStart {
                    sample_offset: 1536 - 128,
                    probability: 0.8,
                },
                VadEvent::SpeechEnd {
                    start_sample: 1536 - 128,
                    end_sample: 3072 + 128,
                },
            ]
        );
    }
}
