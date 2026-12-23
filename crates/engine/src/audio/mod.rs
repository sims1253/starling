//! Cohere Transcribe 2 mel spectrogram frontend + energy-based long-audio chunker.
//!
//! Mirrors `cpp/cohere2/mel.cpp` and `CohereAsrFeatureExtractor`:
//! - Preemphasis `0.97` (`x[0]` unchanged, `x[t] = x[t] - 0.97 * x[t-1]`)
//! - Center constant-zero pad (`n_fft / 2` each side)
//! - Non-periodic Hann window (`win_length = 400`), center-padded to `n_fft = 512`
//! - Radix-2 FFT -> power spectrum `|X|^2`
//! - Slaney mel filterbank (`128 x 257`) -> `log(mel + 2^-24)`
//! - Per-feature CMVN over `valid_frames = S / hop` with `ddof = 1`, `eps = 1e-5`;
//!   frames `>= valid_frames` zeroed.

pub mod fft;

use crate::audio::fft::{C64, FftPlan};
use std::f64::consts::PI;

const NORM_EPS: f64 = 1e-5;

/// Audio frontend hyperparameters (loaded from GGUF or HF `processor_config.json`).
#[derive(Debug, Clone)]
pub struct FrontendConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub preemphasis: f32,
    pub log_zero_guard: f32,
    pub dither: f32,
    pub max_audio_clip_s: f32,
    pub overlap_chunk_second: f32,
    pub min_energy_window_samples: usize,
}

impl Default for FrontendConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            n_mels: 128,
            preemphasis: 0.97,
            log_zero_guard: 5.960_464_5e-8, // 2^-24
            dither: 0.0,
            max_audio_clip_s: 35.0,
            overlap_chunk_second: 5.0,
            min_energy_window_samples: 1600,
        }
    }
}

/// Time-major `[n_frames, n_mels]` log-mel spectrogram.
#[derive(Debug, Clone)]
pub struct MelFeatures {
    pub data: Vec<f32>,
    pub n_frames: usize,
    pub valid_frames: usize,
    pub n_mels: usize,
}

/// Precomputed mel filterbank, padded Hann window, band bounds, and FFT plan.
#[derive(Debug, Clone)]
pub struct MelFrontend {
    pub config: FrontendConfig,
    /// `[n_mels * n_bins]` row-major Slaney mel filterbank.
    pub mel_filters: Vec<f32>,
    /// `[n_fft]` center-padded Hann window.
    pub mel_window: Vec<f32>,
    /// Non-zero `[first, end)` frequency-bin support per mel band.
    bands: Vec<(usize, usize)>,
    fft: FftPlan,
}

impl MelFrontend {
    /// Constructs a frontend from pre-loaded filterbank `[n_mels, n_bins]` and raw
    /// window `[win_length]` (as stored in Starling GGUFs).
    pub fn from_tensors(
        config: FrontendConfig,
        mel_filters: Vec<f32>,
        win_raw: &[f32],
    ) -> crate::Result<Self> {
        if config.n_fft == 0 || !config.n_fft.is_power_of_two() {
            return Err(crate::EngineError::InvalidInput(format!(
                "n_fft must be a power of two, got {}",
                config.n_fft
            )));
        }
        if config.hop_length == 0 {
            return Err(crate::EngineError::InvalidInput(
                "hop_length must be > 0".into(),
            ));
        }
        if config.win_length == 0 || config.win_length > config.n_fft {
            return Err(crate::EngineError::InvalidInput(format!(
                "win_length ({}) must be in 1..=n_fft ({})",
                config.win_length, config.n_fft
            )));
        }
        let n_bins = config.n_fft / 2 + 1;
        if mel_filters.len() != config.n_mels * n_bins {
            return Err(crate::EngineError::ShapeMismatch {
                name: "audio.mel_filters".into(),
                expected: vec![config.n_mels, n_bins],
                actual: vec![mel_filters.len()],
            });
        }
        if win_raw.len() != config.win_length {
            return Err(crate::EngineError::ShapeMismatch {
                name: "audio.mel_window".into(),
                expected: vec![config.win_length],
                actual: vec![win_raw.len()],
            });
        }

        let mut mel_window = vec![0.0f32; config.n_fft];
        let pad_off = (config.n_fft - config.win_length) / 2;
        mel_window[pad_off..pad_off + config.win_length].copy_from_slice(win_raw);

        let bands = compute_bands(&mel_filters, config.n_mels, n_bins);
        let fft = FftPlan::new(config.n_fft);
        Ok(Self {
            config,
            mel_filters,
            mel_window,
            bands,
            fft,
        })
    }

    /// Constructs a frontend directly from `FrontendConfig`, computing the exact
    /// Slaney mel filterbank and non-periodic Hann window in pure Rust.
    pub fn from_config(config: FrontendConfig) -> crate::Result<Self> {
        let n_bins = config.n_fft / 2 + 1;
        let mel_filters = build_slaney_mel_filterbank(
            n_bins,
            config.n_mels,
            0.0,
            config.sample_rate as f64 / 2.0,
            config.sample_rate as f64,
        );
        let win_raw = build_hann_window(config.win_length, false);
        Self::from_tensors(config, mel_filters, &win_raw)
    }

    /// Computes normalized log-mel features matching `cpp/cohere2/mel.cpp`.
    pub fn compute(&self, pcm: &[f32]) -> MelFeatures {
        let fe = &self.config;
        let s = pcm.len();
        let n_fft = fe.n_fft;
        let hop = fe.hop_length;
        let n_mels = fe.n_mels;
        let n_bins = n_fft / 2 + 1;
        let preemph = fe.preemphasis as f64;
        let log_guard = fe.log_zero_guard as f64;

        let pad = n_fft / 2;
        let mut padded = vec![0.0f64; s + n_fft];
        if s > 0 {
            padded[pad] = pcm[0] as f64;
            for t in 1..s {
                padded[pad + t] = pcm[t] as f64 - preemph * pcm[t - 1] as f64;
            }
        }

        let valid_len = s / hop;
        let t_total = 1 + valid_len;
        let valid_frames = valid_len.min(t_total);
        let mut out = vec![0.0f32; t_total * n_mels];

        // Parallel frame FFT + sparse mel filterbank (bit-exact to sequential order).
        // Each frame writes `n_mels` contiguous f64 values; CMVN reduces per mel band.
        use rayon::prelude::*;
        let mut frame_mels = vec![0.0f64; valid_len * n_mels];
        const FRAME_CHUNK: usize = 32;
        frame_mels
            .par_chunks_mut(FRAME_CHUNK * n_mels)
            .enumerate()
            .for_each(|(ci, dst_chunk)| {
                let mut fft_buf = vec![C64::default(); n_fft];
                let mut power = vec![0.0f64; n_bins];
                let t_base = ci * FRAME_CHUNK;
                for (lt, dst_row) in dst_chunk.chunks_exact_mut(n_mels).enumerate() {
                    let off = (t_base + lt) * hop;
                    for k in 0..n_fft {
                        // Match mel.cpp rounding of windowed sample through f32 before rfft.
                        let w = (padded[off + k] * self.mel_window[k] as f64) as f32;
                        fft_buf[k] = C64::new(w as f64, 0.0);
                    }
                    self.fft.forward(&mut fft_buf);
                    for b in 0..n_bins {
                        let c = fft_buf[b];
                        let mag = (c.re * c.re + c.im * c.im).sqrt();
                        power[b] = mag * mag;
                    }
                    for (m, dst) in dst_row.iter_mut().enumerate() {
                        let fb_row = &self.mel_filters[m * n_bins..(m + 1) * n_bins];
                        let (first, end) = self.bands[m];
                        let mut acc = 0.0f64;
                        for b in first..end {
                            acc += fb_row[b] as f64 * power[b];
                        }
                        *dst = (acc + log_guard).ln();
                    }
                }
            });

        if valid_frames > 1 {
            let n_f = valid_frames as f64;
            let nm1 = (valid_frames - 1) as f64;
            // Compute per-band (mean, inv_std) in parallel, preserving exact sequential t-order sum.
            let stats: Vec<(f64, f64)> = (0..n_mels)
                .into_par_iter()
                .map(|m| {
                    let mut sum = 0.0f64;
                    for t in 0..valid_frames {
                        sum += frame_mels[t * n_mels + m];
                    }
                    let mean = sum / n_f;
                    let mut var_sum = 0.0f64;
                    for t in 0..valid_frames {
                        let d = frame_mels[t * n_mels + m] - mean;
                        var_sum += d * d;
                    }
                    let std_val = (var_sum / nm1).sqrt();
                    (mean, 1.0 / (std_val + NORM_EPS))
                })
                .collect();
            out[..valid_frames * n_mels]
                .par_chunks_exact_mut(n_mels)
                .zip(frame_mels[..valid_frames * n_mels].par_chunks_exact(n_mels))
                .for_each(|(dst_row, src_row)| {
                    for m in 0..n_mels {
                        let (mean, inv) = stats[m];
                        dst_row[m] = ((src_row[m] - mean) * inv) as f32;
                    }
                });
        }

        MelFeatures {
            data: out,
            n_frames: t_total,
            valid_frames,
            n_mels,
        }
    }
}

fn compute_bands(mel_filters: &[f32], n_mels: usize, n_bins: usize) -> Vec<(usize, usize)> {
    let mut bands = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let row = &mel_filters[m * n_bins..(m + 1) * n_bins];
        let mut first = 0;
        let mut end = n_bins;
        while first < end && row[first] == 0.0 {
            first += 1;
        }
        while end > first && row[end - 1] == 0.0 {
            end -= 1;
        }
        bands.push((first, end));
    }
    bands
}

/// Builds a Hann window matching `torch.hann_window(win_length, periodic=periodic)`.
pub fn build_hann_window(win_length: usize, periodic: bool) -> Vec<f32> {
    if win_length <= 1 {
        return vec![1.0; win_length];
    }
    let denom = if periodic {
        win_length as f64
    } else {
        (win_length - 1) as f64
    };
    (0..win_length)
        .map(|i| (0.5 * (1.0 - (2.0 * PI * i as f64 / denom).cos())) as f32)
        .collect()
}

#[inline]
fn hz_to_mel_slaney(freq: f64) -> f64 {
    let min_log_hertz = 1000.0;
    let min_log_mel = 15.0;
    let logstep = 27.0 / (6.4f64).ln();
    if freq >= min_log_hertz {
        min_log_mel + (freq / min_log_hertz).ln() * logstep
    } else {
        freq / (200.0 / 3.0)
    }
}

#[inline]
fn mel_to_hz_slaney(mel: f64) -> f64 {
    let min_log_hertz = 1000.0;
    let min_log_mel = 15.0;
    let logstep = (6.4f64).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hertz * (logstep * (mel - min_log_mel)).exp()
    } else {
        mel * (200.0 / 3.0)
    }
}

/// Computes row-major `[n_mels, n_bins]` Slaney-normalized mel filterbank matching
/// `transformers.audio_utils.mel_filter_bank(..., norm="slaney", mel_scale="slaney").T`.
pub fn build_slaney_mel_filterbank(
    n_bins: usize,
    n_mels: usize,
    min_freq: f64,
    max_freq: f64,
    sample_rate: f64,
) -> Vec<f32> {
    let fft_freqs: Vec<f64> = (0..n_bins)
        .map(|i| i as f64 * (sample_rate / 2.0) / ((n_bins - 1) as f64))
        .collect();
    let mel_min = hz_to_mel_slaney(min_freq);
    let mel_max = hz_to_mel_slaney(max_freq);
    let mel_pts: Vec<f64> = (0..n_mels + 2)
        .map(|i| {
            mel_to_hz_slaney(mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64))
        })
        .collect();

    let mut fb = vec![0.0f32; n_mels * n_bins];
    for m in 0..n_mels {
        let lower = mel_pts[m];
        let center = mel_pts[m + 1];
        let upper = mel_pts[m + 2];
        let denom_up = center - lower;
        let denom_dn = upper - center;
        let enorm = 2.0 / (upper - lower);
        for b in 0..n_bins {
            let f = fft_freqs[b];
            let down = (f - lower) / denom_up;
            let up = (upper - f) / denom_dn;
            let w = down.min(up).max(0.0) * enorm;
            fb[m * n_bins + b] = w as f32;
        }
    }
    fb
}

fn find_split_point_energy(
    pcm: &[f32],
    start_idx: usize,
    end_idx: usize,
    win_samples: usize,
) -> usize {
    let seg_len = end_idx - start_idx;
    if seg_len <= win_samples {
        return (start_idx + end_idx) / 2;
    }
    let mut min_energy = f64::INFINITY;
    let mut quietest = start_idx;
    let upper = seg_len - win_samples;
    let mut i = 0;
    while i <= upper {
        let mut sum_sq = 0.0f64;
        for j in 0..win_samples {
            let v = pcm[start_idx + i + j] as f64;
            sum_sq += v * v;
        }
        let energy = (sum_sq / win_samples as f64).sqrt();
        if energy < min_energy {
            min_energy = energy;
            quietest = start_idx + i;
        }
        i += win_samples;
    }
    quietest
}

/// Splits PCM longer than `max_audio_clip_s - overlap_chunk_second` at quietest
/// energy windows, returning `(start_sample, end_sample)` spans (mirrors `mel.cpp`).
pub fn split_audio_chunks_energy(pcm: &[f32], fe: &FrontendConfig) -> Vec<(usize, usize)> {
    let n_samples = pcm.len();
    let fast_thresh_s = (fe.max_audio_clip_s as f64 - fe.overlap_chunk_second as f64).max(0.0);
    let duration_s = n_samples as f64 / fe.sample_rate as f64;
    if duration_s <= fast_thresh_s {
        return vec![(0, n_samples)];
    }
    let chunk_size = ((fe.max_audio_clip_s as f64 * fe.sample_rate as f64).round() as usize).max(1);
    let boundary_ctx =
        ((fe.overlap_chunk_second as f64 * fe.sample_rate as f64).round() as usize).max(1);
    let win_samples = fe.min_energy_window_samples.max(1);

    if n_samples <= chunk_size {
        return vec![(0, n_samples)];
    }

    let mut chunks = Vec::new();
    let mut idx = 0;
    while idx < n_samples {
        if idx + chunk_size >= n_samples {
            chunks.push((idx, n_samples));
            break;
        }
        let search_start = (idx + chunk_size).saturating_sub(boundary_ctx).max(idx);
        let search_end = (idx + chunk_size).min(n_samples);
        let split = if search_end <= search_start {
            idx + chunk_size
        } else {
            find_split_point_energy(pcm, search_start, search_end, win_samples)
        }
        .max(idx + 1)
        .min(n_samples);
        chunks.push((idx, split));
        idx = split;
    }
    chunks
}
