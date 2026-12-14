// mel.cpp — Cohere Transcribe 2 mel frontend + energy-based long-audio chunker.
//
// Mirrors CohereAsrFeatureExtractor:
//   - Preemphasis 0.97 (x[0] unchanged, x[t] = x[t] - 0.97 * x[t-1])
//   - Center constant-zero pad (n_fft / 2 each side)
//   - Hann window (win_length=400, periodic=False) center-padded to n_fft=512
//   - Radix-2 FFT -> power spectrum |X|^2
//   - Slaney mel filterbank (128 x 257) -> log(mel + 2^-24)
//   - Per-feature CMVN over valid_frames = S / hop with ddof=1, eps=1e-5;
//     frames >= valid_frames zeroed.
#include "mel.hpp"

#include "parakeet/fft.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace starling::ggml::cohere2 {

namespace {

static constexpr float kNormEps = 1e-5f;

size_t find_split_point_energy(const float* pcm, size_t start_idx, size_t end_idx,
                               size_t win_samples) {
    const size_t seg_len = end_idx - start_idx;
    if (seg_len <= win_samples) return (start_idx + end_idx) / 2;

    double min_energy = std::numeric_limits<double>::infinity();
    size_t quietest = start_idx;
    const size_t upper = seg_len - win_samples;
    for (size_t i = 0; i < upper; i += win_samples) {
        double sum_sq = 0.0;
        for (size_t j = 0; j < win_samples; ++j) {
            double v = pcm[start_idx + i + j];
            sum_sq += v * v;
        }
        double energy = std::sqrt(sum_sq / (double)win_samples);
        if (energy < min_energy) {
            min_energy = energy;
            quietest = start_idx + i;
        }
    }
    return quietest;
}

}  // namespace

std::vector<std::pair<size_t, size_t>> split_audio_chunks_energy(
    const float* pcm, size_t n_samples, const FrontendConfig& fe) {
    const double fast_thresh_s = std::max(0.0, (double)fe.max_audio_clip_s - (double)fe.overlap_chunk_second);
    const double duration_s = (double)n_samples / (double)fe.sample_rate;
    if (duration_s <= fast_thresh_s) {
        return {{0, n_samples}};
    }

    const size_t chunk_size = std::max<size_t>(1, (size_t)std::llround((double)fe.max_audio_clip_s * fe.sample_rate));
    const size_t boundary_ctx = std::max<size_t>(1, (size_t)std::llround((double)fe.overlap_chunk_second * fe.sample_rate));
    const size_t win_samples = std::max<size_t>(1, fe.min_energy_window_samples);

    if (n_samples <= chunk_size) {
        return {{0, n_samples}};
    }

    std::vector<std::pair<size_t, size_t>> chunks;
    size_t idx = 0;
    while (idx < n_samples) {
        if (idx + chunk_size >= n_samples) {
            chunks.push_back({idx, n_samples});
            break;
        }
        size_t search_start = (idx + chunk_size > boundary_ctx) ? (idx + chunk_size - boundary_ctx) : idx;
        search_start = std::max(idx, search_start);
        size_t search_end = std::min(idx + chunk_size, n_samples);
        size_t split = (search_end <= search_start)
                           ? (idx + chunk_size)
                           : find_split_point_energy(pcm, search_start, search_end, win_samples);
        split = std::max(idx + 1, std::min(split, n_samples));
        chunks.push_back({idx, split});
        idx = split;
    }
    return chunks;
}

void compute_mel(const Cohere2Model& model, const float* pcm, size_t S,
                 MelFeatures& out) {
    const auto& fe = model.config.frontend;
    const uint32_t n_fft = fe.n_fft;
    const uint32_t hop = fe.hop_length;
    const uint32_t n_mels = fe.n_mels;
    const uint32_t n_bins = n_fft / 2 + 1;
    const float preemph = fe.preemphasis;
    const double log_guard = (double)fe.log_zero_guard;

    // Preemphasize directly into the zero-padded STFT input.
    const size_t pad = n_fft / 2;
    std::vector<double> padded(S + n_fft, 0.0);
    if (S > 0) {
        padded[pad] = pcm[0];
        for (size_t t = 1; t < S; ++t) {
            padded[pad + t] = (double)pcm[t] - (double)preemph * (double)pcm[t - 1];
        }
    }

    const size_t valid_len = S / hop;
    const size_t T = 1 + valid_len;
    out.n_frames = (int)T;
    out.valid_frames = (int)std::min(valid_len, T);
    out.n_mels = (int)n_mels;
    out.data.assign(T * n_mels, 0.0f);

    // 2. STFT + Slaney mel filterbank + log
    std::vector<std::complex<double>> fft_buf(n_fft);
    std::vector<double> power(n_bins);
    // Store temporarily feat-major for clean CMVN over valid frames
    std::vector<double> feat_major((size_t)n_mels * T, 0.0);

    // Slaney triangles cover only a few adjacent bins. Trim zero tails
    // once per chunk, retaining the dense sum's order within each band.
    std::vector<std::pair<uint32_t, uint32_t>> bands(n_mels);
    for (uint32_t m = 0; m < n_mels; ++m) {
        const float* row = model.mel_filters.data() + (size_t)m * n_bins;
        uint32_t first = 0, end = n_bins;
        while (first < end && row[first] == 0) ++first;
        while (end > first && row[end - 1] == 0) --end;
        bands[m] = {first, end};
    }

    // CMVN ignores the final padded frame, which stays zero in out.data.
    for (size_t t = 0; t < valid_len; ++t) {
        const size_t off = t * hop;
        for (uint32_t k = 0; k < n_fft; ++k) {
            fft_buf[k] = std::complex<double>((double)(float)(padded[off + k] * (double)model.mel_window[k]), 0.0);
        }
        parakeet::rfft(fft_buf, n_fft);
        for (uint32_t b = 0; b < n_bins; ++b) {
            double r = fft_buf[b].real(), ii = fft_buf[b].imag();
            double mag = std::sqrt(r * r + ii * ii);
            power[b] = mag * mag;
        }
        for (uint32_t m = 0; m < n_mels; ++m) {
            const float* fb_row = model.mel_filters.data() + (size_t)m * n_bins;
            double acc = 0.0;
            const auto [first, end] = bands[m];
            for (uint32_t b = first; b < end; ++b) {
                acc += (double)fb_row[b] * power[b];
            }
            feat_major[(size_t)m * T + t] = std::log(acc + log_guard);
        }
    }

    // 3. Per-feature CMVN over [0, valid_frames) with ddof=1 and eps=1e-5
    const size_t N = (size_t)out.valid_frames;
    if (N > 1) {
        for (uint32_t m = 0; m < n_mels; ++m) {
            double* row = feat_major.data() + (size_t)m * T;
            double sum = 0.0;
            for (size_t t = 0; t < N; ++t) sum += row[t];
            double mean = sum / (double)N;
            double var_sum = 0.0;
            for (size_t t = 0; t < N; ++t) {
                double d = row[t] - mean;
                var_sum += d * d;
            }
            double std_val = std::sqrt(var_sum / (double)(N - 1));
            double inv = 1.0 / (std_val + (double)kNormEps);
            for (size_t t = 0; t < N; ++t) {
                out.data[t * n_mels + m] = (float)((row[t] - mean) * inv);
            }
            // Frames >= N stay 0.0f
        }
    }
}

}  // namespace starling::ggml::cohere2
