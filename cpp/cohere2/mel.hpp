// mel.hpp — Cohere Transcribe 2 mel frontend + energy-based long-audio chunker.
#pragma once

#include "loader.hpp"

#include <cstddef>
#include <utility>
#include <vector>

namespace starling::ggml::cohere2 {

struct MelFeatures {
    std::vector<float> data;  // time-major [T, n_mels] float32 (matching CohereAsrFeatureExtractor)
    int n_frames = 0;         // T (total STFT frames = 1 + S / hop)
    int valid_frames = 0;     // S / hop (frames with attention_mask == 1)
    int n_mels = 128;
};

// Split PCM > (max_audio_clip_s - overlap_chunk_second) at quietest energy windows,
// returning (start_sample, end_sample) spans.
std::vector<std::pair<size_t, size_t>> split_audio_chunks_energy(
    const float* pcm, size_t n_samples, const FrontendConfig& fe);

// Compute normalized log-mel spectrogram matching CohereAsrFeatureExtractor.
void compute_mel(const Cohere2Model& model, const float* pcm, size_t n_samples,
                 MelFeatures& out);

}  // namespace starling::ggml::cohere2
