// config.hpp — Cohere Transcribe 2 (2.0 & 2.0-nano) configuration read from
// cohere2.* GGUF metadata. Every architecture dim comes from the checkpoint so
// one engine serves both the 2B and 450M-nano models.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace starling::ggml::cohere2 {

struct FrontendConfig {
    uint32_t sample_rate = 16000;
    uint32_t n_fft = 512;
    uint32_t win_length = 400;
    uint32_t hop_length = 160;
    uint32_t n_mels = 128;
    float preemphasis = 0.97f;
    float log_zero_guard = 5.960464477539063e-08f;  // 2^-24
    float dither = 0.0f;
    float max_audio_clip_s = 35.0f;
    float overlap_chunk_second = 5.0f;
    uint32_t min_energy_window_samples = 1600;
};

struct EncoderConfig {
    uint32_t hidden_size = 768;
    uint32_t num_layers = 24;
    uint32_t num_heads = 8;
    uint32_t head_dim = 96;
    uint32_t intermediate_size = 2304;
    uint32_t conv_kernel_size = 9;
    uint32_t subsampling_factor = 8;
    uint32_t subsampling_conv_channels = 256;
    uint32_t subsampling_conv_kernel_size = 3;
    uint32_t subsampling_conv_stride = 2;
    float rms_norm_eps = 2.44140625e-10f;  // 2^-32
    float rope_theta = 10000.0f;
    float ffn_residual_scale = 0.5f;
};

struct DecoderConfig {
    uint32_t vocab_size = 16384;
    uint32_t hidden_size = 1024;
    uint32_t num_layers = 4;
    uint32_t num_heads = 8;
    uint32_t num_kv_heads = 4;
    uint32_t head_dim = 128;
    uint32_t intermediate_size = 3072;
    uint32_t max_position_embeddings = 4096;
    float rms_norm_eps = 2.44140625e-10f;
    float rope_theta = 10000.0f;
    uint32_t max_length = 512;
};

struct AlignmentConfig {
    uint32_t word_timestamp_layer = 8;
    uint32_t vocab_size = 14965;
    uint32_t word_boundary_layer = 18;
    uint32_t hidden_size = 256;
    uint32_t kernel_size = 5;
    std::vector<int32_t> dilations = {1, 2, 4, 8};
    uint32_t boundary_window_frames = 48;
    float boundary_penalty = 0.05f;
    uint32_t boundary_min_duration_frames = 6;
    uint32_t blank_id = 0;
};

struct TokenConfig {
    uint32_t pad_id = 2;
    uint32_t eos_id = 3;
    uint32_t bos_id = 4;
    uint32_t decoder_start_id = 13764;
    uint32_t startofcontext_id = 7;
    uint32_t pnc_id = 5;
    uint32_t nopnc_id = 6;
    uint32_t verbatim_id = 221;
    uint32_t clean_id = 222;
    uint32_t unklang_id = 21;
    std::vector<int32_t> prompt_default;
    std::vector<std::string> lang_codes;
    std::vector<int32_t> lang_ids;
};

struct Config {
    FrontendConfig frontend;
    EncoderConfig encoder;
    DecoderConfig decoder;
    AlignmentConfig align;
    TokenConfig tokens;
};

}  // namespace starling::ggml::cohere2
