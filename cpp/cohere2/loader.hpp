// loader.hpp — Cohere Transcribe 2 GGUF loader and model state.
#pragma once

#include "config.hpp"
#include "runtime/model_loader.hpp"

#include <string>
#include <vector>

namespace starling::ggml::cohere2 {

// Encoder depthwise Conv1d weights/bias with BatchNorm1d folded at load time:
//   y = scale * (dw_conv(x) + dw_b) + shift
//     = conv(scale * dw_w, x) + (scale * dw_b + shift)
struct FoldedDepthwiseConv {
    std::vector<float> weight;  // [H_enc * K] in ggml [K, 1, 1, H_enc] layout
    std::vector<float> bias;    // [H_enc]
};

struct Cohere2Model {
    ModelLoader loader;
    Config config;
    std::vector<float> mel_filters;            // [n_mels * n_bins], row-major (mel, bin)
    std::vector<float> mel_window;             // [n_fft], center-padded Hann window
    std::vector<FoldedDepthwiseConv> enc_dw;   // one per encoder layer (BN-folded)
    bool has_alignment_heads = false;

    bool load(const std::string& gguf_path, std::string& err);
};

}  // namespace starling::ggml::cohere2
