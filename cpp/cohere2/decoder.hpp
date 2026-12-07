// decoder.hpp — Cohere Transcribe 2 autoregressive Transformer decoder
// (GQA self-attention with QK RMSNorm + RoPE, cross-attention with QK RMSNorm
// over projected encoder states, SwiGLU FFN, tied lm_head).
#pragma once

#include "encoder.hpp"
#include "loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace starling::ggml::cohere2 {

struct DecodeOptions {
    std::string language;             // empty -> auto (<|unklang|>)
    std::string mode = "verbatim";    // "verbatim" or "clean"
    bool pnc = true;                  // <|pnc|> vs <|nopnc|>
};

std::vector<int32_t> build_prompt(const Config& cfg, const DecodeOptions& opts);

bool run_decoder(const Cohere2Model& model, const EncoderOutput& enc,
                 const std::vector<int32_t>& prompt_ids,
                 std::vector<int32_t>& out_tokens, std::string& err);

}  // namespace starling::ggml::cohere2
