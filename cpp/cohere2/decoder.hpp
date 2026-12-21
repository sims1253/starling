// decoder.hpp — Cohere Transcribe 2 autoregressive Transformer decoder
// (GQA self-attention with QK RMSNorm + RoPE, cross-attention with QK RMSNorm
// over projected encoder states, SwiGLU FFN, tied lm_head).
#pragma once

#include "encoder.hpp"
#include "loader.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace starling::ggml::cohere2 {

struct DecodeOptions {
    std::string language;             // empty -> auto (<|unklang|>)
    std::string mode = "verbatim";    // "verbatim" or "clean"
    bool pnc = true;                  // <|pnc|> vs <|nopnc|>
};

using DraftProposer = std::function<std::vector<int32_t>(const std::vector<int32_t>& prefix, int cap)>;

struct SpeculativeOptions {
    int max_draft = 6;
    DraftProposer propose;
};

struct SpeculativeStats {
    int proposed = 0;
    int accepted = 0;
    int verify_steps = 0;
    int single_steps = 0;
};

std::vector<int32_t> build_prompt(const Config& cfg, const DecodeOptions& opts);

bool run_decoder(const Cohere2Model& model, const EncoderOutput& enc,
                 const std::vector<int32_t>& prompt_ids,
                 std::vector<int32_t>& out_tokens, std::string& err);

// Batched K-token speculative verification: 100% bit-exact to greedy
// run_decoder, verifying up to `spec.max_draft` proposed tokens per forward
// pass with zero KV-copy rollback overhead.
bool run_decoder_speculative(const Cohere2Model& model, const EncoderOutput& enc,
                             const std::vector<int32_t>& prompt_ids,
                             const SpeculativeOptions& spec,
                             std::vector<int32_t>& out_tokens,
                             SpeculativeStats& stats, std::string& err);

}  // namespace starling::ggml::cohere2
