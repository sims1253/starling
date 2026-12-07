// alignment.hpp — Forced CTC alignment + DP word-boundary refinement for
// Cohere Transcribe 2 word timestamps.
#pragma once

#include "encoder.hpp"
#include "loader.hpp"
#include "tokenizer.hpp"

#include "starling_ggml.h"

#include <string>
#include <utility>
#include <vector>

namespace starling::ggml::cohere2 {

// Align words (or tokenizer pieces for unspaced CJK scripts) of `text` to
// `enc`'s word_timestamp_logits (80 ms CTC frames) and refine with
// word_boundary_logits (10 ms mel frames).
// Returns true on success (including when `text` has no timeable words);
// returns false when alignment fails so the caller can return n_words = -1
// rather than fabricated timestamps.
bool align_chunk_words(const Cohere2Model& model, const Tokenizer& tok,
                       const EncoderOutput& enc, const std::string& text,
                       const std::vector<std::pair<int32_t, int32_t>>& piece_spans,
                       const std::string& language,
                       int32_t text_offset, float chunk_offset_s,
                       float chunk_duration_s,
                       std::vector<starling_ggml_word>& out_words);

}  // namespace starling::ggml::cohere2
