// tokenizer.hpp — SentencePiece-style BPE detokenizer + alignment BPE vocab
// for Cohere Transcribe 2.
#pragma once

#include "config.hpp"
#include "runtime/model_loader.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace starling::ggml::cohere2 {

struct Tokenizer {
    std::vector<std::string> pieces;
    std::vector<int32_t> token_types;  // gguf token_type: 3 == CONTROL/special
    std::vector<std::string> align_pieces;
    std::unordered_map<std::string, int32_t> align_vocab;
    std::unordered_map<std::string, int32_t> align_merge_rank;  // "a b" -> rank
    // Direct map from alignment CTC vocab ID -> decoder vocab ID (-1 if none),
    // used for zero-cost CTC self-speculative drafting.
    std::vector<int32_t> align_to_decoder;

    bool load(const ModelLoader& ml, const Config& cfg, std::string& err);
    std::string decode(const std::vector<int32_t>& ids) const;

    // Decode `ids` and also record each emitted non-empty piece's [begin, end)
    // UTF-8 byte span in the returned string (used for CJK token-level timing).
    std::string decode_with_spans(
        const std::vector<int32_t>& ids,
        std::vector<std::pair<int32_t, int32_t>>& piece_spans) const;
};

}  // namespace starling::ggml::cohere2
