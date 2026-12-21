// ctc_draft.hpp — Zero-cost CTC self-speculative drafter for Cohere Transcribe 2.
//
// Cohere Transcribe 2 already carries a CTC word-timestamp projection head at
// encoder layer 8 (`align.ctc`). Taking the per-frame argmax on-device,
// collapsing CTC repeats/blanks, mapping alignment BPE pieces to decoder token
// IDs, and feeding the result into `CopyDrafter` yields a high-acceptance draft
// stream for batched K-token speculative verification in `run_decoder_speculative`
// — 100% bit-exact to greedy decoding with zero extra model weights.
#pragma once

#include "s1/copy_draft.hpp"

#include <cstdint>
#include <vector>

namespace starling::ggml::cohere2 {

// Collapse per-frame CTC argmax IDs (drop `blank_id` and consecutive duplicates)
// and map each alignment vocab ID to a decoder vocab ID using `align_to_decoder`
// (entries < 0 are skipped; CopyDrafter re-syncs across gaps via max_skip).
inline std::vector<int32_t> collapse_ctc_to_decoder_ids(
    const std::vector<int32_t>& ctc_argmax_ids,
    int32_t blank_id,
    const std::vector<int32_t>& align_to_decoder) {
    std::vector<int32_t> out;
    out.reserve(ctc_argmax_ids.size() / 3 + 4);
    int32_t prev = -1;
    for (int32_t aid : ctc_argmax_ids) {
        if (aid == prev) continue;
        prev = aid;
        if (aid == blank_id || aid < 0 || (size_t)aid >= align_to_decoder.size()) continue;
        const int32_t dec_id = align_to_decoder[(size_t)aid];
        if (dec_id >= 0) out.push_back(dec_id);
    }
    return out;
}

// Wraps s1::CopyDrafter as a proposer functor for run_decoder_speculative.
class CtcCopyDrafter {
public:
    explicit CtcCopyDrafter(std::vector<int32_t> draft_source, int max_k = 6,
                            size_t max_skip = 16)
        : drafter_(std::move(draft_source), max_k, max_skip) {}

    std::vector<int32_t> operator()(const std::vector<int32_t>& prefix, int cap) {
        return drafter_.propose(prefix, cap);
    }

private:
    starling::ggml::s1::CopyDrafter drafter_;
};

}  // namespace starling::ggml::cohere2
