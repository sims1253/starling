// encoder.hpp — Cohere Transcribe 2 FastConformer encoder + projector +
// optional alignment heads (word timestamp CTC + word boundary head).
#pragma once

#include "loader.hpp"
#include "mel.hpp"

#include <string>
#include <vector>

namespace starling::ggml::cohere2 {

struct EncoderOutput {
    std::vector<float> proj;            // [T_enc, H_dec] row-major (ggml ne [H_dec, T_enc])
    int n_frames = 0;                   // T_enc
    int valid_frames = 0;               // valid T_enc after subsampling
    int hidden_dec = 0;                 // H_dec

    // Populated only when want_alignment == true and model.has_alignment_heads:
    std::vector<float> word_timestamp_logits;  // [T_enc, align_vocab]
    std::vector<float> word_boundary_logits;   // [T_mel, 2]
    int align_vocab = 0;
    int mel_frames = 0;

    // Per-frame CTC argmax IDs [valid_frames], populated when either
    // want_alignment or want_ctc_draft is true and model.has_alignment_heads.
    std::vector<int32_t> ctc_argmax_ids;
};

bool run_encoder(const Cohere2Model& model, const MelFeatures& mel,
                 bool want_alignment, EncoderOutput& out, std::string& err,
                 bool want_ctc_draft = false);

}  // namespace starling::ggml::cohere2
