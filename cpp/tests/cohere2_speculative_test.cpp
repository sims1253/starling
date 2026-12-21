// cohere2_speculative_test.cpp — Verify bit-exact parity of Cohere Transcribe 2
// batched speculative verification (`run_decoder_speculative`) and CTC self-drafting
// (`collapse_ctc_to_decoder_ids` + `CtcCopyDrafter`) against greedy `run_decoder`.
#include "cohere2/ctc_draft.hpp"
#include "cohere2/decoder.hpp"
#include "cohere2/loader.hpp"
#include "runtime/backend.hpp"
#include "runtime/graph.hpp"

#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace starling::ggml;
using namespace starling::ggml::cohere2;

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

// Synthesize a tiny valid Cohere2 GGUF (1 encoder layer, 2 decoder layers,
// H_enc=16, H_dec=32, 4 heads / 2 kv_heads, head_dim=8, vocab=64) to exercise
// the real ggml decoder + speculative verifier end-to-end on CPU.
bool write_tiny_cohere2_gguf(const std::string& path) {
    const uint32_t n_fft = 32;
    const uint32_t win_len = 32;
    const uint32_t n_mels = 16;
    const uint32_t n_bins = n_fft / 2 + 1;
    const uint32_t H_enc = 16;
    const uint32_t C_sub = 4;
    const uint32_t F_sub = n_mels / 8;
    const uint32_t K_conv = 3;
    const uint32_t H_dec = 32;
    const uint32_t FFN_dec = 64;
    const uint32_t n_dec_layers = 2;
    const uint32_t vocab = 64;

    gguf_context* gctx = gguf_init_empty();
    if (!gctx) return false;

    gguf_set_val_str(gctx, "general.architecture", "cohere2");
    gguf_set_val_str(gctx, "starling.quantization", "bf16_exact");
    gguf_set_val_u32(gctx, "cohere2.frontend.sample_rate", 16000);
    gguf_set_val_u32(gctx, "cohere2.frontend.n_fft", n_fft);
    gguf_set_val_u32(gctx, "cohere2.frontend.win_length", win_len);
    gguf_set_val_u32(gctx, "cohere2.frontend.hop_length", 16);
    gguf_set_val_u32(gctx, "cohere2.frontend.n_mels", n_mels);
    gguf_set_val_u32(gctx, "cohere2.enc.hidden_size", H_enc);
    gguf_set_val_u32(gctx, "cohere2.enc.num_layers", 1);
    gguf_set_val_u32(gctx, "cohere2.enc.num_heads", 2);
    gguf_set_val_u32(gctx, "cohere2.enc.head_dim", 8);
    gguf_set_val_u32(gctx, "cohere2.enc.intermediate_size", 32);
    gguf_set_val_u32(gctx, "cohere2.enc.conv_kernel_size", K_conv);
    gguf_set_val_u32(gctx, "cohere2.enc.subsampling_factor", 8);
    gguf_set_val_u32(gctx, "cohere2.enc.subsampling_conv_channels", C_sub);
    gguf_set_val_u32(gctx, "cohere2.enc.subsampling_conv_kernel_size", 3);
    gguf_set_val_u32(gctx, "cohere2.enc.subsampling_conv_stride", 2);
    gguf_set_val_u32(gctx, "cohere2.dec.vocab_size", vocab);
    gguf_set_val_u32(gctx, "cohere2.dec.hidden_size", H_dec);
    gguf_set_val_u32(gctx, "cohere2.dec.num_layers", n_dec_layers);
    gguf_set_val_u32(gctx, "cohere2.dec.num_heads", 4);
    gguf_set_val_u32(gctx, "cohere2.dec.num_kv_heads", 2);
    gguf_set_val_u32(gctx, "cohere2.dec.head_dim", 8);
    gguf_set_val_u32(gctx, "cohere2.dec.intermediate_size", FFN_dec);
    gguf_set_val_u32(gctx, "cohere2.dec.max_position_embeddings", 64);
    gguf_set_val_u32(gctx, "cohere2.dec.max_length", 24);
    gguf_set_val_u32(gctx, "cohere2.token.pad_id", 0);
    gguf_set_val_u32(gctx, "cohere2.token.eos_id", 1);
    gguf_set_val_u32(gctx, "cohere2.token.bos_id", 2);
    gguf_set_val_u32(gctx, "cohere2.token.decoder_start_id", 3);
    gguf_set_val_u32(gctx, "cohere2.token.startofcontext_id", 4);
    gguf_set_val_u32(gctx, "cohere2.token.pnc_id", 5);
    gguf_set_val_u32(gctx, "cohere2.token.nopnc_id", 6);
    gguf_set_val_u32(gctx, "cohere2.token.verbatim_id", 7);
    gguf_set_val_u32(gctx, "cohere2.token.clean_id", 8);
    gguf_set_val_u32(gctx, "cohere2.token.unklang_id", 9);

    ggml_init_params p = {64 * 1024 * 1024, nullptr, false};
    ggml_context* ctx = ggml_init(p);
    if (!ctx) {
        gguf_free(gctx);
        return false;
    }

    int seed = 1;
    auto fill_f32 = [&](ggml_tensor* t, float scale = 0.25f, float bias = 0.0f) {
        float* d = (float*)t->data;
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            d[i] = bias + scale * std::sin((float)(seed++) * 0.371f + (float)i * 0.113f);
        }
    };
    auto add_1d = [&](const std::string& name, int64_t n, float scale = 0.1f, float bias = 1.0f) {
        ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_set_name(t, name.c_str());
        fill_f32(t, scale, bias);
        gguf_add_tensor(gctx, t);
    };
    auto add_2d = [&](const std::string& name, int64_t ne0, int64_t ne1, float scale = 0.2f) {
        ggml_tensor* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        fill_f32(t, scale, 0.0f);
        gguf_add_tensor(gctx, t);
    };

    // Required loader tensors
    add_2d("audio.mel_filters", n_bins, n_mels, 0.05f);
    add_1d("audio.mel_window", win_len, 0.05f, 0.5f);
    add_2d("enc.sub.out.weight", C_sub * F_sub, H_enc);
    add_1d("enc.final_norm.weight", H_enc);
    add_2d("proj.weight", H_enc, H_dec);
    add_2d("enc.blk.0.conv.dw.weight", K_conv, H_enc);
    add_1d("enc.blk.0.conv.dw.bias", H_enc, 0.05f, 0.0f);
    add_1d("enc.blk.0.conv.bn.weight", H_enc, 0.05f, 1.0f);
    add_1d("enc.blk.0.conv.bn.bias", H_enc, 0.05f, 0.0f);
    add_1d("enc.blk.0.conv.bn.mean", H_enc, 0.05f, 0.0f);
    add_1d("enc.blk.0.conv.bn.var", H_enc, 0.02f, 1.0f);

    // Decoder tensors
    add_2d("dec.embed.weight", H_dec, vocab, 0.3f);
    add_1d("dec.final_norm.weight", H_dec);
    for (uint32_t i = 0; i < n_dec_layers; ++i) {
        const std::string pre = "dec.blk." + std::to_string(i) + ".";
        add_1d(pre + "self_norm.weight", H_dec);
        add_2d(pre + "self.q.weight", H_dec, H_dec);
        add_2d(pre + "self.k.weight", H_dec, 16);
        add_2d(pre + "self.v.weight", H_dec, 16);
        add_1d(pre + "self.q_norm.weight", 8);
        add_1d(pre + "self.k_norm.weight", 8);
        add_2d(pre + "self.o.weight", H_dec, H_dec);

        add_1d(pre + "cross_norm.weight", H_dec);
        add_2d(pre + "cross.q.weight", H_dec, H_dec);
        add_2d(pre + "cross.k.weight", H_dec, H_dec);
        add_2d(pre + "cross.v.weight", H_dec, H_dec);
        add_1d(pre + "cross.q_norm.weight", 8);
        add_1d(pre + "cross.k_norm.weight", 8);
        add_2d(pre + "cross.o.weight", H_dec, H_dec);

        add_1d(pre + "ffn_norm.weight", H_dec);
        add_2d(pre + "ffn.gate.weight", H_dec, FFN_dec);
        add_2d(pre + "ffn.up.weight", H_dec, FFN_dec);
        add_2d(pre + "ffn.down.weight", FFN_dec, H_dec);
    }

    const bool ok = gguf_write_to_file(gctx, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gctx);
    return ok;
}

}  // namespace

int main() {
    using namespace starling::ggml;
    using namespace starling::ggml::cohere2;
    set_num_threads(2);
    (void)global_backend();

    // 1. Unit test CTC collapse + alignment-to-decoder mapping.
    {
        const std::vector<int32_t> align_to_dec = {-1, 10, 20, -1, 30};
        const std::vector<int32_t> frames = {0, 0, 1, 1, 0, 2, 2, 2, 3, 4, 4, 0, 1};
        const auto collapsed = collapse_ctc_to_decoder_ids(frames, /*blank_id=*/0, align_to_dec);
        const std::vector<int32_t> expected = {10, 20, 30, 10};
        check(collapsed == expected, "collapse_ctc_to_decoder_ids drops blanks, repeats, and unmapped IDs");
    }

    // 2. Build tiny Cohere2 GGUF and verify run_decoder_speculative == run_decoder.
    const auto tmp = std::filesystem::temp_directory_path() / "starling_tiny_cohere2_spec.gguf";
    if (!write_tiny_cohere2_gguf(tmp.string())) {
        std::fprintf(stderr, "Failed to write tiny cohere2 GGUF\n");
        return 1;
    }

    Cohere2Model model;
    std::string err;
    if (!model.load(tmp.string(), err)) {
        std::fprintf(stderr, "Cohere2Model::load failed: %s\n", err.c_str());
        std::filesystem::remove(tmp);
        return 1;
    }

    EncoderOutput enc;
    enc.n_frames = 10;
    enc.valid_frames = 8;  // Exercise encoder attention masking too.
    enc.hidden_dec = (int)model.config.decoder.hidden_size;
    enc.proj.resize((size_t)enc.n_frames * (size_t)enc.hidden_dec);
    for (size_t i = 0; i < enc.proj.size(); ++i) {
        enc.proj[i] = 0.4f * std::cos((float)i * 0.217f);
    }

    const std::vector<int32_t> prompt = build_prompt(model.config, DecodeOptions{});
    std::vector<int32_t> greedy;
    if (!run_decoder(model, enc, prompt, greedy, err)) {
        std::fprintf(stderr, "run_decoder failed: %s\n", err.c_str());
        std::filesystem::remove(tmp);
        return 1;
    }
    check(!greedy.empty(), "greedy decoder produces non-empty output");

    // 2a. Perfect oracle draft: 100% acceptance, bit-exact output.
    {
        SpeculativeOptions spec;
        spec.max_draft = 4;
        spec.propose = [&](const std::vector<int32_t>& prefix, int cap) {
            const size_t off = std::min(prefix.size(), greedy.size());
            const size_t n = std::min((size_t)cap, greedy.size() - off);
            return std::vector<int32_t>(greedy.begin() + (std::ptrdiff_t)off,
                                        greedy.begin() + (std::ptrdiff_t)(off + n));
        };
        std::vector<int32_t> out;
        SpeculativeStats stats;
        bool ok = run_decoder_speculative(model, enc, prompt, spec, out, stats, err);
        check(ok && out == greedy, "perfect oracle draft matches greedy bit-exact");
        check(stats.proposed > 0 && stats.accepted == stats.proposed,
              "perfect oracle draft achieves 100% acceptance");
        check(stats.verify_steps < (int)greedy.size(),
              "perfect oracle draft takes strictly fewer steps than greedy");
    }

    // 2b. Partially wrong draft (every 2nd token corrupted): bit-exact recovery.
    {
        SpeculativeOptions spec;
        spec.max_draft = 4;
        spec.propose = [&](const std::vector<int32_t>& prefix, int cap) {
            const size_t off = std::min(prefix.size(), greedy.size());
            const size_t n = std::min((size_t)cap, greedy.size() - off);
            std::vector<int32_t> d(greedy.begin() + (std::ptrdiff_t)off,
                                   greedy.begin() + (std::ptrdiff_t)(off + n));
            if (d.size() >= 2) d[1] = (d[1] + 7) % (int32_t)model.config.decoder.vocab_size;
            return d;
        };
        std::vector<int32_t> out;
        SpeculativeStats stats;
        bool ok = run_decoder_speculative(model, enc, prompt, spec, out, stats, err);
        check(ok && out == greedy, "corrupted draft recovers and matches greedy bit-exact");
        check(stats.accepted < stats.proposed, "corrupted draft exercises rejection path");
    }

    // 2c. Empty draft: falls back to single-token steps, bit-exact.
    {
        SpeculativeOptions spec;
        spec.max_draft = 4;
        spec.propose = [](const std::vector<int32_t>&, int) { return std::vector<int32_t>{}; };
        std::vector<int32_t> out;
        SpeculativeStats stats;
        bool ok = run_decoder_speculative(model, enc, prompt, spec, out, stats, err);
        check(ok && out == greedy, "empty draft falls back cleanly and matches greedy bit-exact");
        check(stats.verify_steps == 0 && stats.single_steps > 0,
              "empty draft uses single-token step path");
    }

    // 2d. CtcCopyDrafter with an inserted spurious token (simulating CTC/decoder mismatch).
    {
        std::vector<int32_t> ctc_source = greedy;
        if (ctc_source.size() > 3) ctc_source.insert(ctc_source.begin() + 2, 12);
        SpeculativeOptions spec;
        spec.max_draft = 6;
        spec.propose = CtcCopyDrafter(ctc_source, 6);
        std::vector<int32_t> out;
        SpeculativeStats stats;
        bool ok = run_decoder_speculative(model, enc, prompt, spec, out, stats, err);
        check(ok && out == greedy, "CtcCopyDrafter with mismatch gap matches greedy bit-exact");
        check(stats.accepted > 0, "CtcCopyDrafter re-syncs and accepts tokens");
    }

    std::filesystem::remove(tmp);
    return failures == 0 ? 0 : 1;
}
