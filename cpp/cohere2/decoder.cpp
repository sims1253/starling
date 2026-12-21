// decoder.cpp — Optimized Cohere Transcribe 2 autoregressive Transformer decoder:
//   - Persistent device-resident self-KV & cross-KV caches (F16)
//   - Zero host round-trips per token (in-graph ggml_cpy KV writes + ggml_argmax)
//   - ggml_flash_attn_ext for both GQA self-attention and cross-attention
//   - Backend::StepAlloc for single-token decode steps (no per-token re-plan)
#include "decoder.hpp"

#include "bf16.hpp"
#include "lib/graph_helpers.hpp"
#include "runtime/backend.hpp"
#include "runtime/call_abort.hpp"
#include "runtime/graph.hpp"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace starling::ggml::cohere2 {

namespace {

// Persistent device-resident KV caches + StepAlloc owned by one loaded model.
struct DecoderDeviceState {
    ggml_context* self_ctx = nullptr;
    ggml_backend_buffer_t self_buf = nullptr;
    std::vector<ggml_tensor*> self_k;  // [n_layers], each [D, max_len, KV] F16
    std::vector<ggml_tensor*> self_v;  // [n_layers], each [D, max_len, KV] F16

    ggml_context* cross_ctx = nullptr;
    ggml_backend_buffer_t cross_buf = nullptr;
    std::vector<ggml_tensor*> cross_k;  // [n_layers], each [D, cross_cap, H] F16
    std::vector<ggml_tensor*> cross_v;  // [n_layers], each [D, cross_cap, H] F16
    int cross_cap = 0;

    Backend::StepAlloc step_alloc;
    int reserved_T_enc = -1;

    bool init_self(int n_layers, int D, int KV, int max_len, ggml_backend_t backend) {
        if (self_buf) return true;
        struct ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead() * ((size_t)2 * n_layers + 8),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        self_ctx = ggml_init(params);
        if (!self_ctx) return false;
        self_k.resize(n_layers);
        self_v.resize(n_layers);
        for (int i = 0; i < n_layers; ++i) {
            self_k[i] = ggml_new_tensor_3d(self_ctx, GGML_TYPE_F16, D, max_len, KV);
            self_v[i] = ggml_new_tensor_3d(self_ctx, GGML_TYPE_F16, D, max_len, KV);
        }
        self_buf = ggml_backend_alloc_ctx_tensors(self_ctx, backend);
        return self_buf != nullptr;
    }

    bool ensure_cross(int n_layers, int D, int H, int need_T, ggml_backend_t backend) {
        if (cross_buf && cross_cap >= need_T) return true;
        if (cross_buf) { ggml_backend_buffer_free(cross_buf); cross_buf = nullptr; }
        if (cross_ctx) { ggml_free(cross_ctx); cross_ctx = nullptr; }
        // Round up to avoid reallocating on slightly longer utterances
        int cap = std::max(need_T, 512);
        struct ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead() * ((size_t)2 * n_layers + 8),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        cross_ctx = ggml_init(params);
        if (!cross_ctx) return false;
        cross_k.resize(n_layers);
        cross_v.resize(n_layers);
        for (int i = 0; i < n_layers; ++i) {
            cross_k[i] = ggml_new_tensor_3d(cross_ctx, GGML_TYPE_F16, D, cap, H);
            cross_v[i] = ggml_new_tensor_3d(cross_ctx, GGML_TYPE_F16, D, cap, H);
        }
        cross_buf = ggml_backend_alloc_ctx_tensors(cross_ctx, backend);
        if (!cross_buf) return false;
        cross_cap = cap;
        return true;
    }

    ~DecoderDeviceState() {
        if (shutting_down()) return;
        if (cross_buf) ggml_backend_buffer_free(cross_buf);
        if (cross_ctx) ggml_free(cross_ctx);
        if (self_buf) ggml_backend_buffer_free(self_buf);
        if (self_ctx) ggml_free(self_ctx);
    }
};

ggml_tensor* clone_dev_leaf(ggml_context* ctx, ggml_tensor* src) {
    ggml_tensor* t = ggml_new_tensor(ctx, src->type, ggml_n_dims(src), src->ne);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) t->nb[d] = src->nb[d];
    t->buffer = src->buffer;
    t->data = src->data;
    return t;
}

inline ggml_tensor* lin_f32(ggml_context* c, const ModelLoader& ml,
                            ggml_tensor* x, const std::string& name) {
    return ggml_mul_mat(c, lib::weight(c, ml, name), x);
}

inline ggml_tensor* rms_f32(ggml_context* c, const ModelLoader& ml,
                            ggml_tensor* x, const std::string& name, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), lib::f32(c, lib::weight(c, ml, name)));
}

}  // namespace

std::vector<int32_t> build_prompt(const Config& cfg, const DecodeOptions& opts) {
    const auto& tc = cfg.tokens;
    int32_t pnc_id = opts.pnc ? (int32_t)tc.pnc_id : (int32_t)tc.nopnc_id;
    int32_t mode_id = (opts.mode == "clean") ? (int32_t)tc.clean_id : (int32_t)tc.verbatim_id;
    int32_t lang_id = (int32_t)tc.unklang_id;
    if (!opts.language.empty()) {
        for (size_t i = 0; i < tc.lang_codes.size() && i < tc.lang_ids.size(); ++i) {
            if (tc.lang_codes[i] == opts.language) {
                lang_id = tc.lang_ids[i];
                break;
            }
        }
    }
    return {
        (int32_t)tc.decoder_start_id,
        (int32_t)tc.startofcontext_id,
        (int32_t)tc.bos_id,
        pnc_id,
        mode_id,
        lang_id,
    };
}

bool run_decoder_impl(const Cohere2Model& model, const EncoderOutput& enc,
                      const std::vector<int32_t>& prompt_ids,
                      const SpeculativeOptions* spec,
                      std::vector<int32_t>& out_tokens,
                      SpeculativeStats* stats_out, std::string& err) {
    ensure_weights_realized(model.loader);
    const auto& dc = model.config.decoder;
    const auto& tc = model.config.tokens;

    const int n_layers = (int)dc.num_layers;
    const int H_dec = (int)dc.hidden_size;
    const int n_heads = (int)dc.num_heads;
    const int n_kv = (int)dc.num_kv_heads;
    const int head_dim = (int)dc.head_dim;
    const int max_len = (int)dc.max_length;
    const int T_enc = enc.n_frames;
    const int V_enc = enc.valid_frames;
    const float eps = dc.rms_norm_eps;
    const float rope_theta = dc.rope_theta;
    const float attn_scale = 1.0f / std::sqrt((float)head_dim);

    if (prompt_ids.empty() || T_enc <= 0) {
        err = "COHERE2 decoder: empty prompt or encoder output";
        return false;
    }

    auto& backend = global_backend();
    auto& state = model.loader.cache<DecoderDeviceState>();
    if (!state) state = std::make_unique<DecoderDeviceState>();
    if (!state->init_self(n_layers, head_dim, n_kv, max_len, backend.handle()) ||
        !state->ensure_cross(n_layers, head_dim, n_heads, T_enc, backend.handle())) {
        err = "COHERE2 decoder: failed to allocate device KV caches";
        return false;
    }

    // 1. Precompute cross-attention K (after k_norm) and V directly into
    //    persistent device buffers (zero host readback!).
    {
        std::vector<float> dummy;
        bool ok = run_graph([&](ggml_context* c) -> ggml_tensor* {
            const ModelLoader& ml = model.loader;
            int64_t ep_ne[2] = {H_dec, T_enc};
            ggml_tensor* ep = graph_input_tensor(c, GGML_TYPE_F32, 2, ep_ne,
                                                 enc.proj.data(),
                                                 enc.proj.size() * sizeof(float));
            ggml_tensor* last_out = nullptr;
            for (int i = 0; i < n_layers; ++i) {
                const std::string pre = "dec.blk." + std::to_string(i) + ".cross.";
                ggml_tensor* ck = ggml_reshape_3d(c, lin_f32(c, ml, ep, pre + "k.weight"),
                                                  head_dim, n_heads, T_enc);
                ck = rms_f32(c, ml, ck, pre + "k_norm.weight", eps);
                ck = ggml_cont(c, ggml_permute(c, ck, 0, 2, 1, 3));  // [D, T_enc, H]

                ggml_tensor* cv = ggml_reshape_3d(c, lin_f32(c, ml, ep, pre + "v.weight"),
                                                  head_dim, n_heads, T_enc);
                cv = ggml_cont(c, ggml_permute(c, cv, 0, 2, 1, 3));  // [D, T_enc, H]

                ggml_tensor* dst_k_full = clone_dev_leaf(c, state->cross_k[i]);
                ggml_tensor* dst_v_full = clone_dev_leaf(c, state->cross_v[i]);
                ggml_tensor* dst_k = ggml_view_3d(c, dst_k_full, head_dim, T_enc, n_heads,
                                                  dst_k_full->nb[1], dst_k_full->nb[2], 0);
                ggml_tensor* dst_v = ggml_view_3d(c, dst_v_full, head_dim, T_enc, n_heads,
                                                  dst_v_full->nb[1], dst_v_full->nb[2], 0);
                add_graph_root(ggml_cpy(c, ck, dst_k));
                add_graph_root(ggml_cpy(c, cv, dst_v));
                last_out = dst_v;
            }
            // Return tiny 1-element dummy so run_graph reads back 4 bytes
            return ggml_view_1d(c, ep, 1, 0);
        }, dummy);
        if (!ok) {
            err = "COHERE2 decoder: cross-attention K/V precomputation failed";
            return false;
        }
    }

    // Build decoder step graph for L tokens at position offset `pos_offset`
    // (updating device self-KV in place and returning either a 1-element argmax
    // for the last token or L-element argmax for all tokens when all_argmax=true).
    auto build_step_graph = [&](ggml_context* c,
                                const int32_t* ids_ptr,
                                const int32_t* pos_ptr,
                                const int64_t* pos64_ptr,
                                int L, int pos_offset,
                                const ggml_fp16_t* causal_mask_ptr,
                                const ggml_fp16_t* enc_mask_ptr,
                                bool all_argmax = false) -> ggml_tensor* {
        const ModelLoader& ml = model.loader;
        const int S_tot = pos_offset + L;

        int64_t ids_ne[1] = {L};
        ggml_tensor* ids_t = graph_input_tensor(c, GGML_TYPE_I32, 1, ids_ne,
                                                ids_ptr, (size_t)L * sizeof(int32_t));
        int64_t pos_ne[1] = {L};
        ggml_tensor* pos_t = graph_input_tensor(c, GGML_TYPE_I32, 1, pos_ne,
                                                pos_ptr, (size_t)L * sizeof(int32_t));
        ggml_tensor* pos64_t = graph_input_tensor(c, GGML_TYPE_I64, 1, pos_ne,
                                                  pos64_ptr, (size_t)L * sizeof(int64_t));

        ggml_tensor* cm_t = nullptr;
        if (causal_mask_ptr) {
            int64_t cm_ne[2] = {S_tot, L};
            cm_t = graph_input_tensor(c, GGML_TYPE_F16, 2, cm_ne,
                                      causal_mask_ptr, (size_t)S_tot * L * sizeof(ggml_fp16_t));
        }
        ggml_tensor* eam_t = nullptr;
        if (enc_mask_ptr) {
            int64_t eam_ne[2] = {T_enc, L};
            eam_t = graph_input_tensor(c, GGML_TYPE_F16, 2, eam_ne,
                                       enc_mask_ptr, (size_t)T_enc * L * sizeof(ggml_fp16_t));
        }

        ggml_tensor* embed_w = lib::weight(c, ml, "dec.embed.weight");
        ggml_tensor* dh = ggml_get_rows(c, embed_w, ids_t);  // [H_dec, L] F32

        for (int i = 0; i < n_layers; ++i) {
            const std::string pre = "dec.blk." + std::to_string(i) + ".";

            // ---- Self-Attention (in-place device KV update + GQA FlashAttn) ----
            {
                ggml_tensor* u = rms_f32(c, ml, dh, pre + "self_norm.weight", eps);
                ggml_tensor* q = ggml_reshape_3d(c, lin_f32(c, ml, u, pre + "self.q.weight"),
                                                 head_dim, n_heads, L);
                ggml_tensor* k = ggml_reshape_3d(c, lin_f32(c, ml, u, pre + "self.k.weight"),
                                                 head_dim, n_kv, L);
                ggml_tensor* v = ggml_reshape_3d(c, lin_f32(c, ml, u, pre + "self.v.weight"),
                                                 head_dim, n_kv, L);

                q = rms_f32(c, ml, q, pre + "self.q_norm.weight", eps);
                k = rms_f32(c, ml, k, pre + "self.k_norm.weight", eps);

                q = ggml_rope_ext(c, q, pos_t, nullptr, head_dim,
                                  GGML_ROPE_TYPE_NEOX, 0, rope_theta,
                                  1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                k = ggml_rope_ext(c, k, pos_t, nullptr, head_dim,
                                  GGML_ROPE_TYPE_NEOX, 0, rope_theta,
                                  1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

                ggml_tensor* q_dlh = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));  // [D, L, H]
                ggml_tensor* k_dlk = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));  // [D, L, KV]
                ggml_tensor* v_dlk = ggml_cont(c, ggml_permute(c, v, 0, 2, 1, 3));  // [D, L, KV]

                ggml_tensor* cache_k = clone_dev_leaf(c, state->self_k[i]);
                ggml_tensor* cache_v = clone_dev_leaf(c, state->self_v[i]);
                ggml_tensor* kc = ggml_set_rows(c, cache_k, k_dlk, pos64_t);
                ggml_tensor* vc = ggml_set_rows(c, cache_v, v_dlk, pos64_t);

                ggml_tensor* k_all = ggml_view_3d(c, kc, head_dim, S_tot, n_kv,
                                                  kc->nb[1], kc->nb[2], 0);
                ggml_tensor* v_all = ggml_view_3d(c, vc, head_dim, S_tot, n_kv,
                                                  vc->nb[1], vc->nb[2], 0);

                // ggml_flash_attn_ext returns [D, H, L] F32 directly
                ggml_tensor* ao = ggml_flash_attn_ext(c, q_dlh, k_all, v_all, cm_t, attn_scale, 0.0f, 0.0f);
                ao = ggml_reshape_2d(c, ao, H_dec, L);
                ao = lin_f32(c, ml, ao, pre + "self.o.weight");
                dh = ggml_add(c, dh, ao);
            }

            // ---- Cross-Attention (precomputed device K/V + FlashAttn) ----
            {
                ggml_tensor* u = rms_f32(c, ml, dh, pre + "cross_norm.weight", eps);
                ggml_tensor* cq = ggml_reshape_3d(c, lin_f32(c, ml, u, pre + "cross.q.weight"),
                                                  head_dim, n_heads, L);
                cq = rms_f32(c, ml, cq, pre + "cross.q_norm.weight", eps);
                ggml_tensor* cq_dlh = ggml_cont(c, ggml_permute(c, cq, 0, 2, 1, 3));

                ggml_tensor* ck_full = clone_dev_leaf(c, state->cross_k[i]);
                ggml_tensor* cv_full = clone_dev_leaf(c, state->cross_v[i]);
                ggml_tensor* ck = ggml_view_3d(c, ck_full, head_dim, T_enc, n_heads,
                                               ck_full->nb[1], ck_full->nb[2], 0);
                ggml_tensor* cv = ggml_view_3d(c, cv_full, head_dim, T_enc, n_heads,
                                               cv_full->nb[1], cv_full->nb[2], 0);

                ggml_tensor* cao = ggml_flash_attn_ext(c, cq_dlh, ck, cv, eam_t, attn_scale, 0.0f, 0.0f);
                cao = ggml_reshape_2d(c, cao, H_dec, L);
                cao = lin_f32(c, ml, cao, pre + "cross.o.weight");
                dh = ggml_add(c, dh, cao);
            }

            // ---- SwiGLU MLP ----
            {
                ggml_tensor* u = rms_f32(c, ml, dh, pre + "ffn_norm.weight", eps);
                ggml_tensor* g = ggml_silu(c, lin_f32(c, ml, u, pre + "ffn.gate.weight"));
                ggml_tensor* v_ff = lin_f32(c, ml, u, pre + "ffn.up.weight");
                ggml_tensor* ff = lin_f32(c, ml, ggml_mul(c, g, v_ff), pre + "ffn.down.weight");
                dh = ggml_add(c, dh, ff);
            }
        }

        dh = rms_f32(c, ml, dh, "dec.final_norm.weight", eps);
        ggml_tensor* proj_in = (L == 1 || all_argmax)
                                   ? dh
                                   : ggml_view_2d(c, dh, H_dec, 1, dh->nb[1], (size_t)(L - 1) * dh->nb[1]);
        // Tied lm_head = dec.embed.weight; return argmax token ID(s) as float (4 bytes each!)
        ggml_tensor* logits = projection_matmul(c, embed_w, proj_in);
        return ggml_cast(c, ggml_argmax(c, logits), GGML_TYPE_F32);
    };

    const ggml_fp16_t zero_h = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf_h = ggml_fp32_to_fp16(-INFINITY);

    // 2. Prefill prompt
    const int L_prompt = (int)prompt_ids.size();
    std::vector<int32_t> prompt_pos(L_prompt);
    std::vector<int64_t> prompt_pos64(L_prompt);
    for (int j = 0; j < L_prompt; ++j) { prompt_pos[j] = j; prompt_pos64[j] = j; }

    std::vector<ggml_fp16_t> causal_mask_f16((size_t)L_prompt * L_prompt, zero_h);
    for (int q_i = 0; q_i < L_prompt; ++q_i) {
        for (int k_i = q_i + 1; k_i < L_prompt; ++k_i) {
            causal_mask_f16[(size_t)q_i * L_prompt + k_i] = ninf_h;
        }
    }

    std::vector<ggml_fp16_t> enc_mask_prefill;
    if (V_enc < T_enc) {
        enc_mask_prefill.resize((size_t)T_enc * L_prompt);
        for (int q_i = 0; q_i < L_prompt; ++q_i) {
            for (int k_i = 0; k_i < T_enc; ++k_i) {
                enc_mask_prefill[(size_t)q_i * T_enc + k_i] = (k_i < V_enc) ? zero_h : ninf_h;
            }
        }
    }

    std::vector<float> argmax_out;
    {
        bool ok = run_graph([&](ggml_context* c) -> ggml_tensor* {
            return build_step_graph(
                c, prompt_ids.data(), prompt_pos.data(), prompt_pos64.data(), L_prompt, 0,
                causal_mask_f16.data(),
                enc_mask_prefill.empty() ? nullptr : enc_mask_prefill.data());
        }, argmax_out);
        if (!ok || argmax_out.empty()) {
            err = "COHERE2 decoder: prompt prefill failed";
            return false;
        }
    }

    // 3. Single-token decode loop using StepAlloc (zero graph re-planning!)
    std::vector<ggml_fp16_t> enc_mask_step;
    if (V_enc < T_enc) {
        enc_mask_step.resize((size_t)T_enc);
        for (int k_i = 0; k_i < T_enc; ++k_i) {
            enc_mask_step[k_i] = (k_i < V_enc) ? zero_h : ninf_h;
        }
    }

    // Reserve StepAlloc for worst-case single-token decode at this T_enc
    const int64_t alloc_key = ((int64_t)T_enc << 1) | (V_enc < T_enc ? 1 : 0);
    if (state->step_alloc.reserved != alloc_key) {
        int32_t dummy_id = 0, dummy_pos = max_len - 1;
        int64_t dummy_pos64 = max_len - 1;
        std::lock_guard<std::recursive_mutex> lk(runtime_mutex());
        backend.reserve_steps(state->step_alloc, alloc_key, [&](ggml_context* c) -> ggml_tensor* {
            return build_step_graph(
                c, &dummy_id, &dummy_pos, &dummy_pos64, 1, max_len - 1,
                nullptr,
                enc_mask_step.empty() ? nullptr : enc_mask_step.data());
        });
    }

    out_tokens.clear();
    if (stats_out) *stats_out = SpeculativeStats{};
    int pos = L_prompt;
    const int32_t eos_id = (int32_t)tc.eos_id;
    const int max_draft = (spec && spec->propose && spec->max_draft > 0) ? spec->max_draft : 0;

    int32_t cur_tok = (int32_t)std::llround(argmax_out[0]);
    std::vector<int32_t> batch_ids;
    std::vector<int32_t> batch_pos;
    std::vector<int64_t> batch_pos64;
    std::vector<ggml_fp16_t> verify_causal;
    std::vector<ggml_fp16_t> verify_enc_mask;

    while (pos < max_len) {
        if (call_abort_requested()) {
            out_tokens.clear();
            err = kCallAbortedError;
            return false;
        }
        if (cur_tok == eos_id) break;
        out_tokens.push_back(cur_tok);

        const int remaining_kv = max_len - pos;
        if (remaining_kv <= 0) break;

        std::vector<int32_t> draft;
        if (max_draft > 0 && remaining_kv > 1) {
            const int cap = std::min(max_draft, remaining_kv - 1);
            draft = spec->propose(out_tokens, cap);
            if ((int)draft.size() > cap) draft.resize((size_t)cap);
            // Filter out invalid token IDs so get_rows never reads out of bounds.
            const int32_t vocab = (int32_t)dc.vocab_size;
            for (size_t i = 0; i < draft.size(); ++i) {
                if (draft[i] < 0 || draft[i] >= vocab) {
                    draft.resize(i);
                    break;
                }
            }
        }

        if (draft.empty()) {
            int32_t cur_pos = pos;
            int64_t cur_pos64 = pos;
            std::lock_guard<std::recursive_mutex> lk(runtime_mutex());
            bool ok = backend.compute_step(
                state->step_alloc,
                [&](ggml_context* c) -> ggml_tensor* {
                    return build_step_graph(
                        c, &cur_tok, &cur_pos, &cur_pos64, 1, cur_pos,
                        nullptr,
                        enc_mask_step.empty() ? nullptr : enc_mask_step.data(),
                        false);
                },
                argmax_out);
            if (!ok || argmax_out.empty()) {
                err = "COHERE2 decoder: decode step failed";
                return false;
            }
            cur_tok = (int32_t)std::llround(argmax_out[0]);
            ++pos;
            if (stats_out) stats_out->single_steps++;
            continue;
        }

        // Batched verification of [cur_tok, draft[0], ..., draft[k-1]].
        const int k = (int)draft.size();
        const int L = 1 + k;
        const int S_tot = pos + L;
        batch_ids.resize((size_t)L);
        batch_pos.resize((size_t)L);
        batch_pos64.resize((size_t)L);
        batch_ids[0] = cur_tok;
        for (int i = 0; i < k; ++i) batch_ids[(size_t)i + 1] = draft[(size_t)i];
        for (int i = 0; i < L; ++i) {
            batch_pos[(size_t)i] = pos + i;
            batch_pos64[(size_t)i] = pos + i;
        }

        verify_causal.assign((size_t)S_tot * (size_t)L, zero_h);
        for (int q_i = 0; q_i < L; ++q_i) {
            for (int k_i = pos + q_i + 1; k_i < S_tot; ++k_i) {
                verify_causal[(size_t)q_i * (size_t)S_tot + (size_t)k_i] = ninf_h;
            }
        }

        const ggml_fp16_t* enc_mask_ptr = nullptr;
        if (V_enc < T_enc) {
            verify_enc_mask.resize((size_t)T_enc * (size_t)L);
            for (int q_i = 0; q_i < L; ++q_i) {
                for (int k_i = 0; k_i < T_enc; ++k_i) {
                    verify_enc_mask[(size_t)q_i * (size_t)T_enc + (size_t)k_i] =
                        (k_i < V_enc) ? zero_h : ninf_h;
                }
            }
            enc_mask_ptr = verify_enc_mask.data();
        }

        bool ok = run_graph([&](ggml_context* c) -> ggml_tensor* {
            return build_step_graph(
                c, batch_ids.data(), batch_pos.data(), batch_pos64.data(),
                L, pos, verify_causal.data(), enc_mask_ptr, true);
        }, argmax_out);
        if (!ok || (int)argmax_out.size() < L) {
            err = "COHERE2 decoder: speculative verify step failed";
            return false;
        }

        int accepted = 0;
        bool hit_eos = false;
        while (accepted < k) {
            const int32_t target = (int32_t)std::llround(argmax_out[(size_t)accepted]);
            if (target == draft[(size_t)accepted]) {
                if (target == eos_id) {
                    hit_eos = true;
                    break;
                }
                out_tokens.push_back(target);
                ++accepted;
            } else {
                break;
            }
        }

        if (stats_out) {
            stats_out->proposed += k;
            stats_out->accepted += accepted;
            stats_out->verify_steps++;
        }

        pos += accepted + 1;
        if (hit_eos) break;
        cur_tok = (int32_t)std::llround(argmax_out[(size_t)accepted]);
    }

    return true;
}

bool run_decoder(const Cohere2Model& model, const EncoderOutput& enc,
                 const std::vector<int32_t>& prompt_ids,
                 std::vector<int32_t>& out_tokens, std::string& err) {
    return run_decoder_impl(model, enc, prompt_ids, nullptr, out_tokens, nullptr, err);
}

bool run_decoder_speculative(const Cohere2Model& model, const EncoderOutput& enc,
                             const std::vector<int32_t>& prompt_ids,
                             const SpeculativeOptions& spec,
                             std::vector<int32_t>& out_tokens,
                             SpeculativeStats& stats, std::string& err) {
    return run_decoder_impl(model, enc, prompt_ids, &spec, out_tokens, &stats, err);
}

}  // namespace starling::ggml::cohere2
