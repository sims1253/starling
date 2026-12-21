// encoder.cpp — Optimized Cohere Transcribe 2 FastConformer encoder + projector
// + ggml-accelerated alignment heads (CTC word-timestamp + dilated Conv1d
// word-boundary head).
#include "encoder.hpp"

#include "bf16.hpp"
#include "lib/graph_helpers.hpp"
#include "runtime/backend.hpp"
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

int subsampling_step_len(int len, int k, int s, int p) {
    return (len + 2 * p - k) / s + 1;
}

// Persistent device-resident BN-folded depthwise conv weights & biases,
// uploaded once per loaded model so encoder graphs have zero per-call H2D
// copies for depthwise/BatchNorm parameters.
struct EncoderDeviceWeights {
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<ggml_tensor*> dw_w;  // [num_layers], each [K, 1, 1, H_enc] F32
    std::vector<ggml_tensor*> dw_b;  // [num_layers], each [H_enc] F32

    bool init(const Cohere2Model& model, ggml_backend_t backend) {
        const auto& ec = model.config.encoder;
        const int L = (int)ec.num_layers;
        const int H = (int)ec.hidden_size;
        const int K = (int)ec.conv_kernel_size;

        struct ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead() * ((size_t)2 * L + 8),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx = ggml_init(params);
        if (!ctx) return false;

        dw_w.resize(L);
        dw_b.resize(L);
        for (int i = 0; i < L; ++i) {
            dw_w[i] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, K, 1, 1, H);
            dw_b[i] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        }
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) return false;

        for (int i = 0; i < L; ++i) {
            ggml_backend_tensor_set(dw_w[i], model.enc_dw[i].weight.data(), 0,
                                    model.enc_dw[i].weight.size() * sizeof(float));
            ggml_backend_tensor_set(dw_b[i], model.enc_dw[i].bias.data(), 0,
                                    model.enc_dw[i].bias.size() * sizeof(float));
        }
        return true;
    }

    ~EncoderDeviceWeights() {
        if (shutting_down()) return;
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

// Reference a persistent device tensor as a graph leaf in `ctx`.
ggml_tensor* clone_dev_leaf(ggml_context* ctx, ggml_tensor* src) {
    ggml_tensor* t = ggml_new_tensor(ctx, src->type, ggml_n_dims(src), src->ne);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) t->nb[d] = src->nb[d];
    t->buffer = src->buffer;
    t->data = src->data;
    return t;
}

// Fast F32 linear: ggml_mul_mat accepts F32 activations directly against BF16,
// F16, F32, and quantized weights without intermediate BF16 casts.
inline ggml_tensor* linear_f32(ggml_context* c, const ModelLoader& ml, ggml_tensor* x,
                               const std::string& base, bool bias) {
    ggml_tensor* w = lib::weight(c, ml, base + ".weight");
    ggml_tensor* y = projection_matmul(c, w, x);
    if (bias) y = ggml_add(c, y, lib::f32(c, lib::weight(c, ml, base + ".bias")));
    return y;
}

inline ggml_tensor* linear_nobias_f32(ggml_context* c, const ModelLoader& ml,
                                      ggml_tensor* x, const std::string& weight_name) {
    ggml_tensor* w = lib::weight(c, ml, weight_name);
    return projection_matmul(c, w, x);
}

inline ggml_tensor* rms_f32(ggml_context* c, const ModelLoader& ml, ggml_tensor* x,
                            const std::string& weight_name, float eps) {
    ggml_tensor* y = ggml_rms_norm(c, x, eps);
    return ggml_mul(c, y, lib::f32(c, lib::weight(c, ml, weight_name)));
}

// ggml-accelerated word boundary head (projector + 4 dilated Conv1d blocks +
// 2-class classifier). Replaces the scalar host loops with ggml_conv_1d
// (im2col + SIMD/GPU GEMM) and ggml_group_norm.
bool run_word_boundary_head_ggml(
    const Cohere2Model& model,
    const std::vector<float>& enc_layer_out,  // [T_enc, H_enc]
    int T_enc,
    const MelFeatures& mel,
    std::vector<float>& out_logits) {
    const auto& ec = model.config.encoder;
    const auto& ac = model.config.align;
    const int H_enc = (int)ec.hidden_size;
    const int H_aln = (int)ac.hidden_size;
    const int sub_f = (int)ec.subsampling_factor;
    const int T_mel = mel.n_frames;
    const int valid_T = mel.valid_frames;
    const int M = mel.n_mels;
    const int K = (int)ac.kernel_size;

    // Transpose mel [T_mel, M] -> [M, T_mel] on host for ggml_conv_1d input [T_mel, M]
    std::vector<float> mel_tm((size_t)M * T_mel);
    for (int t = 0; t < T_mel; ++t) {
        for (int m = 0; m < M; ++m) {
            mel_tm[(size_t)m * T_mel + t] = mel.data[(size_t)t * M + m];
        }
    }

    std::vector<float> raw_out;
    bool ok = run_graph([&](ggml_context* c) -> ggml_tensor* {
        const ModelLoader& ml = model.loader;

        // 1a. Encoder projection + subframe embeddings -> [H_aln, T_enc * sub_f]
        int64_t enc_ne[2] = {H_enc, T_enc};
        ggml_tensor* enc_in = graph_input_tensor(
            c, GGML_TYPE_F32, 2, enc_ne,
            enc_layer_out.data(), enc_layer_out.size() * sizeof(float));
        ggml_tensor* ep = linear_f32(c, ml, enc_in, "align.enc_proj", true);  // [H_aln, T_enc]
        ggml_tensor* ep_3d = ggml_reshape_3d(c, ep, H_aln, 1, T_enc);
        ggml_tensor* sub_e = lib::f32(c, lib::weight(c, ml, "align.sub"));    // [H_aln, sub_f]
        // Broadcast add: [H_aln, 1, T_enc] + [H_aln, sub_f, 1] -> [H_aln, sub_f, T_enc]
        ggml_tensor* up = ggml_add(c, ggml_repeat(c, ep_3d, ggml_new_tensor_3d(c, GGML_TYPE_F32, H_aln, sub_f, T_enc)),
                                   ggml_reshape_3d(c, sub_e, H_aln, sub_f, 1));
        int T_up = T_enc * sub_f;
        up = ggml_reshape_2d(c, up, H_aln, T_up);
        // Align length to T_mel (pad right with zeros if T_up < T_mel, else slice)
        if (T_up < T_mel) {
            up = ggml_pad(c, up, 0, T_mel - T_up, 0, 0);
        } else if (T_up > T_mel) {
            up = ggml_cont(c, ggml_view_2d(c, up, H_aln, T_mel, up->nb[1], 0));
        }
        // Transpose to [T_mel, H_aln] for Conv1d
        ggml_tensor* h = ggml_cont(c, ggml_transpose(c, up));  // [T_mel, H_aln]

        // 1b. Mel projection: Conv1d(M -> H_aln, k=5, pad=2)
        int64_t mel_ne[2] = {T_mel, M};
        ggml_tensor* mel_in = graph_input_tensor(
            c, GGML_TYPE_F32, 2, mel_ne,
            mel_tm.data(), mel_tm.size() * sizeof(float));
        ggml_tensor* mp_w = ggml_cast(c, lib::weight(c, ml, "align.mel_proj.weight"), GGML_TYPE_F16);
        ggml_tensor* mp_b = lib::f32(c, lib::weight(c, ml, "align.mel_proj.bias"));
        ggml_tensor* mp = ggml_conv_1d(c, mp_w, mel_in, 1, 2, 1);  // [T_mel, H_aln]
        mp = ggml_add(c, mp, ggml_reshape_2d(c, mp_b, 1, H_aln));
        h = ggml_add(c, h, mp);  // [T_mel, H_aln]

        // 2. Dilated residual blocks
        for (size_t bi = 0; bi < ac.dilations.size(); ++bi) {
            const int dil = ac.dilations[bi];
            const std::string pre = "align.blk." + std::to_string(bi) + ".";
            ggml_tensor* nw = lib::f32(c, lib::weight(c, ml, pre + "norm.weight"));
            ggml_tensor* nb = lib::f32(c, lib::weight(c, ml, pre + "norm.bias"));
            ggml_tensor* cw = ggml_cast(c, lib::weight(c, ml, pre + "conv.weight"), GGML_TYPE_F16);
            ggml_tensor* cb = lib::f32(c, lib::weight(c, ml, pre + "conv.bias"));

            // MaskedGroupNorm(1) over valid_T frames, zeroing padded tail
            ggml_tensor* normed = nullptr;
            if (valid_T < T_mel) {
                ggml_tensor* hv = ggml_cont(c, ggml_view_2d(c, h, valid_T, H_aln, h->nb[1], 0));
                ggml_tensor* gn = ggml_group_norm(c, ggml_reshape_4d(c, hv, valid_T, 1, H_aln, 1), 1, 1e-5f);
                gn = ggml_reshape_2d(c, gn, valid_T, H_aln);
                gn = ggml_add(c, ggml_mul(c, gn, ggml_reshape_2d(c, nw, 1, H_aln)),
                              ggml_reshape_2d(c, nb, 1, H_aln));
                normed = ggml_pad(c, gn, T_mel - valid_T, 0, 0, 0);
            } else {
                ggml_tensor* gn = ggml_group_norm(c, ggml_reshape_4d(c, h, T_mel, 1, H_aln, 1), 1, 1e-5f);
                gn = ggml_reshape_2d(c, gn, T_mel, H_aln);
                normed = ggml_add(c, ggml_mul(c, gn, ggml_reshape_2d(c, nw, 1, H_aln)),
                                  ggml_reshape_2d(c, nb, 1, H_aln));
            }

            // Dilated Conv1d(H_aln -> H_aln, k=K, dilation=dil, pad=dil*(K/2)) + SiLU
            ggml_tensor* cv = ggml_conv_1d(c, cw, normed, 1, dil * (K / 2), dil);  // [T_mel, H_aln]
            cv = ggml_add(c, cv, ggml_reshape_2d(c, cb, 1, H_aln));
            cv = ggml_silu(c, cv);

            // Pointwise Conv1d(H_aln -> H_aln, k=1) via mul_mat
            ggml_tensor* cv_ct = ggml_cont(c, ggml_transpose(c, cv));  // [H_aln, T_mel]
            ggml_tensor* pw = linear_f32(c, ml, cv_ct, pre + "pw", true);
            h = ggml_add(c, h, ggml_cont(c, ggml_transpose(c, pw)));
        }

        // 3. Final 2-class classifier -> [2, T_mel]
        ggml_tensor* h_ct = ggml_cont(c, ggml_transpose(c, h));  // [H_aln, T_mel]
        return linear_f32(c, ml, h_ct, "align.out", true);       // [2, T_mel]
    }, raw_out);

    if (!ok) return false;
    out_logits = std::move(raw_out);
    // Mask padded frames >= valid_T to 0
    for (int t = valid_T; t < T_mel; ++t) {
        out_logits[(size_t)t * 2 + 0] = 0.0f;
        out_logits[(size_t)t * 2 + 1] = 0.0f;
    }
    return true;
}

}  // namespace

bool run_encoder(const Cohere2Model& model, const MelFeatures& mel,
                 bool want_alignment, EncoderOutput& out, std::string& err,
                 bool want_ctc_draft) {
    ensure_weights_realized(model.loader);
    const auto& ec = model.config.encoder;
    const auto& dc = model.config.decoder;
    const auto& ac = model.config.align;

    if (mel.n_mels != (int)model.config.frontend.n_mels || mel.n_frames <= 0 ||
        mel.valid_frames <= 0 || mel.valid_frames > mel.n_frames ||
        mel.data.size() != (size_t)mel.n_frames * mel.n_mels) {
        err = "COHERE2 encoder: invalid mel features";
        return false;
    }

    // Lazily upload BN-folded depthwise conv weights once per model
    auto& dev_w = model.loader.cache<EncoderDeviceWeights>();
    if (!dev_w) {
        dev_w = std::make_unique<EncoderDeviceWeights>();
        if (!dev_w->init(model, global_backend().handle())) {
            dev_w.reset();
            err = "COHERE2 encoder: failed to allocate device depthwise weights";
            return false;
        }
    }

    const int F = mel.n_mels;
    const int T = mel.n_frames;
    const int C_sub = (int)ec.subsampling_conv_channels;
    const int H_enc = (int)ec.hidden_size;
    const int n_heads = (int)ec.num_heads;
    const int head_dim = (int)ec.head_dim;
    const int K_conv = (int)ec.conv_kernel_size;
    const int pad_conv = (K_conv - 1) / 2;
    const float eps = ec.rms_norm_eps;
    const float rope_theta = ec.rope_theta;
    const float ffn_scale = ec.ffn_residual_scale;
    const float attn_scale = 1.0f / std::sqrt((float)head_dim);

    const int T1 = subsampling_step_len(T, 3, 2, 1);
    const int T2 = subsampling_step_len(T1, 3, 2, 1);
    const int T3 = subsampling_step_len(T2, 3, 2, 1);
    const int V1 = subsampling_step_len(mel.valid_frames, 3, 2, 1);
    const int V2 = subsampling_step_len(V1, 3, 2, 1);
    const int V3 = subsampling_step_len(V2, 3, 2, 1);

    std::vector<float> mask1(T1), mask2(T2), mask3(T3);
    for (int t = 0; t < T1; ++t) mask1[t] = (t < V1) ? 1.0f : 0.0f;
    for (int t = 0; t < T2; ++t) mask2[t] = (t < V2) ? 1.0f : 0.0f;
    for (int t = 0; t < T3; ++t) mask3[t] = (t < V3) ? 1.0f : 0.0f;

    std::vector<int32_t> pos_ids(T3);
    for (int t = 0; t < T3; ++t) pos_ids[t] = t;

    // F16 attention mask [T3, T3] for ggml_flash_attn_ext (only when V3 < T3)
    std::vector<ggml_fp16_t> attn_mask_f16;
    if (V3 < T3) {
        attn_mask_f16.resize((size_t)T3 * T3);
        const ggml_fp16_t zero_h = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf_h = ggml_fp32_to_fp16(-INFINITY);
        for (int q_i = 0; q_i < T3; ++q_i) {
            for (int k_i = 0; k_i < T3; ++k_i) {
                attn_mask_f16[(size_t)q_i * T3 + k_i] = (k_i < V3) ? zero_h : ninf_h;
            }
        }
    }

    const bool do_align = want_alignment && model.has_alignment_heads;
    const bool do_ctc_draft = !do_align && want_ctc_draft && model.has_alignment_heads;
    std::vector<float> wb_layer_out;
    std::vector<float> ctc_argmax_f32;

    bool ok = run_graph([&](ggml_context* c) -> ggml_tensor* {
        const ModelLoader& ml = model.loader;

        // ---- 1. Subsampler (3 stride-2 stages) ----
        int64_t x_ne[4] = {F, T, 1, 1};
        ggml_tensor* x = graph_input_tensor(c, GGML_TYPE_F32, 4, x_ne,
                                            mel.data.data(),
                                            mel.data.size() * sizeof(float));

        ggml_tensor* m1 = nullptr;
        ggml_tensor* m2 = nullptr;
        ggml_tensor* m3 = nullptr;
        if (V1 < T1) {
            int64_t ne[4] = {1, T1, 1, 1};
            m1 = graph_input_tensor(c, GGML_TYPE_F32, 4, ne, mask1.data(), mask1.size() * sizeof(float));
        }
        if (V2 < T2) {
            int64_t ne[4] = {1, T2, 1, 1};
            m2 = graph_input_tensor(c, GGML_TYPE_F32, 4, ne, mask2.data(), mask2.size() * sizeof(float));
        }
        if (V3 < T3) {
            int64_t ne[4] = {1, T3, 1, 1};
            m3 = graph_input_tensor(c, GGML_TYPE_F32, 4, ne, mask3.data(), mask3.size() * sizeof(float));
        }

        // conv0: full Conv2d(1 -> 256, k=3, s=2, p=1) + bias + mask + SiLU
        ggml_tensor* w0 = lib::f32(c, lib::weight(c, ml, "enc.sub.conv0.weight"));
        ggml_tensor* b0 = lib::f32(c, lib::weight(c, ml, "enc.sub.conv0.bias"));
        x = ggml_conv_2d(c, w0, x, 2, 2, 1, 1, 1, 1);
        x = ggml_add(c, x, ggml_reshape_4d(c, b0, 1, 1, C_sub, 1));
        if (m1) x = ggml_mul(c, x, m1);
        x = ggml_silu(c, x);

        struct SubStage {
            const char* dw_w;
            const char* dw_b;
            const char* pw_w;
            const char* pw_b;
            ggml_tensor* mask;
        };
        const SubStage stages[2] = {
            {"enc.sub.conv2.weight", "enc.sub.conv2.bias",
             "enc.sub.conv3.weight", "enc.sub.conv3.bias", m2},
            {"enc.sub.conv5.weight", "enc.sub.conv5.bias",
             "enc.sub.conv6.weight", "enc.sub.conv6.bias", m3},
        };
        for (int si = 0; si < 2; ++si) {
            const auto& st = stages[si];
            ggml_tensor* dww = lib::f32(c, lib::weight(c, ml, st.dw_w));
            ggml_tensor* dwb = lib::f32(c, lib::weight(c, ml, st.dw_b));
            x = ggml_conv_2d_dw_direct(c, dww, x, 2, 2, 1, 1, 1, 1);
            x = ggml_cont(c, x);
            x = ggml_add(c, x, ggml_reshape_4d(c, dwb, 1, 1, C_sub, 1));
            if (st.mask) x = ggml_mul(c, x, st.mask);

            ggml_tensor* pww = lib::f32(c, lib::weight(c, ml, st.pw_w));
            ggml_tensor* pwb = lib::f32(c, lib::weight(c, ml, st.pw_b));
            x = ggml_conv_2d(c, pww, x, 1, 1, 0, 0, 1, 1);
            x = ggml_add(c, x, ggml_reshape_4d(c, pwb, 1, 1, C_sub, 1));
            if (st.mask) x = ggml_mul(c, x, st.mask);
            x = ggml_silu(c, x);
        }

        // Flatten [F', T3, C_sub, 1] -> [C_sub * F', T3] -> [H_enc, T3]
        const int Fp = (int)x->ne[0];
        ggml_tensor* xp = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));
        ggml_tensor* flat = ggml_reshape_2d(c, xp, (int64_t)C_sub * Fp, T3);
        ggml_tensor* h = linear_f32(c, ml, flat, "enc.sub.out", true);  // [H_enc, T3] F32

        int64_t pos_ne[1] = {T3};
        ggml_tensor* enc_pos = graph_input_tensor(c, GGML_TYPE_I32, 1, pos_ne,
                                                  pos_ids.data(), pos_ids.size() * sizeof(int32_t));
        ggml_tensor* enc_am = nullptr;
        if (!attn_mask_f16.empty()) {
            int64_t am_ne[2] = {T3, T3};
            enc_am = graph_input_tensor(c, GGML_TYPE_F16, 2, am_ne,
                                        attn_mask_f16.data(), attn_mask_f16.size() * sizeof(ggml_fp16_t));
        }
        ggml_tensor* time_mask = nullptr;
        if (V3 < T3) {
            int64_t tm_ne[2] = {1, T3};
            time_mask = graph_input_tensor(c, GGML_TYPE_F32, 2, tm_ne,
                                           mask3.data(), mask3.size() * sizeof(float));
        }

        // ---- 2. Macaron Conformer layers (F32 activations + FlashAttn + BN-folded DW) ----
        for (uint32_t i = 0; i < ec.num_layers; ++i) {
            const std::string pre = "enc.blk." + std::to_string(i) + ".";

            // FFN1: h = h + 0.5 * down(silu(gate(u)) * up(u))
            {
                ggml_tensor* u = rms_f32(c, ml, h, pre + "ffn1_norm.weight", eps);
                ggml_tensor* g = ggml_silu(c, linear_f32(c, ml, u, pre + "ffn1.gate", true));
                ggml_tensor* v = linear_f32(c, ml, u, pre + "ffn1.up", true);
                ggml_tensor* ff = linear_f32(c, ml, ggml_mul(c, g, v), pre + "ffn1.down", true);
                h = ggml_add(c, h, ggml_scale(c, ff, ffn_scale));
            }

            // Self-Attention (bidirectional, QK RMSNorm before RoPE, FlashAttn)
            {
                ggml_tensor* u = rms_f32(c, ml, h, pre + "attn_norm.weight", eps);
                ggml_tensor* q = ggml_reshape_3d(c, linear_nobias_f32(c, ml, u, pre + "attn.q.weight"), head_dim, n_heads, T3);
                ggml_tensor* k = ggml_reshape_3d(c, linear_nobias_f32(c, ml, u, pre + "attn.k.weight"), head_dim, n_heads, T3);
                ggml_tensor* v = ggml_reshape_3d(c, linear_nobias_f32(c, ml, u, pre + "attn.v.weight"), head_dim, n_heads, T3);

                q = rms_f32(c, ml, q, pre + "attn.q_norm.weight", eps);
                k = rms_f32(c, ml, k, pre + "attn.k_norm.weight", eps);

                q = ggml_rope_ext(c, q, enc_pos, nullptr, head_dim,
                                  GGML_ROPE_TYPE_NEOX, 0, rope_theta,
                                  1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                k = ggml_rope_ext(c, k, enc_pos, nullptr, head_dim,
                                  GGML_ROPE_TYPE_NEOX, 0, rope_theta,
                                  1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

                // Permute q, k, v to [D, T3, H] (k, v cast to F16 for ggml_flash_attn_ext)
                ggml_tensor* q_dth = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));
                ggml_tensor* k_dth = ggml_cast(c, ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3)), GGML_TYPE_F16);
                ggml_tensor* v_dth = ggml_cast(c, ggml_cont(c, ggml_permute(c, v, 0, 2, 1, 3)), GGML_TYPE_F16);

                // ggml_flash_attn_ext returns [D, H, T3] directly (no output permute needed!)
                ggml_tensor* ao = ggml_flash_attn_ext(c, q_dth, k_dth, v_dth, enc_am, attn_scale, 0.0f, 0.0f);
                ao = ggml_reshape_2d(c, ao, H_enc, T3);
                ao = linear_f32(c, ml, ao, pre + "attn.o", true);
                h = ggml_add(c, h, ao);
            }

            // Conv Module (pw1 -> GLU -> mask -> BN-folded depthwise -> SiLU -> pw2)
            {
                ggml_tensor* u = rms_f32(c, ml, h, pre + "conv_norm.weight", eps);
                ggml_tensor* pw1 = linear_f32(c, ml, u, pre + "conv.pw1", true);  // [2*H_enc, T3]
                ggml_tensor* a = ggml_view_2d(c, pw1, H_enc, T3, pw1->nb[1], 0);
                ggml_tensor* b = ggml_cont(c, ggml_view_2d(c, pw1, H_enc, T3, pw1->nb[1], (size_t)H_enc * pw1->nb[0]));
                ggml_tensor* glu = ggml_mul(c, a, ggml_sigmoid(c, b));
                if (time_mask) glu = ggml_mul(c, glu, time_mask);

                // BN-folded depthwise Conv1d using persistent device leaves
                ggml_tensor* glu_tc = ggml_cont(c, ggml_transpose(c, glu));  // [T3, H_enc]
                ggml_tensor* glu_4d = ggml_reshape_4d(c, glu_tc, T3, 1, H_enc, 1);
                ggml_tensor* dww = clone_dev_leaf(c, dev_w->dw_w[i]);
                ggml_tensor* dwb = clone_dev_leaf(c, dev_w->dw_b[i]);
                ggml_tensor* dw = ggml_conv_2d_dw_direct(c, dww, glu_4d, 1, 1, pad_conv, 0, 1, 1);
                dw = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, dw, T3, H_enc)));  // [H_enc, T3]
                dw = ggml_silu(c, ggml_add(c, dw, dwb));

                ggml_tensor* conv_out = linear_f32(c, ml, dw, pre + "conv.pw2", true);
                h = ggml_add(c, h, conv_out);
            }

            // FFN2
            {
                ggml_tensor* u = rms_f32(c, ml, h, pre + "ffn2_norm.weight", eps);
                ggml_tensor* g = ggml_silu(c, linear_f32(c, ml, u, pre + "ffn2.gate", true));
                ggml_tensor* v = linear_f32(c, ml, u, pre + "ffn2.up", true);
                ggml_tensor* ff = linear_f32(c, ml, ggml_mul(c, g, v), pre + "ffn2.down", true);
                h = ggml_add(c, h, ggml_scale(c, ff, ffn_scale));
            }

            if (do_align && i == ac.word_timestamp_layer) {
                ggml_tensor* ctc_logits = linear_f32(c, ml, h, "align.ctc", true);
                capture_graph_output(ctc_logits, &out.word_timestamp_logits);
            } else if (do_ctc_draft && i == ac.word_timestamp_layer) {
                // On-device argmax: transfers T3 floats (~1.2 KB) instead of
                // [T3, align_vocab] (~18 MB) when only CTC drafting is needed.
                ggml_tensor* ctc_logits = linear_f32(c, ml, h, "align.ctc", true);
                ggml_tensor* ctc_ids = ggml_cast(c, ggml_argmax(c, ctc_logits), GGML_TYPE_F32);
                capture_graph_output(ctc_ids, &ctc_argmax_f32);
            }
            if (do_align && i == ac.word_boundary_layer) {
                capture_graph_output(h, &wb_layer_out);
            }
        }

        // ---- 3. Final RMSNorm + Multimodal Projector ----
        ggml_tensor* enc_out = rms_f32(c, ml, h, "enc.final_norm.weight", eps);
        return linear_nobias_f32(c, ml, enc_out, "proj.weight");  // [H_dec, T3] F32
    }, out.proj);

    if (!ok) {
        err = "COHERE2 encoder graph execution failed";
        return false;
    }

    out.n_frames = T3;
    out.valid_frames = V3;
    out.hidden_dec = (int)dc.hidden_size;
    out.ctc_argmax_ids.clear();

    if (do_ctc_draft && (int)ctc_argmax_f32.size() >= V3) {
        out.ctc_argmax_ids.resize((size_t)V3);
        for (int t = 0; t < V3; ++t) {
            out.ctc_argmax_ids[(size_t)t] = (int32_t)std::llround(ctc_argmax_f32[(size_t)t]);
        }
    } else if (do_align && !out.word_timestamp_logits.empty() && ac.vocab_size > 0) {
        const size_t V_align = (size_t)ac.vocab_size;
        if (out.word_timestamp_logits.size() >= (size_t)V3 * V_align) {
            out.ctc_argmax_ids.resize((size_t)V3);
            for (int t = 0; t < V3; ++t) {
                const float* row = out.word_timestamp_logits.data() + (size_t)t * V_align;
                int32_t best = 0;
                float best_val = row[0];
                for (size_t v = 1; v < V_align; ++v) {
                    if (row[v] > best_val) {
                        best_val = row[v];
                        best = (int32_t)v;
                    }
                }
                out.ctc_argmax_ids[(size_t)t] = best;
            }
        }
    }

    if (do_align && !wb_layer_out.empty()) {
        out.align_vocab = (int)ac.vocab_size;
        out.mel_frames = T;
        if (!run_word_boundary_head_ggml(model, wb_layer_out, T3, mel, out.word_boundary_logits)) {
            err = "COHERE2 word boundary head graph failed";
            return false;
        }
    }

    return true;
}

}  // namespace starling::ggml::cohere2
