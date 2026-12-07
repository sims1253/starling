// loader.cpp — load and validate a Cohere Transcribe 2 GGUF checkpoint.
#include "loader.hpp"

#include "lib/graph_helpers.hpp"
#include "lib/loader_kit.hpp"

#include <cmath>
#include <string>

namespace starling::ggml::cohere2 {

bool Cohere2Model::load(const std::string& gguf_path, std::string& err) {
    if (!loader.load(gguf_path.c_str())) {
        err = loader.last_error();
        return false;
    }

    if (!lib::check_gguf_header(loader, "cohere2", "COHERE2",
                                {"bf16_exact", "quantized"}, err)) {
        return false;
    }

    auto U = [&](const char* k, uint32_t d, uint32_t& out) {
        return lib::u32(loader, k, d, out, err);
    };

    // Frontend
    auto& fe = config.frontend;
    if (!U("cohere2.frontend.sample_rate", 16000, fe.sample_rate) ||
        !U("cohere2.frontend.n_fft", 512, fe.n_fft) ||
        !U("cohere2.frontend.win_length", 400, fe.win_length) ||
        !U("cohere2.frontend.hop_length", 160, fe.hop_length) ||
        !U("cohere2.frontend.n_mels", 128, fe.n_mels) ||
        !U("cohere2.frontend.min_energy_window_samples", 1600, fe.min_energy_window_samples)) {
        return false;
    }
    fe.preemphasis = lib::f32(loader, "cohere2.frontend.preemphasis", 0.97f);
    fe.log_zero_guard = lib::f32(loader, "cohere2.frontend.log_zero_guard", 5.960464477539063e-08f);
    fe.dither = lib::f32(loader, "cohere2.frontend.dither", 0.0f);
    fe.max_audio_clip_s = lib::f32(loader, "cohere2.frontend.max_audio_clip_s", 35.0f);
    fe.overlap_chunk_second = lib::f32(loader, "cohere2.frontend.overlap_chunk_second", 5.0f);

    // Encoder
    auto& ec = config.encoder;
    if (!U("cohere2.enc.hidden_size", 768, ec.hidden_size) ||
        !U("cohere2.enc.num_layers", 24, ec.num_layers) ||
        !U("cohere2.enc.num_heads", 8, ec.num_heads) ||
        !U("cohere2.enc.head_dim", 96, ec.head_dim) ||
        !U("cohere2.enc.intermediate_size", 2304, ec.intermediate_size) ||
        !U("cohere2.enc.conv_kernel_size", 9, ec.conv_kernel_size) ||
        !U("cohere2.enc.subsampling_factor", 8, ec.subsampling_factor) ||
        !U("cohere2.enc.subsampling_conv_channels", 256, ec.subsampling_conv_channels) ||
        !U("cohere2.enc.subsampling_conv_kernel_size", 3, ec.subsampling_conv_kernel_size) ||
        !U("cohere2.enc.subsampling_conv_stride", 2, ec.subsampling_conv_stride)) {
        return false;
    }
    ec.rms_norm_eps = lib::f32(loader, "cohere2.enc.rms_norm_eps", 2.44140625e-10f);
    ec.rope_theta = lib::f32(loader, "cohere2.enc.rope_theta", 10000.0f);
    ec.ffn_residual_scale = lib::f32(loader, "cohere2.enc.ffn_residual_scale", 0.5f);

    // Decoder
    auto& dc = config.decoder;
    if (!U("cohere2.dec.vocab_size", 16384, dc.vocab_size) ||
        !U("cohere2.dec.hidden_size", 1024, dc.hidden_size) ||
        !U("cohere2.dec.num_layers", 4, dc.num_layers) ||
        !U("cohere2.dec.num_heads", 8, dc.num_heads) ||
        !U("cohere2.dec.num_kv_heads", 4, dc.num_kv_heads) ||
        !U("cohere2.dec.head_dim", 128, dc.head_dim) ||
        !U("cohere2.dec.intermediate_size", 3072, dc.intermediate_size) ||
        !U("cohere2.dec.max_position_embeddings", 4096, dc.max_position_embeddings) ||
        !U("cohere2.dec.max_length", 512, dc.max_length)) {
        return false;
    }
    dc.rms_norm_eps = lib::f32(loader, "cohere2.dec.rms_norm_eps", 2.44140625e-10f);
    dc.rope_theta = lib::f32(loader, "cohere2.dec.rope_theta", 10000.0f);

    // Alignment
    auto& ac = config.align;
    if (!U("cohere2.align.word_timestamp_layer", 8, ac.word_timestamp_layer) ||
        !U("cohere2.align.vocab_size", 14965, ac.vocab_size) ||
        !U("cohere2.align.word_boundary_layer", 18, ac.word_boundary_layer) ||
        !U("cohere2.align.hidden_size", 256, ac.hidden_size) ||
        !U("cohere2.align.kernel_size", 5, ac.kernel_size) ||
        !U("cohere2.align.boundary_window_frames", 48, ac.boundary_window_frames) ||
        !U("cohere2.align.boundary_min_duration_frames", 6, ac.boundary_min_duration_frames) ||
        !U("cohere2.align.blank_id", 0, ac.blank_id)) {
        return false;
    }
    ac.boundary_penalty = lib::f32(loader, "cohere2.align.boundary_penalty", 0.05f);
    if (std::vector<int64_t> dils; loader.kv_arr_int("cohere2.align.dilations", dils) && !dils.empty()) {
        ac.dilations.clear();
        for (int64_t v : dils) ac.dilations.push_back((int32_t)v);
    }

    // Tokens
    auto& tc = config.tokens;
    if (!U("cohere2.token.pad_id", 2, tc.pad_id) ||
        !U("cohere2.token.eos_id", 3, tc.eos_id) ||
        !U("cohere2.token.bos_id", 4, tc.bos_id) ||
        !U("cohere2.token.decoder_start_id", 13764, tc.decoder_start_id) ||
        !U("cohere2.token.startofcontext_id", 7, tc.startofcontext_id) ||
        !U("cohere2.token.pnc_id", 5, tc.pnc_id) ||
        !U("cohere2.token.nopnc_id", 6, tc.nopnc_id) ||
        !U("cohere2.token.verbatim_id", 221, tc.verbatim_id) ||
        !U("cohere2.token.clean_id", 222, tc.clean_id) ||
        !U("cohere2.token.unklang_id", 21, tc.unklang_id)) {
        return false;
    }
    if (std::vector<int64_t> pd; loader.kv_arr_int("cohere2.prompt_default", pd) && !pd.empty()) {
        tc.prompt_default.clear();
        for (int64_t v : pd) tc.prompt_default.push_back((int32_t)v);
    } else {
        tc.prompt_default = {
            (int32_t)tc.decoder_start_id, (int32_t)tc.startofcontext_id,
            (int32_t)tc.bos_id, (int32_t)tc.pnc_id,
            (int32_t)tc.verbatim_id, (int32_t)tc.unklang_id,
        };
    }
    loader.kv_arr_str("cohere2.lang_codes", tc.lang_codes);
    if (std::vector<int64_t> lids; loader.kv_arr_int("cohere2.lang_ids", lids)) {
        tc.lang_ids.clear();
        for (int64_t v : lids) tc.lang_ids.push_back((int32_t)v);
    }

    // Basic dimension sanity checks
    if (fe.sample_rate != 16000 || fe.n_fft == 0 || fe.win_length == 0 ||
        fe.win_length > fe.n_fft || fe.hop_length == 0 || fe.n_mels == 0) {
        err = "COHERE2 GGUF has invalid frontend parameters";
        return false;
    }
    if (ec.hidden_size == 0 || ec.num_layers == 0 || ec.num_heads == 0 ||
        ec.num_heads * ec.head_dim != ec.hidden_size ||
        ec.subsampling_factor != 8 || ec.subsampling_conv_stride != 2 ||
        ec.subsampling_conv_kernel_size != 3) {
        err = "COHERE2 GGUF has invalid encoder dimensions";
        return false;
    }
    if (dc.hidden_size == 0 || dc.num_layers == 0 || dc.num_heads == 0 ||
        dc.num_kv_heads == 0 || dc.num_heads % dc.num_kv_heads != 0 ||
        dc.num_heads * dc.head_dim != dc.hidden_size || dc.vocab_size == 0) {
        err = "COHERE2 GGUF has invalid decoder dimensions";
        return false;
    }

    // Validate key tensor shapes
    const int64_t n_bins = (int64_t)(fe.n_fft / 2 + 1);
    const int64_t H_enc = ec.hidden_size;
    const int64_t H_dec = dc.hidden_size;
    const int64_t C_sub = ec.subsampling_conv_channels;
    const int64_t F_sub = fe.n_mels / ec.subsampling_factor;
    if (!lib::shape_eq(loader, "COHERE2", "audio.mel_filters", {n_bins, (int64_t)fe.n_mels}, err) ||
        !lib::shape_eq(loader, "COHERE2", "audio.mel_window", {(int64_t)fe.win_length}, err) ||
        !lib::shape_eq(loader, "COHERE2", "enc.sub.out.weight", {C_sub * F_sub, H_enc}, err) ||
        !lib::shape_eq(loader, "COHERE2", "enc.final_norm.weight", {H_enc}, err) ||
        !lib::shape_eq(loader, "COHERE2", "proj.weight", {H_enc, H_dec}, err) ||
        !lib::shape_eq(loader, "COHERE2", "dec.embed.weight", {H_dec, (int64_t)dc.vocab_size}, err) ||
        !lib::shape_eq(loader, "COHERE2", "dec.final_norm.weight", {H_dec}, err)) {
        return false;
    }

    // Load frontend tensors to host
    mel_filters = lib::read_f32(loader, "audio.mel_filters");
    std::vector<float> win_raw = lib::read_f32(loader, "audio.mel_window");
    mel_window.assign(fe.n_fft, 0.0f);
    const size_t pad_off = (fe.n_fft - fe.win_length) / 2;
    for (uint32_t i = 0; i < fe.win_length; ++i) {
        mel_window[pad_off + i] = win_raw[i];
    }

    // Precompute BN-folded encoder depthwise Conv1d weights and bias in F32:
    //   scale = g / sqrt(var + 1e-5), shift = b - mean * scale
    //   folded_w[c, k] = dw_w[c, k] * scale[c]
    //   folded_b[c]    = dw_b[c] * scale[c] + shift[c]
    enc_dw.resize(ec.num_layers);
    const uint32_t K = ec.conv_kernel_size;
    for (uint32_t i = 0; i < ec.num_layers; ++i) {
        const std::string pre = "enc.blk." + std::to_string(i) + ".";
        if (!lib::require(loader, pre + "conv.dw.weight", "COHERE2", err) ||
            !lib::require(loader, pre + "conv.dw.bias", "COHERE2", err) ||
            !lib::require(loader, pre + "conv.bn.weight", "COHERE2", err) ||
            !lib::require(loader, pre + "conv.bn.bias", "COHERE2", err) ||
            !lib::require(loader, pre + "conv.bn.mean", "COHERE2", err) ||
            !lib::require(loader, pre + "conv.bn.var", "COHERE2", err)) {
            return false;
        }
        auto dww = lib::read_f32(loader, (pre + "conv.dw.weight").c_str());
        auto dwb = lib::read_f32(loader, (pre + "conv.dw.bias").c_str());
        auto g = lib::read_f32(loader, (pre + "conv.bn.weight").c_str());
        auto b = lib::read_f32(loader, (pre + "conv.bn.bias").c_str());
        auto m = lib::read_f32(loader, (pre + "conv.bn.mean").c_str());
        auto v = lib::read_f32(loader, (pre + "conv.bn.var").c_str());
        auto& fd = enc_dw[i];
        fd.weight.resize((size_t)ec.hidden_size * K);
        fd.bias.resize(ec.hidden_size);
        for (uint32_t c = 0; c < ec.hidden_size; ++c) {
            float sc = g[c] / std::sqrt(v[c] + 1e-5f);
            float sh = b[c] - m[c] * sc;
            fd.bias[c] = dwb[c] * sc + sh;
            for (uint32_t k = 0; k < K; ++k) {
                fd.weight[(size_t)c * K + k] = dww[(size_t)c * K + k] * sc;
            }
        }
    }

    // Check optional alignment heads
    has_alignment_heads = (loader.tensor("align.ctc.weight") != nullptr &&
                           loader.tensor("align.out.weight") != nullptr);

    return true;
}

}  // namespace starling::ggml::cohere2
