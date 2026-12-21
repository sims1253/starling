// capi_cohere2.cpp — C API entry points for the Cohere Transcribe 2 engine.
#include "alignment.hpp"
#include "ctc_draft.hpp"
#include "decoder.hpp"
#include "encoder.hpp"
#include "loader.hpp"
#include "mel.hpp"
#include "tokenizer.hpp"

#include "lib/capi_helpers.hpp"
#include "runtime/call_abort.hpp"
#include "starling_ggml.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

using Context = starling::ggml::lib::EngineContext<
    starling::ggml::cohere2::Cohere2Model,
    starling::ggml::cohere2::Tokenizer>;

starling::ggml::cohere2::DecodeOptions options_from_env() {
    starling::ggml::cohere2::DecodeOptions opts;
    if (const char* lang = std::getenv("STARLING_COHERE2_LANGUAGE"); lang && *lang) {
        opts.language = lang;
    }
    if (const char* mode = std::getenv("STARLING_COHERE2_MODE"); mode && *mode) {
        opts.mode = mode;
    }
    return opts;
}

bool cohere2_speculative_enabled(int& max_k) {
    max_k = 6;
    // Cohere2's align.ctc head is trained for sparse forced alignment (blank-heavy
    // under greedy argmax), so CTC self-drafting is opt-in via env var; batched
    // speculative verification (`run_decoder_speculative`) is ready for high-hit
    // draft sources such as previous-window / live-preview transcripts.
    const char* env = std::getenv("STARLING_COHERE2_SPECULATIVE");
    if (!env || !*env || std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0) {
        return false;
    }
    if (const char* k_env = std::getenv("STARLING_COHERE2_SPECULATIVE_K"); k_env && *k_env) {
        int parsed = std::atoi(k_env);
        if (parsed >= 1 && parsed <= 16) max_k = parsed;
    }
    return true;
}

char* decode_impl(void* handle, const float* pcm, int64_t n,
                  bool want_words,
                  starling_ggml_word** words_out, int64_t* n_words_out,
                  const char** err_out) {
    if (words_out) *words_out = nullptr;
    if (n_words_out) *n_words_out = -1;

    if (!handle) {
        starling::ggml::lib::report(err_out, "null COHERE2 handle");
        return nullptr;
    }
    auto* ctx = static_cast<Context*>(handle);
    ctx->err.clear();

    try {
        if (n < 0 || (n > 0 && !pcm)) {
            ctx->err = "COHERE2 decode: invalid PCM buffer";
            starling::ggml::lib::report(err_out, ctx->err);
            return nullptr;
        }
        const auto& model = *ctx->model;
        const auto& cfg = model.config;
        if (n == 0 || (uint64_t)n < cfg.frontend.hop_length) {
            char* empty = (char*)std::malloc(1);
            if (!empty) {
                starling::ggml::lib::report(err_out, "out of memory");
                return nullptr;
            }
            empty[0] = '\0';
            if (want_words && n_words_out) *n_words_out = 0;
            if (err_out) *err_out = nullptr;
            return empty;
        }

        const auto opts = options_from_env();
        const auto prompt_ids = starling::ggml::cohere2::build_prompt(cfg, opts);
        const auto chunks = starling::ggml::cohere2::split_audio_chunks_energy(
            pcm, (size_t)n, cfg.frontend);

        std::string full_text;
        std::vector<starling_ggml_word> all_words;
        bool alignment_ok = want_words && model.has_alignment_heads;
        int spec_max_k = 6;
        const bool use_spec = model.has_alignment_heads &&
                              !ctx->tokenizer.align_to_decoder.empty() &&
                              cohere2_speculative_enabled(spec_max_k);

        // Keep partial text and word spans local until every chunk completes.
        const auto aborted = [err_out] {
            if (!starling::ggml::call_abort_requested()) return false;
            starling::ggml::lib::report(err_out, starling::ggml::kCallAbortedError);
            return true;
        };
        const bool timing = std::getenv("STARLING_COHERE2_TIMING") &&
                            std::strcmp(std::getenv("STARLING_COHERE2_TIMING"), "0") != 0;
        for (const auto& [start_s, end_s] : chunks) {
            const size_t chunk_len = end_s - start_s;
            if (chunk_len < cfg.frontend.hop_length) continue;

            if (aborted()) return nullptr;
            const auto t0 = std::chrono::steady_clock::now();
            starling::ggml::cohere2::MelFeatures mel;
            starling::ggml::cohere2::compute_mel(model, pcm + start_s, chunk_len, mel);
            if (mel.valid_frames <= 0) continue;

            if (aborted()) return nullptr;
            const auto t1 = std::chrono::steady_clock::now();
            starling::ggml::cohere2::EncoderOutput enc;
            if (!starling::ggml::cohere2::run_encoder(model, mel, alignment_ok, enc, ctx->err,
                                                      /*want_ctc_draft=*/use_spec)) {
                starling::ggml::lib::report(err_out, ctx->err);
                return nullptr;
            }

            if (aborted()) return nullptr;
            const auto t2 = std::chrono::steady_clock::now();
            std::vector<int32_t> tokens;
            starling::ggml::cohere2::SpeculativeStats spec_stats;
            size_t draft_len = 0;
            bool dec_ok = false;
            if (use_spec && !enc.ctc_argmax_ids.empty()) {
                auto draft_source = starling::ggml::cohere2::collapse_ctc_to_decoder_ids(
                    enc.ctc_argmax_ids, (int32_t)cfg.align.blank_id,
                    ctx->tokenizer.align_to_decoder);
                draft_len = draft_source.size();
                if (!draft_source.empty()) {
                    starling::ggml::cohere2::SpeculativeOptions spec_opts;
                    spec_opts.max_draft = spec_max_k;
                    spec_opts.propose = starling::ggml::cohere2::CtcCopyDrafter(
                        std::move(draft_source), spec_max_k);
                    dec_ok = starling::ggml::cohere2::run_decoder_speculative(
                        model, enc, prompt_ids, spec_opts, tokens, spec_stats, ctx->err);
                } else {
                    dec_ok = starling::ggml::cohere2::run_decoder(
                        model, enc, prompt_ids, tokens, ctx->err);
                }
            } else {
                dec_ok = starling::ggml::cohere2::run_decoder(
                    model, enc, prompt_ids, tokens, ctx->err);
            }
            const auto t3 = std::chrono::steady_clock::now();
            if (timing) {
                auto ms = [](auto a, auto b) {
                    return std::chrono::duration<double, std::milli>(b - a).count();
                };
                std::fprintf(stderr,
                    "[cohere2] mel=%.1fms enc=%.1fms dec=%.1fms tok=%zu "
                    "has_align=%d use_spec=%d ctc_frames=%zu draft=%zu "
                    "accept=%d/%d vsteps=%d ssteps=%d\n",
                    ms(t0, t1), ms(t1, t2), ms(t2, t3), tokens.size(),
                    (int)model.has_alignment_heads, (int)use_spec,
                    enc.ctc_argmax_ids.size(), draft_len,
                    spec_stats.accepted, spec_stats.proposed,
                    spec_stats.verify_steps, spec_stats.single_steps);
            }
            if (!dec_ok) {
                starling::ggml::lib::report(err_out, ctx->err);
                return nullptr;
            }

            std::vector<std::pair<int32_t, int32_t>> piece_spans;
            std::string chunk_text = ctx->tokenizer.decode_with_spans(tokens, piece_spans);
            if (chunk_text.empty()) continue;

            if (!full_text.empty()) full_text.push_back(' ');
            const int32_t text_offset = (int32_t)full_text.size();
            full_text += chunk_text;

            if (alignment_ok) {
                if (aborted()) return nullptr;
                const float chunk_offset_sec = (float)start_s / (float)cfg.frontend.sample_rate;
                const float chunk_dur_sec = (float)chunk_len / (float)cfg.frontend.sample_rate;
                if (!starling::ggml::cohere2::align_chunk_words(
                        model, ctx->tokenizer, enc, chunk_text, piece_spans, opts.language,
                        text_offset, chunk_offset_sec, chunk_dur_sec, all_words)) {
                    alignment_ok = false;
                    all_words.clear();
                }
            }
        }

        if (aborted()) return nullptr;
        char* res = (char*)std::malloc(full_text.size() + 1);
        if (!res) {
            starling::ggml::lib::report(err_out, "out of memory");
            return nullptr;
        }
        std::memcpy(res, full_text.data(), full_text.size() + 1);

        if (want_words && words_out && n_words_out) {
            if (!alignment_ok) {
                *words_out = nullptr;
                *n_words_out = -1;
            } else if (all_words.empty()) {
                *words_out = nullptr;
                *n_words_out = 0;
            } else {
                auto* arr = (starling_ggml_word*)std::malloc(
                    all_words.size() * sizeof(starling_ggml_word));
                if (!arr) {
                    std::free(res);
                    starling::ggml::lib::report(err_out, "out of memory");
                    return nullptr;
                }
                std::memcpy(arr, all_words.data(), all_words.size() * sizeof(starling_ggml_word));
                *words_out = arr;
                *n_words_out = (int64_t)all_words.size();
            }
        }

        if (err_out) *err_out = nullptr;
        return res;
    } catch (const std::exception& e) {
        ctx->err = e.what();
        starling::ggml::lib::report(err_out, ctx->err);
        return nullptr;
    } catch (...) {
        ctx->err = "unknown exception in COHERE2 decode";
        starling::ggml::lib::report(err_out, ctx->err);
        return nullptr;
    }
}

}  // namespace

extern "C" {

void* starling_ggml_cohere2_load(const char* gguf_path, const char** err_out) {
    return starling::ggml::lib::load_engine<Context>(gguf_path, "COHERE2", err_out);
}

void starling_ggml_cohere2_free(void* handle) {
    delete static_cast<Context*>(handle);
}

char* starling_ggml_cohere2_decode(void* handle, const float* pcm, int64_t n,
                                   const char** err_out) {
    return decode_impl(handle, pcm, n, false, nullptr, nullptr, err_out);
}

char* starling_ggml_cohere2_decode_words(void* handle, const float* pcm, int64_t n,
                                         starling_ggml_word** words, int64_t* n_words,
                                         const char** err_out) {
    return decode_impl(handle, pcm, n, true, words, n_words, err_out);
}

}  // extern "C"
