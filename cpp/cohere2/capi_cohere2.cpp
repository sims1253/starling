// capi_cohere2.cpp — C API entry points for the Cohere Transcribe 2 engine.
#include "alignment.hpp"
#include "decoder.hpp"
#include "encoder.hpp"
#include "loader.hpp"
#include "mel.hpp"
#include "tokenizer.hpp"

#include "lib/capi_helpers.hpp"
#include "runtime/call_abort.hpp"
#include "starling_ggml.h"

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

        // Keep partial text and word spans local until every chunk completes.
        const auto aborted = [err_out] {
            if (!starling::ggml::call_abort_requested()) return false;
            starling::ggml::lib::report(err_out, starling::ggml::kCallAbortedError);
            return true;
        };
        for (const auto& [start_s, end_s] : chunks) {
            const size_t chunk_len = end_s - start_s;
            if (chunk_len < cfg.frontend.hop_length) continue;

            if (aborted()) return nullptr;
            starling::ggml::cohere2::MelFeatures mel;
            starling::ggml::cohere2::compute_mel(model, pcm + start_s, chunk_len, mel);
            if (mel.valid_frames <= 0) continue;

            if (aborted()) return nullptr;
            starling::ggml::cohere2::EncoderOutput enc;
            if (!starling::ggml::cohere2::run_encoder(model, mel, alignment_ok, enc, ctx->err)) {
                starling::ggml::lib::report(err_out, ctx->err);
                return nullptr;
            }

            if (aborted()) return nullptr;
            std::vector<int32_t> tokens;
            if (!starling::ggml::cohere2::run_decoder(model, enc, prompt_ids, tokens, ctx->err)) {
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
