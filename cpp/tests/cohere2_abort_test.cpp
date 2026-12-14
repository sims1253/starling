// Exercise both sides of the mel frontend without loading encoder weights.
#include "cohere2/loader.hpp"
#include "cohere2/tokenizer.hpp"
#include "include/starling_ggml.h"
#include "lib/capi_helpers.hpp"
#include "runtime/call_abort.hpp"

#include <cstdio>
#include <cstring>
#include <memory>

extern "C" char* starling_ggml_cohere2_decode_words(
    void*, const float*, int64_t, starling_ggml_word**, int64_t*, const char**);

int main() {
    using namespace starling::ggml;
    lib::EngineContext<cohere2::Cohere2Model, cohere2::Tokenizer> ctx;
    ctx.model = std::make_unique<cohere2::Cohere2Model>();
    const auto& fe = ctx.model->config.frontend;
    ctx.model->mel_window.resize(fe.n_fft);
    ctx.model->mel_filters.resize(fe.n_mels * (fe.n_fft / 2 + 1));
    float pcm[320] = {};

    for (int checkpoint : {1, 2}) {
        int remaining = checkpoint;
        CallAbortScope scope([](void* p) { return --*static_cast<int*>(p) == 0; }, &remaining);
        const char* err = nullptr;
        starling_ggml_word sentinel{};
        auto* words = &sentinel;
        int64_t count = 1;
        char* text = starling_ggml_cohere2_decode_words(&ctx, pcm, 320, &words, &count, &err);
        if (!scope.fired() || text || words || count != -1 || !err || std::strcmp(err, kCallAbortedError)) {
            std::fprintf(stderr, "FAIL: Cohere cancellation at checkpoint %d\n", checkpoint);
            return 1;
        }
    }
    std::puts("PASS: Cohere cancellation before and after mel returns no partial results");
    return 0;
}
