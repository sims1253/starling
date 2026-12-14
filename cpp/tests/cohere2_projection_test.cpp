// Exercise BF16 projection tiles, the single-token head and generic fallback.
#include "cohere2/bf16.hpp"
#include "runtime/backend.hpp"
#include "runtime/graph.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace starling::ggml;

static bool check(int width, int rows, int frames) {
    std::vector<ggml_bf16_t> weights(width * rows);
    std::vector<float> input(width * frames);
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = ggml_fp32_to_bf16(std::sin(i * 0.173) * 0.2f);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = std::cos(i * 0.139);

    std::vector<float> actual, reference;
    bool ok = run_graph([&](ggml_context* c) {
        const int64_t wn[] = {width, rows}, xn[] = {width, frames};
        auto* w = graph_input_tensor(c, GGML_TYPE_BF16, 2, wn, weights.data(),
                                     weights.size() * sizeof(weights[0]));
        auto* x = graph_input_tensor(c, GGML_TYPE_F32, 2, xn, input.data(),
                                     input.size() * sizeof(input[0]));
        auto* baseline = ggml_mul_mat(c, w, x);
        add_graph_root(baseline);
        capture_graph_output(baseline, &reference);
        return cohere2::projection_matmul(c, w, x);
    }, actual);
    if (!ok || actual.size() != (size_t)rows * frames || actual.size() != reference.size())
        return false;
    for (size_t i = 0; i < actual.size(); ++i) {
        // BFDOT accumulates four FP32 partial sums; ggml can accumulate in double.
        if (!(std::abs(actual[i] - reference[i]) <= 1e-4f)) {
            std::fprintf(stderr, "projection[%zu]: %g vs %g\n", i, actual[i], reference[i]);
            return false;
        }
    }
    return true;
}

int main() {
    set_num_threads(6);
    (void)global_backend();
    for (int frames : {1, 2, 3, 4, 5, 6, 7, 93}) {
        if (!check(768, 28, frames)) return 1;
    }
    if (!check(33, 16, 5) || !check(32, 17, 5)) return 1;
#if defined(__ANDROID__) && defined(__aarch64__)
    const char* path = (getauxval(AT_HWCAP2) & HWCAP2_BF16) ? "arm64-bfdot" : "ggml-fallback";
#else
    const char* path = "ggml-fallback";
#endif
    std::printf("PASS: Cohere BF16 projections match ggml (%s)\n", path);
}
