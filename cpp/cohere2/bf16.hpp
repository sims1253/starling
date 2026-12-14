#pragma once

#include "ggml.h"

#if defined(__ANDROID__) && defined(__aarch64__)
#include "runtime/backend.hpp"
#include "runtime/graph.hpp"
#include "ggml-cpu.h"
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace starling::ggml::cohere2 {

#if defined(__ANDROID__) && defined(__aarch64__)
namespace detail {

// ggml's generic Arm BF16 dot is scalar. Reuse four weight rows across
// several frames, keeping the partial sums in registers until reduction.
template <int Frames>
__attribute__((target("bf16"))) inline void dot_tile(const bfloat16_t* w, const bfloat16_t* x,
                                                     float* out, int64_t k, int64_t stride) {
    float32x4_t sums[Frames][4] = {};
    for (int64_t i = 0; i < k; i += 8) {
        bfloat16x8_t weights[4];
        for (int j = 0; j < 4; ++j)
            weights[j] = vld1q_bf16(w + j * k + i);
        for (int t = 0; t < Frames; ++t) {
            auto a = vld1q_bf16(x + t * k + i);
            for (int j = 0; j < 4; ++j)
                sums[t][j] = vbfdotq_f32(sums[t][j], weights[j], a);
        }
    }
    for (int t = 0; t < Frames; ++t)
        for (int j = 0; j < 4; ++j)
            out[t * stride + j] = vaddvq_f32(sums[t][j]);
}

inline void bf16_matmul(ggml_tensor* dst, int ith, int nth, void*) {
    const auto* w = static_cast<const bfloat16_t*>(dst->src[0]->data);
    const auto* x = static_cast<const bfloat16_t*>(dst->src[1]->data);
    auto* out = static_cast<float*>(dst->data);
    const int64_t k = dst->src[0]->ne[0], rows = dst->ne[0], frames = dst->ne[1];
    const int64_t begin = (rows / 4 * ith / nth) * 4;
    const int64_t end = (rows / 4 * (ith + 1) / nth) * 4;
    for (int64_t r = begin; r < end; r += 4) {
        int64_t t = 0;
        for (; t + 4 <= frames; t += 4)
            dot_tile<4>(w + r * k, x + t * k, out + t * rows + r, k, rows);
        for (; t < frames; ++t)
            dot_tile<1>(w + r * k, x + t * k, out + t * rows + r, k, rows);
    }
}
} // namespace detail
#endif

inline ggml_tensor* projection_matmul(ggml_context* c, ggml_tensor* w, ggml_tensor* x) {
#if defined(__ANDROID__) && defined(__aarch64__)
    static const bool bf16 = (getauxval(AT_HWCAP2) & HWCAP2_BF16) != 0;
    if (bf16 && w->type == GGML_TYPE_BF16 && x->type == GGML_TYPE_F32 && ggml_is_matrix(w) &&
        ggml_is_matrix(x) && ggml_is_contiguous(w) && w->ne[0] == x->ne[0] && w->ne[0] % 8 == 0 &&
        w->ne[1] % 4 == 0 && ggml_backend_is_cpu(global_backend().handle())) {
        ggml_tensor* args[] = {w, ggml_cast(c, x, GGML_TYPE_BF16)};
        return ggml_custom_4d(c, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, 1, args, 2, detail::bf16_matmul,
                              GGML_N_TASKS_MAX, nullptr);
    }
#endif
    return ggml_mul_mat(c, w, x);
}

} // namespace starling::ggml::cohere2
