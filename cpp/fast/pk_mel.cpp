// pk_mel.cpp — see pk_mel.hpp.

#include "pk_mel.hpp"

#include "parakeet/mel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace starling::fast {

PkMel::PkMel(const ggml::parakeet::MelConstants& c)
    : n_fft_(c.n_fft), hop_(c.hop_length), n_mels_(c.n_mels), n_bins_(c.n_bins),
      preemph_(c.preemph), guard_(c.log_zero_guard), mag_power_(c.mag_power),
      per_feature_(c.normalize == "per_feature"), window_(c.window), fb_(c.filterbank) {
    const int M = (int)(n_fft_ / 2);
    // Bit reversal for the half-size (M = n_fft / 2) complex FFT.
    bitrev_half_.resize((size_t)M);
    for (int i = 0; i < M; ++i) bitrev_half_[(size_t)i] = (uint32_t)i;
    for (int i = 1, j = 0; i < M; ++i) {
        int bit = M >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(bitrev_half_[(size_t)i], bitrev_half_[(size_t)j]);
    }
    // Twiddle factors for the M-point complex FFT.
    for (int len = 2; len <= M; len <<= 1) {
        const double ang = -2.0 * M_PI / len;
        for (int k = 0; k < len / 2; ++k) {
            tw_re_.push_back((float)std::cos(ang * k));
            tw_im_.push_back((float)std::sin(ang * k));
        }
    }
    // Unpack twiddles W_N^k = exp(-i * 2*pi*k / N) for k = 0..M/2.
    const int half_m = M / 2;
    unpack_re_.resize((size_t)half_m + 1);
    unpack_im_.resize((size_t)half_m + 1);
    for (int k = 0; k <= half_m; ++k) {
        const double ang = -2.0 * M_PI * k / (double)n_fft_;
        unpack_re_[(size_t)k] = (float)std::cos(ang);
        unpack_im_[(size_t)k] = (float)std::sin(ang);
    }
    fb_lo_.assign(n_mels_, 0);
    fb_hi_.assign(n_mels_, 0);
    for (uint32_t m = 0; m < n_mels_; ++m) {
        const float* row = &fb_[(size_t)m * n_bins_];
        uint32_t lo = n_bins_, hi = 0;
        for (uint32_t b = 0; b < n_bins_; ++b)
            if (row[b] != 0.0f) { lo = std::min(lo, b); hi = b + 1; }
        fb_lo_[m] = lo < hi ? lo : 0;
        fb_hi_[m] = hi;
    }
}

void PkMel::compute(const float* pcm, size_t S, std::vector<float>& feats, int& out_T) const {
    const size_t pad = n_fft_ / 2;
    const size_t T = 1 + S / hop_;
    out_T = (int)T;

    // Preemphasis into a zero-padded float buffer.
    std::vector<float> padded(S + n_fft_, 0.0f);
    if (S > 0) {
        const float pre = (float)preemph_;
        padded[pad] = pcm[0];
        size_t t = 1;
#if defined(__aarch64__)
        const float32x4_t vpre = vdupq_n_f32(pre);
        for (; t + 4 <= S; t += 4) {
            const float32x4_t cur = vld1q_f32(pcm + t);
            const float32x4_t prev = vld1q_f32(pcm + t - 1);
            vst1q_f32(padded.data() + pad + t, vmlsq_f32(cur, prev, vpre));
        }
#endif
        for (; t < S; ++t) padded[pad + t] = pcm[t] - pre * pcm[t - 1];
    }

    feats.resize(T * n_mels_);
    const int M = (int)(n_fft_ / 2);
    const int half_m = M / 2;
    const bool sq_power = (mag_power_ == 2.0);
    const float guard_f = (float)guard_;
    const float* win = window_.data();
    const uint32_t* br = bitrev_half_.data();
    const float* tw_r = tw_re_.data();
    const float* tw_i = tw_im_.data();
    const float* up_r = unpack_re_.data();
    const float* up_i = unpack_im_.data();

    size_t t = 0;
#if defined(__aarch64__)
    if (sq_power && M >= 2) {
        // Process 4 frames in parallel in NEON lanes (zero cross-lane shuffles).
        std::vector<float32x4_t> re4((size_t)M), im4((size_t)M);
        std::vector<float32x4_t> pow4(n_bins_);
        const float32x4_t vhalf = vdupq_n_f32(0.5f);
        const float32x4_t vguard = vdupq_n_f32(guard_f);

        for (; t + 4 <= T; t += 4) {
            const float* s0 = padded.data() + (t + 0) * hop_;
            const float* s1 = padded.data() + (t + 1) * hop_;
            const float* s2 = padded.data() + (t + 2) * hop_;
            const float* s3 = padded.data() + (t + 3) * hop_;

            // Pack even samples into re4, odd samples into im4, bit-reversed.
            for (int k = 0; k < M; ++k) {
                const uint32_t dst = br[k];
                const int e = 2 * k;
                const float we = win[e], wo = win[e + 1];
                float ev[4] = {s0[e] * we, s1[e] * we, s2[e] * we, s3[e] * we};
                float od[4] = {s0[e + 1] * wo, s1[e + 1] * wo, s2[e + 1] * wo, s3[e + 1] * wo};
                re4[dst] = vld1q_f32(ev);
                im4[dst] = vld1q_f32(od);
            }

            // M-point complex FFT across 4 frames simultaneously.
            size_t tw = 0;
            for (int len = 2; len <= M; len <<= 1) {
                const int half = len / 2;
                for (int i = 0; i < M; i += len) {
                    for (int k = 0; k < half; ++k) {
                        const float32x4_t cr = vdupq_n_f32(tw_r[tw + k]);
                        const float32x4_t ci = vdupq_n_f32(tw_i[tw + k]);
                        const int u = i + k, v = u + half;
                        const float32x4_t rv = re4[v], iv = im4[v];
                        const float32x4_t tr = vmlsq_f32(vmulq_f32(cr, rv), ci, iv);
                        const float32x4_t ti = vmlaq_f32(vmulq_f32(cr, iv), ci, rv);
                        const float32x4_t ru = re4[u], iu = im4[u];
                        re4[v] = vsubq_f32(ru, tr);
                        im4[v] = vsubq_f32(iu, ti);
                        re4[u] = vaddq_f32(ru, tr);
                        im4[u] = vaddq_f32(iu, ti);
                    }
                }
                tw += (size_t)half;
            }

            // Unpack real FFT bins 0..M and compute power = re^2 + im^2.
            {
                const float32x4_t z0r = re4[0], z0i = im4[0];
                const float32x4_t dc = vaddq_f32(z0r, z0i);
                const float32x4_t ny = vsubq_f32(z0r, z0i);
                pow4[0] = vmulq_f32(dc, dc);
                if ((uint32_t)M < n_bins_) pow4[(size_t)M] = vmulq_f32(ny, ny);
            }
            for (int k = 1; k <= half_m; ++k) {
                const int j = M - k;
                const float32x4_t zkr = re4[k], zki = im4[k];
                const float32x4_t zjr = re4[j], zji = im4[j];
                const float32x4_t ar = vmulq_f32(vhalf, vaddq_f32(zkr, zjr));
                const float32x4_t ai = vmulq_f32(vhalf, vsubq_f32(zki, zji));
                const float32x4_t br_v = vmulq_f32(vhalf, vaddq_f32(zki, zji));
                const float32x4_t bi_v = vmulq_f32(vhalf, vsubq_f32(zjr, zkr));
                const float32x4_t wr = vdupq_n_f32(up_r[k]);
                const float32x4_t wi = vdupq_n_f32(up_i[k]);
                const float32x4_t tr = vmlsq_f32(vmulq_f32(wr, br_v), wi, bi_v);
                const float32x4_t ti = vmlaq_f32(vmulq_f32(wr, bi_v), wi, br_v);
                const float32x4_t xkr = vaddq_f32(ar, tr);
                const float32x4_t xki = vaddq_f32(ai, ti);
                pow4[(size_t)k] = vmlaq_f32(vmulq_f32(xkr, xkr), xki, xki);
                if (j != k && (uint32_t)j < n_bins_) {
                    const float32x4_t xjr = vsubq_f32(ar, tr);
                    const float32x4_t xji = vsubq_f32(ti, ai);
                    pow4[(size_t)j] = vmlaq_f32(vmulq_f32(xjr, xjr), xji, xji);
                }
            }

            // Apply sparse triangular filterbank across the 4 frames.
            float* out0 = &feats[(t + 0) * n_mels_];
            float* out1 = &feats[(t + 1) * n_mels_];
            float* out2 = &feats[(t + 2) * n_mels_];
            float* out3 = &feats[(t + 3) * n_mels_];
            for (uint32_t mm = 0; mm < n_mels_; ++mm) {
                const float* row = &fb_[(size_t)mm * n_bins_];
                float32x4_t acc = vguard;
                const uint32_t lo = fb_lo_[mm], hi = fb_hi_[mm];
                for (uint32_t b = lo; b < hi; ++b) {
                    acc = vmlaq_n_f32(acc, pow4[b], row[b]);
                }
                float vals[4];
                vst1q_f32(vals, acc);
                out0[mm] = std::log(vals[0]);
                out1[mm] = std::log(vals[1]);
                out2[mm] = std::log(vals[2]);
                out3[mm] = std::log(vals[3]);
            }
        }
    }
#endif

    // Scalar half-size real-FFT path (tail frames or non-ARM64 / non-square power).
    if (t < T) {
        std::vector<float> re((size_t)M), im((size_t)M), power(n_bins_);
        for (; t < T; ++t) {
            const float* src = padded.data() + t * hop_;
            for (int k = 0; k < M; ++k) {
                const uint32_t dst = br[k];
                re[dst] = src[2 * k] * win[2 * k];
                im[dst] = src[2 * k + 1] * win[2 * k + 1];
            }
            size_t tw = 0;
            for (int len = 2; len <= M; len <<= 1) {
                const int half = len / 2;
                for (int i = 0; i < M; i += len) {
                    for (int k = 0; k < half; ++k) {
                        const float cr = tw_r[tw + k], ci = tw_i[tw + k];
                        const int u = i + k, v = u + half;
                        const float tr = cr * re[v] - ci * im[v];
                        const float ti = cr * im[v] + ci * re[v];
                        re[v] = re[u] - tr;
                        im[v] = im[u] - ti;
                        re[u] = re[u] + tr;
                        im[u] = im[u] + ti;
                    }
                }
                tw += (size_t)half;
            }
            auto bin_pow = [&](float r, float m) -> float {
                const float p2 = r * r + m * m;
                return sq_power ? p2 : (float)std::pow((double)std::sqrt((double)p2), mag_power_);
            };
            power[0] = bin_pow(re[0] + im[0], 0.0f);
            if ((uint32_t)M < n_bins_) power[(size_t)M] = bin_pow(re[0] - im[0], 0.0f);
            for (int k = 1; k <= half_m; ++k) {
                const int j = M - k;
                const float ar = 0.5f * (re[k] + re[j]);
                const float ai = 0.5f * (im[k] - im[j]);
                const float br_v = 0.5f * (im[k] + im[j]);
                const float bi_v = 0.5f * (re[j] - re[k]);
                const float tr = up_r[k] * br_v - up_i[k] * bi_v;
                const float ti = up_r[k] * bi_v + up_i[k] * br_v;
                power[(size_t)k] = bin_pow(ar + tr, ai + ti);
                if (j != k && (uint32_t)j < n_bins_) power[(size_t)j] = bin_pow(ar - tr, ti - ai);
            }
            float* out = &feats[t * n_mels_];
            for (uint32_t mm = 0; mm < n_mels_; ++mm) {
                const float* row = &fb_[(size_t)mm * n_bins_];
                float acc = guard_f;
                for (uint32_t b = fb_lo_[mm]; b < fb_hi_[mm]; ++b) acc += row[b] * power[b];
                out[mm] = std::log(acc);
            }
        }
    }

    if (!per_feature_) return;
    const size_t valid = std::min(S / hop_, T);
    if (valid < 1) return;
    const float inv_valid = 1.0f / (float)valid;
    const float inv_ddof = valid >= 2 ? 1.0f / (float)(valid - 1) : 1.0f;
    std::vector<float> mean(n_mels_, 0.0f), inv_std(n_mels_, 0.0f);

    for (size_t f = 0; f < valid; ++f) {
        const float* row = &feats[f * n_mels_];
        uint32_t m = 0;
#if defined(__aarch64__)
        for (; m + 4 <= n_mels_; m += 4)
            vst1q_f32(&mean[m], vaddq_f32(vld1q_f32(&mean[m]), vld1q_f32(row + m)));
#endif
        for (; m < n_mels_; ++m) mean[m] += row[m];
    }
    for (uint32_t m = 0; m < n_mels_; ++m) mean[m] *= inv_valid;

    for (size_t f = 0; f < valid; ++f) {
        const float* row = &feats[f * n_mels_];
        uint32_t m = 0;
#if defined(__aarch64__)
        for (; m + 4 <= n_mels_; m += 4) {
            const float32x4_t d = vsubq_f32(vld1q_f32(row + m), vld1q_f32(&mean[m]));
            vst1q_f32(&inv_std[m], vmlaq_f32(vld1q_f32(&inv_std[m]), d, d));
        }
#endif
        for (; m < n_mels_; ++m) {
            const float d = row[m] - mean[m];
            inv_std[m] += d * d;
        }
    }
    for (uint32_t m = 0; m < n_mels_; ++m) inv_std[m] = 1.0f / (std::sqrt(inv_std[m] * inv_ddof) + 1e-5f);

    for (size_t f = 0; f < valid; ++f) {
        float* row = &feats[f * n_mels_];
        uint32_t m = 0;
#if defined(__aarch64__)
        for (; m + 4 <= n_mels_; m += 4) {
            const float32x4_t v = vsubq_f32(vld1q_f32(row + m), vld1q_f32(&mean[m]));
            vst1q_f32(row + m, vmulq_f32(v, vld1q_f32(&inv_std[m])));
        }
#endif
        for (; m < n_mels_; ++m) row[m] = (row[m] - mean[m]) * inv_std[m];
    }
    if (valid < T) {
        std::memset(&feats[valid * n_mels_], 0, (T - valid) * n_mels_ * sizeof(float));
    }
}

} // namespace starling::fast
