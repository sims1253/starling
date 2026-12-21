//! Pure-Rust SIMD CPU fallback backend using `pulp` (runtime arch dispatch:
//! AVX-512 / AVX2 / FMA / NEON / SSE / scalar), explicit multi-accumulator
//! `x86_64` AVX2+FMA(+F16C) and `aarch64` NEON(+dotprod) kernels, and `faer`
//! for panel GEMMs.

use crate::backend::{BackendKind, ComputeBackend, check_linear_dims, checked_mul};
use crate::tensor::{LinearWeight, PackedWeightData};
use crate::{EngineError, Result};
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use half::f16;
use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;

/// Fast branchless BF16 -> F32 bit shift.
#[inline(always)]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 + FMA (+ optional F16C) multi-accumulator kernels
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod avx2_fma {
    use core::arch::x86_64::*;

    /// Horizontal sum of 8 packed f32 lanes.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s4);
        let s2 = _mm_add_ps(s4, shuf);
        let shuf2 = _mm_movehl_ps(s2, s2);
        _mm_cvtss_f32(_mm_add_ss(s2, shuf2))
    }

    /// Reduces 8 independent `__m256` accumulators in a balanced binary tree.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn reduce8(a: [__m256; 8]) -> f32 {
        unsafe {
            let s01 = _mm256_add_ps(a[0], a[1]);
            let s23 = _mm256_add_ps(a[2], a[3]);
            let s45 = _mm256_add_ps(a[4], a[5]);
            let s67 = _mm256_add_ps(a[6], a[7]);
            let s03 = _mm256_add_ps(s01, s23);
            let s47 = _mm256_add_ps(s45, s67);
            hsum256_ps(_mm256_add_ps(s03, s47))
        }
    }

    /// Reduces 4 independent `__m256` accumulators in a balanced binary tree.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn reduce4(a0: __m256, a1: __m256, a2: __m256, a3: __m256) -> f32 {
        unsafe {
            let s01 = _mm256_add_ps(a0, a1);
            let s23 = _mm256_add_ps(a2, a3);
            hsum256_ps(_mm256_add_ps(s01, s23))
        }
    }

    /// Decodes 8 IEEE BF16 bits to 8 F32 lanes via widen + shift (zero stack buffer).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load_bf16x8(ptr: *const u16) -> __m256 {
        unsafe {
            let v16 = _mm_loadu_si128(ptr.cast::<__m128i>());
            let v32 = _mm256_cvtepu16_epi32(v16);
            _mm256_castsi256_ps(_mm256_slli_epi32::<16>(v32))
        }
    }

    /// Decodes 8 IEEE F16 bits to 8 F32 lanes using hardware F16C.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn load_f16x8(ptr: *const u16) -> __m256 {
        unsafe {
            let v16 = _mm_loadu_si128(ptr.cast::<__m128i>());
            _mm256_cvtph_ps(v16)
        }
    }

    /// Loads 8 signed bytes (`i8`) and converts to 8 `f32` lanes.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load_i8x8_ps(ptr: *const i8) -> __m256 {
        unsafe {
            let v8 = _mm_loadl_epi64(ptr.cast::<__m128i>());
            let v32 = _mm256_cvtepi8_epi32(v8);
            _mm256_cvtepi32_ps(v32)
        }
    }

    /// 8-accumulator F32 dot product (64 floats / iteration, saturates dual FMA ports).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        unsafe {
            let n = a.len().min(b.len());
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut a4 = _mm256_setzero_ps();
            let mut a5 = _mm256_setzero_ps();
            let mut a6 = _mm256_setzero_ps();
            let mut a7 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 64 <= n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), a0);
                a1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    _mm256_loadu_ps(pb.add(i + 8)),
                    a1,
                );
                a2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 16)),
                    _mm256_loadu_ps(pb.add(i + 16)),
                    a2,
                );
                a3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 24)),
                    _mm256_loadu_ps(pb.add(i + 24)),
                    a3,
                );
                a4 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 32)),
                    _mm256_loadu_ps(pb.add(i + 32)),
                    a4,
                );
                a5 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 40)),
                    _mm256_loadu_ps(pb.add(i + 40)),
                    a5,
                );
                a6 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 48)),
                    _mm256_loadu_ps(pb.add(i + 48)),
                    a6,
                );
                a7 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 56)),
                    _mm256_loadu_ps(pb.add(i + 56)),
                    a7,
                );
                i += 64;
            }
            if i + 32 <= n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), a0);
                a1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    _mm256_loadu_ps(pb.add(i + 8)),
                    a1,
                );
                a2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 16)),
                    _mm256_loadu_ps(pb.add(i + 16)),
                    a2,
                );
                a3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 24)),
                    _mm256_loadu_ps(pb.add(i + 24)),
                    a3,
                );
                i += 32;
            }
            while i + 8 <= n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), a0);
                i += 8;
            }
            let mut sum = reduce8([a0, a1, a2, a3, a4, a5, a6, a7]);
            while i < n {
                sum += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            sum
        }
    }

    /// Dual F32 dot products sharing `x`: `(dot(x, a), dot(x, b))` with 4+4 accumulators.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_dual(x: &[f32], a: &[f32], b: &[f32]) -> (f32, f32) {
        unsafe {
            let n = x.len().min(a.len()).min(b.len());
            let px = x.as_ptr();
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut r0 = _mm256_setzero_ps();
            let mut r1 = _mm256_setzero_ps();
            let mut r2 = _mm256_setzero_ps();
            let mut r3 = _mm256_setzero_ps();
            let mut i0 = _mm256_setzero_ps();
            let mut i1 = _mm256_setzero_ps();
            let mut i2 = _mm256_setzero_ps();
            let mut i3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= n {
                let x0 = _mm256_loadu_ps(px.add(i));
                let x1 = _mm256_loadu_ps(px.add(i + 8));
                let x2 = _mm256_loadu_ps(px.add(i + 16));
                let x3 = _mm256_loadu_ps(px.add(i + 24));
                r0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(pa.add(i)), r0);
                i0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(pb.add(i)), i0);
                r1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(pa.add(i + 8)), r1);
                i1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(pb.add(i + 8)), i1);
                r2 = _mm256_fmadd_ps(x2, _mm256_loadu_ps(pa.add(i + 16)), r2);
                i2 = _mm256_fmadd_ps(x2, _mm256_loadu_ps(pb.add(i + 16)), i2);
                r3 = _mm256_fmadd_ps(x3, _mm256_loadu_ps(pa.add(i + 24)), r3);
                i3 = _mm256_fmadd_ps(x3, _mm256_loadu_ps(pb.add(i + 24)), i3);
                i += 32;
            }
            while i + 8 <= n {
                let x0 = _mm256_loadu_ps(px.add(i));
                r0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(pa.add(i)), r0);
                i0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(pb.add(i)), i0);
                i += 8;
            }
            let mut sr = reduce4(r0, r1, r2, r3);
            let mut si = reduce4(i0, i1, i2, i3);
            while i < n {
                let xv = *px.add(i);
                sr += xv * *pa.add(i);
                si += xv * *pb.add(i);
                i += 1;
            }
            (sr, si)
        }
    }

    /// Combined dot sum `dot(wi, x) + dot(wh, h)` with 8 independent accumulators (for LSTM).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_pair_sum(wi: &[f32], x: &[f32], wh: &[f32], h: &[f32]) -> f32 {
        unsafe {
            let n = wi.len().min(x.len()).min(wh.len()).min(h.len());
            let pwi = wi.as_ptr();
            let px = x.as_ptr();
            let pwh = wh.as_ptr();
            let ph = h.as_ptr();
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut a4 = _mm256_setzero_ps();
            let mut a5 = _mm256_setzero_ps();
            let mut a6 = _mm256_setzero_ps();
            let mut a7 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pwi.add(i)), _mm256_loadu_ps(px.add(i)), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(pwh.add(i)), _mm256_loadu_ps(ph.add(i)), a1);
                a2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pwi.add(i + 8)),
                    _mm256_loadu_ps(px.add(i + 8)),
                    a2,
                );
                a3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pwh.add(i + 8)),
                    _mm256_loadu_ps(ph.add(i + 8)),
                    a3,
                );
                a4 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pwi.add(i + 16)),
                    _mm256_loadu_ps(px.add(i + 16)),
                    a4,
                );
                a5 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pwh.add(i + 16)),
                    _mm256_loadu_ps(ph.add(i + 16)),
                    a5,
                );
                a6 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pwi.add(i + 24)),
                    _mm256_loadu_ps(px.add(i + 24)),
                    a6,
                );
                a7 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pwh.add(i + 24)),
                    _mm256_loadu_ps(ph.add(i + 24)),
                    a7,
                );
                i += 32;
            }
            while i + 8 <= n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pwi.add(i)), _mm256_loadu_ps(px.add(i)), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(pwh.add(i)), _mm256_loadu_ps(ph.add(i)), a1);
                i += 8;
            }
            let mut sum = reduce8([a0, a1, a2, a3, a4, a5, a6, a7]);
            while i < n {
                sum += *pwi.add(i) * *px.add(i) + *pwh.add(i) * *ph.add(i);
                i += 1;
            }
            sum
        }
    }

    /// 8-accumulator F32 x BF16 dot product (zero stack buffer, 64 bf16 / iteration).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_bf16(a: &[f32], b: &[u16]) -> f32 {
        unsafe {
            let n = a.len().min(b.len());
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut a4 = _mm256_setzero_ps();
            let mut a5 = _mm256_setzero_ps();
            let mut a6 = _mm256_setzero_ps();
            let mut a7 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 64 <= n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), load_bf16x8(pb.add(i)), a0);
                a1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    load_bf16x8(pb.add(i + 8)),
                    a1,
                );
                a2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 16)),
                    load_bf16x8(pb.add(i + 16)),
                    a2,
                );
                a3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 24)),
                    load_bf16x8(pb.add(i + 24)),
                    a3,
                );
                a4 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 32)),
                    load_bf16x8(pb.add(i + 32)),
                    a4,
                );
                a5 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 40)),
                    load_bf16x8(pb.add(i + 40)),
                    a5,
                );
                a6 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 48)),
                    load_bf16x8(pb.add(i + 48)),
                    a6,
                );
                a7 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 56)),
                    load_bf16x8(pb.add(i + 56)),
                    a7,
                );
                i += 64;
            }
            if i + 32 <= n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), load_bf16x8(pb.add(i)), a0);
                a1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    load_bf16x8(pb.add(i + 8)),
                    a1,
                );
                a2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 16)),
                    load_bf16x8(pb.add(i + 16)),
                    a2,
                );
                a3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 24)),
                    load_bf16x8(pb.add(i + 24)),
                    a3,
                );
                i += 32;
            }
            while i + 8 <= n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), load_bf16x8(pb.add(i)), a0);
                i += 8;
            }
            let mut sum = reduce8([a0, a1, a2, a3, a4, a5, a6, a7]);
            while i < n {
                sum += *pa.add(i) * super::bf16_to_f32(*pb.add(i));
                i += 1;
            }
            sum
        }
    }

    /// 8-accumulator F32 x F16 dot product using hardware F16C (64 f16 / iteration).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f32_f16(a: &[f32], b: &[u16]) -> f32 {
        unsafe {
            let n = a.len().min(b.len());
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut a4 = _mm256_setzero_ps();
            let mut a5 = _mm256_setzero_ps();
            let mut a6 = _mm256_setzero_ps();
            let mut a7 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 64 <= n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), load_f16x8(pb.add(i)), a0);
                a1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    load_f16x8(pb.add(i + 8)),
                    a1,
                );
                a2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 16)),
                    load_f16x8(pb.add(i + 16)),
                    a2,
                );
                a3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 24)),
                    load_f16x8(pb.add(i + 24)),
                    a3,
                );
                a4 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 32)),
                    load_f16x8(pb.add(i + 32)),
                    a4,
                );
                a5 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 40)),
                    load_f16x8(pb.add(i + 40)),
                    a5,
                );
                a6 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 48)),
                    load_f16x8(pb.add(i + 48)),
                    a6,
                );
                a7 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 56)),
                    load_f16x8(pb.add(i + 56)),
                    a7,
                );
                i += 64;
            }
            if i + 32 <= n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), load_f16x8(pb.add(i)), a0);
                a1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    load_f16x8(pb.add(i + 8)),
                    a1,
                );
                a2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 16)),
                    load_f16x8(pb.add(i + 16)),
                    a2,
                );
                a3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 24)),
                    load_f16x8(pb.add(i + 24)),
                    a3,
                );
                i += 32;
            }
            while i + 8 <= n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), load_f16x8(pb.add(i)), a0);
                i += 8;
            }
            let mut sum = reduce8([a0, a1, a2, a3, a4, a5, a6, a7]);
            while i < n {
                sum += *pa.add(i) * half::f16::from_bits(*pb.add(i)).to_f32();
                i += 1;
            }
            sum
        }
    }

    /// 4-accumulator F32 x Q8_0 dot product (zero stack buffer, no per-block hsum).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_q8_0(x: &[f32], scales: &[f32], qs: &[i8]) -> f32 {
        unsafe {
            let nb = scales.len().min(qs.len() / 32).min(x.len() / 32);
            let px = x.as_ptr();
            let ps = scales.as_ptr();
            let pq = qs.as_ptr();
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            for bi in 0..nb {
                let d = _mm256_set1_ps(*ps.add(bi));
                let xb = px.add(bi * 32);
                let qb = pq.add(bi * 32);
                let p0 = _mm256_mul_ps(_mm256_loadu_ps(xb), load_i8x8_ps(qb));
                let p1 = _mm256_mul_ps(_mm256_loadu_ps(xb.add(8)), load_i8x8_ps(qb.add(8)));
                let p2 = _mm256_mul_ps(_mm256_loadu_ps(xb.add(16)), load_i8x8_ps(qb.add(16)));
                let p3 = _mm256_mul_ps(_mm256_loadu_ps(xb.add(24)), load_i8x8_ps(qb.add(24)));
                a0 = _mm256_fmadd_ps(d, p0, a0);
                a1 = _mm256_fmadd_ps(d, p1, a1);
                a2 = _mm256_fmadd_ps(d, p2, a2);
                a3 = _mm256_fmadd_ps(d, p3, a3);
            }
            reduce4(a0, a1, a2, a3)
        }
    }

    /// 4-accumulator F32 x Q4_0 dot product (zero stack buffer, no per-block hsum).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_q4_0(x: &[f32], scales: &[f32], qs: &[u8]) -> f32 {
        unsafe {
            let nb = scales.len().min(qs.len() / 16).min(x.len() / 32);
            let px = x.as_ptr();
            let ps = scales.as_ptr();
            let pq = qs.as_ptr();
            let mask_lo = _mm_set1_epi8(0x0F);
            let off8 = _mm_set1_epi8(8);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            for bi in 0..nb {
                let d = _mm256_set1_ps(*ps.add(bi));
                let xb = px.add(bi * 32);
                let bytes = _mm_loadu_si128(pq.add(bi * 16).cast::<__m128i>());
                let lo = _mm_sub_epi8(_mm_and_si128(bytes, mask_lo), off8);
                let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(bytes), mask_lo), off8);
                let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
                let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo)));
                let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
                let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi)));
                a0 = _mm256_fmadd_ps(d, _mm256_mul_ps(_mm256_loadu_ps(xb), w0), a0);
                a1 = _mm256_fmadd_ps(d, _mm256_mul_ps(_mm256_loadu_ps(xb.add(8)), w1), a1);
                a2 = _mm256_fmadd_ps(d, _mm256_mul_ps(_mm256_loadu_ps(xb.add(16)), w2), a2);
                a3 = _mm256_fmadd_ps(d, _mm256_mul_ps(_mm256_loadu_ps(xb.add(24)), w3), a3);
            }
            reduce4(a0, a1, a2, a3)
        }
    }

    /// 8-accumulator sum of squares.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sum_sq_f32(x: &[f32]) -> f32 {
        unsafe {
            let n = x.len();
            let px = x.as_ptr();
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut a4 = _mm256_setzero_ps();
            let mut a5 = _mm256_setzero_ps();
            let mut a6 = _mm256_setzero_ps();
            let mut a7 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 64 <= n {
                let v0 = _mm256_loadu_ps(px.add(i));
                let v1 = _mm256_loadu_ps(px.add(i + 8));
                let v2 = _mm256_loadu_ps(px.add(i + 16));
                let v3 = _mm256_loadu_ps(px.add(i + 24));
                let v4 = _mm256_loadu_ps(px.add(i + 32));
                let v5 = _mm256_loadu_ps(px.add(i + 40));
                let v6 = _mm256_loadu_ps(px.add(i + 48));
                let v7 = _mm256_loadu_ps(px.add(i + 56));
                a0 = _mm256_fmadd_ps(v0, v0, a0);
                a1 = _mm256_fmadd_ps(v1, v1, a1);
                a2 = _mm256_fmadd_ps(v2, v2, a2);
                a3 = _mm256_fmadd_ps(v3, v3, a3);
                a4 = _mm256_fmadd_ps(v4, v4, a4);
                a5 = _mm256_fmadd_ps(v5, v5, a5);
                a6 = _mm256_fmadd_ps(v6, v6, a6);
                a7 = _mm256_fmadd_ps(v7, v7, a7);
                i += 64;
            }
            while i + 8 <= n {
                let v0 = _mm256_loadu_ps(px.add(i));
                a0 = _mm256_fmadd_ps(v0, v0, a0);
                i += 8;
            }
            let mut sum = reduce8([a0, a1, a2, a3, a4, a5, a6, a7]);
            while i < n {
                let v = *px.add(i);
                sum += v * v;
                i += 1;
            }
            sum
        }
    }

    /// Vectorized RMSNorm apply: `out[i] = x[i] * scale * weight[i]`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rms_norm_scale(x: &[f32], weight: &[f32], scale: f32, out: &mut [f32]) {
        unsafe {
            let n = x.len().min(weight.len()).min(out.len());
            let px = x.as_ptr();
            let pw = weight.as_ptr();
            let po = out.as_mut_ptr();
            let vs = _mm256_set1_ps(scale);
            let mut i = 0usize;
            while i + 32 <= n {
                let x0 = _mm256_mul_ps(_mm256_loadu_ps(px.add(i)), vs);
                let x1 = _mm256_mul_ps(_mm256_loadu_ps(px.add(i + 8)), vs);
                let x2 = _mm256_mul_ps(_mm256_loadu_ps(px.add(i + 16)), vs);
                let x3 = _mm256_mul_ps(_mm256_loadu_ps(px.add(i + 24)), vs);
                _mm256_storeu_ps(po.add(i), _mm256_mul_ps(x0, _mm256_loadu_ps(pw.add(i))));
                _mm256_storeu_ps(
                    po.add(i + 8),
                    _mm256_mul_ps(x1, _mm256_loadu_ps(pw.add(i + 8))),
                );
                _mm256_storeu_ps(
                    po.add(i + 16),
                    _mm256_mul_ps(x2, _mm256_loadu_ps(pw.add(i + 16))),
                );
                _mm256_storeu_ps(
                    po.add(i + 24),
                    _mm256_mul_ps(x3, _mm256_loadu_ps(pw.add(i + 24))),
                );
                i += 32;
            }
            while i + 8 <= n {
                let xs = _mm256_mul_ps(_mm256_loadu_ps(px.add(i)), vs);
                _mm256_storeu_ps(po.add(i), _mm256_mul_ps(xs, _mm256_loadu_ps(pw.add(i))));
                i += 8;
            }
            while i < n {
                *po.add(i) = *px.add(i) * scale * *pw.add(i);
                i += 1;
            }
        }
    }

    /// Vectorized online-softmax attention rescale + add: `oh[i] = oh[i] * alpha + vh[i]`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn attn_alpha_add(oh: &mut [f32], vh: &[f32], alpha: f32) {
        unsafe {
            let n = oh.len().min(vh.len());
            let po = oh.as_mut_ptr();
            let pv = vh.as_ptr();
            let va = _mm256_set1_ps(alpha);
            let mut i = 0usize;
            while i + 32 <= n {
                let o0 =
                    _mm256_fmadd_ps(_mm256_loadu_ps(po.add(i)), va, _mm256_loadu_ps(pv.add(i)));
                let o1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(po.add(i + 8)),
                    va,
                    _mm256_loadu_ps(pv.add(i + 8)),
                );
                let o2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(po.add(i + 16)),
                    va,
                    _mm256_loadu_ps(pv.add(i + 16)),
                );
                let o3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(po.add(i + 24)),
                    va,
                    _mm256_loadu_ps(pv.add(i + 24)),
                );
                _mm256_storeu_ps(po.add(i), o0);
                _mm256_storeu_ps(po.add(i + 8), o1);
                _mm256_storeu_ps(po.add(i + 16), o2);
                _mm256_storeu_ps(po.add(i + 24), o3);
                i += 32;
            }
            while i + 8 <= n {
                let o0 =
                    _mm256_fmadd_ps(_mm256_loadu_ps(po.add(i)), va, _mm256_loadu_ps(pv.add(i)));
                _mm256_storeu_ps(po.add(i), o0);
                i += 8;
            }
            while i < n {
                *po.add(i) = *po.add(i) * alpha + *pv.add(i);
                i += 1;
            }
        }
    }

    /// Vectorized online-softmax attention accumulate: `oh[i] += p * vh[i]`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn attn_fma(oh: &mut [f32], vh: &[f32], p: f32) {
        unsafe {
            let n = oh.len().min(vh.len());
            let po = oh.as_mut_ptr();
            let pv = vh.as_ptr();
            let vp = _mm256_set1_ps(p);
            let mut i = 0usize;
            while i + 32 <= n {
                let o0 =
                    _mm256_fmadd_ps(vp, _mm256_loadu_ps(pv.add(i)), _mm256_loadu_ps(po.add(i)));
                let o1 = _mm256_fmadd_ps(
                    vp,
                    _mm256_loadu_ps(pv.add(i + 8)),
                    _mm256_loadu_ps(po.add(i + 8)),
                );
                let o2 = _mm256_fmadd_ps(
                    vp,
                    _mm256_loadu_ps(pv.add(i + 16)),
                    _mm256_loadu_ps(po.add(i + 16)),
                );
                let o3 = _mm256_fmadd_ps(
                    vp,
                    _mm256_loadu_ps(pv.add(i + 24)),
                    _mm256_loadu_ps(po.add(i + 24)),
                );
                _mm256_storeu_ps(po.add(i), o0);
                _mm256_storeu_ps(po.add(i + 8), o1);
                _mm256_storeu_ps(po.add(i + 16), o2);
                _mm256_storeu_ps(po.add(i + 24), o3);
                i += 32;
            }
            while i + 8 <= n {
                let o0 =
                    _mm256_fmadd_ps(vp, _mm256_loadu_ps(pv.add(i)), _mm256_loadu_ps(po.add(i)));
                _mm256_storeu_ps(po.add(i), o0);
                i += 8;
            }
            while i < n {
                *po.add(i) += p * *pv.add(i);
                i += 1;
            }
        }
    }

    /// Vectorized in-place scaling: `oh[i] *= s`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scale_inplace(oh: &mut [f32], s: f32) {
        unsafe {
            let n = oh.len();
            let po = oh.as_mut_ptr();
            let vs = _mm256_set1_ps(s);
            let mut i = 0usize;
            while i + 32 <= n {
                _mm256_storeu_ps(po.add(i), _mm256_mul_ps(_mm256_loadu_ps(po.add(i)), vs));
                _mm256_storeu_ps(
                    po.add(i + 8),
                    _mm256_mul_ps(_mm256_loadu_ps(po.add(i + 8)), vs),
                );
                _mm256_storeu_ps(
                    po.add(i + 16),
                    _mm256_mul_ps(_mm256_loadu_ps(po.add(i + 16)), vs),
                );
                _mm256_storeu_ps(
                    po.add(i + 24),
                    _mm256_mul_ps(_mm256_loadu_ps(po.add(i + 24)), vs),
                );
                i += 32;
            }
            while i + 8 <= n {
                _mm256_storeu_ps(po.add(i), _mm256_mul_ps(_mm256_loadu_ps(po.add(i)), vs));
                i += 8;
            }
            while i < n {
                *po.add(i) *= s;
                i += 1;
            }
        }
    }

    /// SIMD BF16 -> F32 panel dequantization (32 elems / iteration).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dequant_bf16(src: &[u16], dst: &mut [f32]) {
        unsafe {
            let n = src.len().min(dst.len());
            let ps = src.as_ptr();
            let pd = dst.as_mut_ptr();
            let mut i = 0usize;
            while i + 32 <= n {
                _mm256_storeu_ps(pd.add(i), load_bf16x8(ps.add(i)));
                _mm256_storeu_ps(pd.add(i + 8), load_bf16x8(ps.add(i + 8)));
                _mm256_storeu_ps(pd.add(i + 16), load_bf16x8(ps.add(i + 16)));
                _mm256_storeu_ps(pd.add(i + 24), load_bf16x8(ps.add(i + 24)));
                i += 32;
            }
            while i + 8 <= n {
                _mm256_storeu_ps(pd.add(i), load_bf16x8(ps.add(i)));
                i += 8;
            }
            while i < n {
                *pd.add(i) = super::bf16_to_f32(*ps.add(i));
                i += 1;
            }
        }
    }

    /// SIMD F16 -> F32 panel dequantization using hardware F16C.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dequant_f16(src: &[u16], dst: &mut [f32]) {
        unsafe {
            let n = src.len().min(dst.len());
            let ps = src.as_ptr();
            let pd = dst.as_mut_ptr();
            let mut i = 0usize;
            while i + 32 <= n {
                _mm256_storeu_ps(pd.add(i), load_f16x8(ps.add(i)));
                _mm256_storeu_ps(pd.add(i + 8), load_f16x8(ps.add(i + 8)));
                _mm256_storeu_ps(pd.add(i + 16), load_f16x8(ps.add(i + 16)));
                _mm256_storeu_ps(pd.add(i + 24), load_f16x8(ps.add(i + 24)));
                i += 32;
            }
            while i + 8 <= n {
                _mm256_storeu_ps(pd.add(i), load_f16x8(ps.add(i)));
                i += 8;
            }
            while i < n {
                *pd.add(i) = half::f16::from_bits(*ps.add(i)).to_f32();
                i += 1;
            }
        }
    }

    /// SIMD Q8_0 -> F32 block dequantization for one row (`scales.len() * 32`).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dequant_q8_0_row(scales: &[f32], qs: &[i8], dst: &mut [f32]) {
        unsafe {
            let nb = scales.len().min(qs.len() / 32).min(dst.len() / 32);
            let ps = scales.as_ptr();
            let pq = qs.as_ptr();
            let pd = dst.as_mut_ptr();
            for bi in 0..nb {
                let d = _mm256_set1_ps(*ps.add(bi));
                let qb = pq.add(bi * 32);
                let db = pd.add(bi * 32);
                _mm256_storeu_ps(db, _mm256_mul_ps(load_i8x8_ps(qb), d));
                _mm256_storeu_ps(db.add(8), _mm256_mul_ps(load_i8x8_ps(qb.add(8)), d));
                _mm256_storeu_ps(db.add(16), _mm256_mul_ps(load_i8x8_ps(qb.add(16)), d));
                _mm256_storeu_ps(db.add(24), _mm256_mul_ps(load_i8x8_ps(qb.add(24)), d));
            }
        }
    }

    /// SIMD Q4_0 -> F32 block dequantization for one row (`scales.len() * 32`).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dequant_q4_0_row(scales: &[f32], qs: &[u8], dst: &mut [f32]) {
        unsafe {
            let nb = scales.len().min(qs.len() / 16).min(dst.len() / 32);
            let ps = scales.as_ptr();
            let pq = qs.as_ptr();
            let pd = dst.as_mut_ptr();
            let mask_lo = _mm_set1_epi8(0x0F);
            let off8 = _mm_set1_epi8(8);
            for bi in 0..nb {
                let d = _mm256_set1_ps(*ps.add(bi));
                let bytes = _mm_loadu_si128(pq.add(bi * 16).cast::<__m128i>());
                let lo = _mm_sub_epi8(_mm_and_si128(bytes, mask_lo), off8);
                let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(bytes), mask_lo), off8);
                let db = pd.add(bi * 32);
                _mm256_storeu_ps(
                    db,
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), d),
                );
                _mm256_storeu_ps(
                    db.add(8),
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo))),
                        d,
                    ),
                );
                _mm256_storeu_ps(
                    db.add(16),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), d),
                );
                _mm256_storeu_ps(
                    db.add(24),
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi))),
                        d,
                    ),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// aarch64 NEON (+ optional dotprod `sdot`) multi-accumulator kernels
// (Android ARM64 & Apple Silicon)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn reduce8(a: [float32x4_t; 8]) -> f32 {
        unsafe {
            let s01 = vaddq_f32(a[0], a[1]);
            let s23 = vaddq_f32(a[2], a[3]);
            let s45 = vaddq_f32(a[4], a[5]);
            let s67 = vaddq_f32(a[6], a[7]);
            vaddvq_f32(vaddq_f32(vaddq_f32(s01, s23), vaddq_f32(s45, s67)))
        }
    }

    #[inline(always)]
    unsafe fn reduce4(a0: float32x4_t, a1: float32x4_t, a2: float32x4_t, a3: float32x4_t) -> f32 {
        unsafe { vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) }
    }

    #[inline(always)]
    unsafe fn load_bf16x4(ptr: *const u16) -> float32x4_t {
        unsafe {
            let v16 = vld1_u16(ptr);
            let v32 = vshlq_n_u32::<16>(vmovl_u16(v16));
            vreinterpretq_f32_u32(v32)
        }
    }

    /// 8-accumulator NEON F32 dot product (32 floats / iteration).
    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        unsafe {
            let n = a.len().min(b.len());
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut a4 = vdupq_n_f32(0.0);
            let mut a5 = vdupq_n_f32(0.0);
            let mut a6 = vdupq_n_f32(0.0);
            let mut a7 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 32 <= n {
                a0 = vfmaq_f32(a0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
                a1 = vfmaq_f32(a1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
                a2 = vfmaq_f32(a2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
                a3 = vfmaq_f32(a3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
                a4 = vfmaq_f32(a4, vld1q_f32(pa.add(i + 16)), vld1q_f32(pb.add(i + 16)));
                a5 = vfmaq_f32(a5, vld1q_f32(pa.add(i + 20)), vld1q_f32(pb.add(i + 20)));
                a6 = vfmaq_f32(a6, vld1q_f32(pa.add(i + 24)), vld1q_f32(pb.add(i + 24)));
                a7 = vfmaq_f32(a7, vld1q_f32(pa.add(i + 28)), vld1q_f32(pb.add(i + 28)));
                i += 32;
            }
            while i + 4 <= n {
                a0 = vfmaq_f32(a0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
                i += 4;
            }
            let mut sum = reduce8([a0, a1, a2, a3, a4, a5, a6, a7]);
            while i < n {
                sum += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            sum
        }
    }

    /// Dual NEON F32 dot products sharing `x`: `(dot(x, a), dot(x, b))`.
    pub unsafe fn dot_f32_dual(x: &[f32], a: &[f32], b: &[f32]) -> (f32, f32) {
        unsafe {
            let n = x.len().min(a.len()).min(b.len());
            let px = x.as_ptr();
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut r0 = vdupq_n_f32(0.0);
            let mut r1 = vdupq_n_f32(0.0);
            let mut r2 = vdupq_n_f32(0.0);
            let mut r3 = vdupq_n_f32(0.0);
            let mut i0 = vdupq_n_f32(0.0);
            let mut i1 = vdupq_n_f32(0.0);
            let mut i2 = vdupq_n_f32(0.0);
            let mut i3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 16 <= n {
                let x0 = vld1q_f32(px.add(i));
                let x1 = vld1q_f32(px.add(i + 4));
                let x2 = vld1q_f32(px.add(i + 8));
                let x3 = vld1q_f32(px.add(i + 12));
                r0 = vfmaq_f32(r0, x0, vld1q_f32(pa.add(i)));
                i0 = vfmaq_f32(i0, x0, vld1q_f32(pb.add(i)));
                r1 = vfmaq_f32(r1, x1, vld1q_f32(pa.add(i + 4)));
                i1 = vfmaq_f32(i1, x1, vld1q_f32(pb.add(i + 4)));
                r2 = vfmaq_f32(r2, x2, vld1q_f32(pa.add(i + 8)));
                i2 = vfmaq_f32(i2, x2, vld1q_f32(pb.add(i + 8)));
                r3 = vfmaq_f32(r3, x3, vld1q_f32(pa.add(i + 12)));
                i3 = vfmaq_f32(i3, x3, vld1q_f32(pb.add(i + 12)));
                i += 16;
            }
            while i + 4 <= n {
                let x0 = vld1q_f32(px.add(i));
                r0 = vfmaq_f32(r0, x0, vld1q_f32(pa.add(i)));
                i0 = vfmaq_f32(i0, x0, vld1q_f32(pb.add(i)));
                i += 4;
            }
            let mut sr = reduce4(r0, r1, r2, r3);
            let mut si = reduce4(i0, i1, i2, i3);
            while i < n {
                let xv = *px.add(i);
                sr += xv * *pa.add(i);
                si += xv * *pb.add(i);
                i += 1;
            }
            (sr, si)
        }
    }

    /// Combined NEON dot sum `dot(wi, x) + dot(wh, h)` (for LSTM).
    pub unsafe fn dot_f32_pair_sum(wi: &[f32], x: &[f32], wh: &[f32], h: &[f32]) -> f32 {
        unsafe {
            let n = wi.len().min(x.len()).min(wh.len()).min(h.len());
            let pwi = wi.as_ptr();
            let px = x.as_ptr();
            let pwh = wh.as_ptr();
            let ph = h.as_ptr();
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 8 <= n {
                a0 = vfmaq_f32(a0, vld1q_f32(pwi.add(i)), vld1q_f32(px.add(i)));
                a1 = vfmaq_f32(a1, vld1q_f32(pwh.add(i)), vld1q_f32(ph.add(i)));
                a2 = vfmaq_f32(a2, vld1q_f32(pwi.add(i + 4)), vld1q_f32(px.add(i + 4)));
                a3 = vfmaq_f32(a3, vld1q_f32(pwh.add(i + 4)), vld1q_f32(ph.add(i + 4)));
                i += 8;
            }
            while i + 4 <= n {
                a0 = vfmaq_f32(a0, vld1q_f32(pwi.add(i)), vld1q_f32(px.add(i)));
                a1 = vfmaq_f32(a1, vld1q_f32(pwh.add(i)), vld1q_f32(ph.add(i)));
                i += 4;
            }
            let mut sum = reduce4(a0, a1, a2, a3);
            while i < n {
                sum += *pwi.add(i) * *px.add(i) + *pwh.add(i) * *ph.add(i);
                i += 1;
            }
            sum
        }
    }

    /// 8-accumulator NEON F32 x BF16 dot product (32 bf16 / iteration).
    pub unsafe fn dot_f32_bf16(a: &[f32], b: &[u16]) -> f32 {
        unsafe {
            let n = a.len().min(b.len());
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut a4 = vdupq_n_f32(0.0);
            let mut a5 = vdupq_n_f32(0.0);
            let mut a6 = vdupq_n_f32(0.0);
            let mut a7 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 32 <= n {
                let w01 = vld1q_u16(pb.add(i));
                let w23 = vld1q_u16(pb.add(i + 8));
                let w45 = vld1q_u16(pb.add(i + 16));
                let w67 = vld1q_u16(pb.add(i + 24));
                a0 = vfmaq_f32(
                    a0,
                    vld1q_f32(pa.add(i)),
                    vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(w01)))),
                );
                a1 = vfmaq_f32(
                    a1,
                    vld1q_f32(pa.add(i + 4)),
                    vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(w01))),
                );
                a2 = vfmaq_f32(
                    a2,
                    vld1q_f32(pa.add(i + 8)),
                    vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(w23)))),
                );
                a3 = vfmaq_f32(
                    a3,
                    vld1q_f32(pa.add(i + 12)),
                    vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(w23))),
                );
                a4 = vfmaq_f32(
                    a4,
                    vld1q_f32(pa.add(i + 16)),
                    vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(w45)))),
                );
                a5 = vfmaq_f32(
                    a5,
                    vld1q_f32(pa.add(i + 20)),
                    vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(w45))),
                );
                a6 = vfmaq_f32(
                    a6,
                    vld1q_f32(pa.add(i + 24)),
                    vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(w67)))),
                );
                a7 = vfmaq_f32(
                    a7,
                    vld1q_f32(pa.add(i + 28)),
                    vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(w67))),
                );
                i += 32;
            }
            while i + 4 <= n {
                a0 = vfmaq_f32(a0, vld1q_f32(pa.add(i)), load_bf16x4(pb.add(i)));
                i += 4;
            }
            let mut sum = reduce8([a0, a1, a2, a3, a4, a5, a6, a7]);
            while i < n {
                sum += *pa.add(i) * super::bf16_to_f32(*pb.add(i));
                i += 1;
            }
            sum
        }
    }

    /// 4-accumulator NEON F32 x Q8_0 dot product (zero stack buffer).
    pub unsafe fn dot_f32_q8_0(x: &[f32], scales: &[f32], qs: &[i8]) -> f32 {
        unsafe {
            let nb = scales.len().min(qs.len() / 32).min(x.len() / 32);
            let px = x.as_ptr();
            let ps = scales.as_ptr();
            let pq = qs.as_ptr();
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            for bi in 0..nb {
                let d = vdupq_n_f32(*ps.add(bi));
                let xb = px.add(bi * 32);
                let qb = pq.add(bi * 32);
                let q01 = vmovl_s8(vld1_s8(qb));
                let q23 = vmovl_s8(vld1_s8(qb.add(8)));
                let q45 = vmovl_s8(vld1_s8(qb.add(16)));
                let q67 = vmovl_s8(vld1_s8(qb.add(24)));
                let p0 = vfmaq_f32(
                    vmulq_f32(vld1q_f32(xb), vcvtq_f32_s32(vmovl_s16(vget_low_s16(q01)))),
                    vld1q_f32(xb.add(4)),
                    vcvtq_f32_s32(vmovl_high_s16(q01)),
                );
                let p1 = vfmaq_f32(
                    vmulq_f32(
                        vld1q_f32(xb.add(8)),
                        vcvtq_f32_s32(vmovl_s16(vget_low_s16(q23))),
                    ),
                    vld1q_f32(xb.add(12)),
                    vcvtq_f32_s32(vmovl_high_s16(q23)),
                );
                let p2 = vfmaq_f32(
                    vmulq_f32(
                        vld1q_f32(xb.add(16)),
                        vcvtq_f32_s32(vmovl_s16(vget_low_s16(q45))),
                    ),
                    vld1q_f32(xb.add(20)),
                    vcvtq_f32_s32(vmovl_high_s16(q45)),
                );
                let p3 = vfmaq_f32(
                    vmulq_f32(
                        vld1q_f32(xb.add(24)),
                        vcvtq_f32_s32(vmovl_s16(vget_low_s16(q67))),
                    ),
                    vld1q_f32(xb.add(28)),
                    vcvtq_f32_s32(vmovl_high_s16(q67)),
                );
                a0 = vfmaq_f32(a0, d, p0);
                a1 = vfmaq_f32(a1, d, p1);
                a2 = vfmaq_f32(a2, d, p2);
                a3 = vfmaq_f32(a3, d, p3);
            }
            reduce4(a0, a1, a2, a3)
        }
    }

    /// 4-accumulator NEON F32 x Q4_0 dot product (zero stack buffer).
    pub unsafe fn dot_f32_q4_0(x: &[f32], scales: &[f32], qs: &[u8]) -> f32 {
        unsafe {
            let nb = scales.len().min(qs.len() / 16).min(x.len() / 32);
            let px = x.as_ptr();
            let ps = scales.as_ptr();
            let pq = qs.as_ptr();
            let mask_lo = vdupq_n_u8(0x0F);
            let off8 = vdupq_n_s8(8);
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            for bi in 0..nb {
                let d = vdupq_n_f32(*ps.add(bi));
                let xb = px.add(bi * 32);
                let bytes = vld1q_u8(pq.add(bi * 16));
                let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, mask_lo)), off8);
                let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(bytes)), off8);
                let q01 = vmovl_s8(vget_low_s8(lo));
                let q23 = vmovl_high_s8(lo);
                let q45 = vmovl_s8(vget_low_s8(hi));
                let q67 = vmovl_high_s8(hi);
                let p0 = vfmaq_f32(
                    vmulq_f32(vld1q_f32(xb), vcvtq_f32_s32(vmovl_s16(vget_low_s16(q01)))),
                    vld1q_f32(xb.add(4)),
                    vcvtq_f32_s32(vmovl_high_s16(q01)),
                );
                let p1 = vfmaq_f32(
                    vmulq_f32(
                        vld1q_f32(xb.add(8)),
                        vcvtq_f32_s32(vmovl_s16(vget_low_s16(q23))),
                    ),
                    vld1q_f32(xb.add(12)),
                    vcvtq_f32_s32(vmovl_high_s16(q23)),
                );
                let p2 = vfmaq_f32(
                    vmulq_f32(
                        vld1q_f32(xb.add(16)),
                        vcvtq_f32_s32(vmovl_s16(vget_low_s16(q45))),
                    ),
                    vld1q_f32(xb.add(20)),
                    vcvtq_f32_s32(vmovl_high_s16(q45)),
                );
                let p3 = vfmaq_f32(
                    vmulq_f32(
                        vld1q_f32(xb.add(24)),
                        vcvtq_f32_s32(vmovl_s16(vget_low_s16(q67))),
                    ),
                    vld1q_f32(xb.add(28)),
                    vcvtq_f32_s32(vmovl_high_s16(q67)),
                );
                a0 = vfmaq_f32(a0, d, p0);
                a1 = vfmaq_f32(a1, d, p1);
                a2 = vfmaq_f32(a2, d, p2);
                a3 = vfmaq_f32(a3, d, p3);
            }
            reduce4(a0, a1, a2, a3)
        }
    }

    /// 4-accumulator NEON sum of squares.
    pub unsafe fn sum_sq_f32(x: &[f32]) -> f32 {
        unsafe {
            let n = x.len();
            let px = x.as_ptr();
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 16 <= n {
                let v0 = vld1q_f32(px.add(i));
                let v1 = vld1q_f32(px.add(i + 4));
                let v2 = vld1q_f32(px.add(i + 8));
                let v3 = vld1q_f32(px.add(i + 12));
                a0 = vfmaq_f32(a0, v0, v0);
                a1 = vfmaq_f32(a1, v1, v1);
                a2 = vfmaq_f32(a2, v2, v2);
                a3 = vfmaq_f32(a3, v3, v3);
                i += 16;
            }
            while i + 4 <= n {
                let v0 = vld1q_f32(px.add(i));
                a0 = vfmaq_f32(a0, v0, v0);
                i += 4;
            }
            let mut sum = reduce4(a0, a1, a2, a3);
            while i < n {
                let v = *px.add(i);
                sum += v * v;
                i += 1;
            }
            sum
        }
    }

    /// Vectorized NEON RMSNorm apply: `out[i] = x[i] * scale * weight[i]`.
    pub unsafe fn rms_norm_scale(x: &[f32], weight: &[f32], scale: f32, out: &mut [f32]) {
        unsafe {
            let n = x.len().min(weight.len()).min(out.len());
            let px = x.as_ptr();
            let pw = weight.as_ptr();
            let po = out.as_mut_ptr();
            let vs = vdupq_n_f32(scale);
            let mut i = 0usize;
            while i + 16 <= n {
                let x0 = vmulq_f32(vld1q_f32(px.add(i)), vs);
                let x1 = vmulq_f32(vld1q_f32(px.add(i + 4)), vs);
                let x2 = vmulq_f32(vld1q_f32(px.add(i + 8)), vs);
                let x3 = vmulq_f32(vld1q_f32(px.add(i + 12)), vs);
                vst1q_f32(po.add(i), vmulq_f32(x0, vld1q_f32(pw.add(i))));
                vst1q_f32(po.add(i + 4), vmulq_f32(x1, vld1q_f32(pw.add(i + 4))));
                vst1q_f32(po.add(i + 8), vmulq_f32(x2, vld1q_f32(pw.add(i + 8))));
                vst1q_f32(po.add(i + 12), vmulq_f32(x3, vld1q_f32(pw.add(i + 12))));
                i += 16;
            }
            while i + 4 <= n {
                let xs = vmulq_f32(vld1q_f32(px.add(i)), vs);
                vst1q_f32(po.add(i), vmulq_f32(xs, vld1q_f32(pw.add(i))));
                i += 4;
            }
            while i < n {
                *po.add(i) = *px.add(i) * scale * *pw.add(i);
                i += 1;
            }
        }
    }

    /// Vectorized NEON online-softmax rescale + add: `oh[i] = oh[i] * alpha + vh[i]`.
    pub unsafe fn attn_alpha_add(oh: &mut [f32], vh: &[f32], alpha: f32) {
        unsafe {
            let n = oh.len().min(vh.len());
            let po = oh.as_mut_ptr();
            let pv = vh.as_ptr();
            let va = vdupq_n_f32(alpha);
            let mut i = 0usize;
            while i + 16 <= n {
                vst1q_f32(
                    po.add(i),
                    vfmaq_f32(vld1q_f32(pv.add(i)), vld1q_f32(po.add(i)), va),
                );
                vst1q_f32(
                    po.add(i + 4),
                    vfmaq_f32(vld1q_f32(pv.add(i + 4)), vld1q_f32(po.add(i + 4)), va),
                );
                vst1q_f32(
                    po.add(i + 8),
                    vfmaq_f32(vld1q_f32(pv.add(i + 8)), vld1q_f32(po.add(i + 8)), va),
                );
                vst1q_f32(
                    po.add(i + 12),
                    vfmaq_f32(vld1q_f32(pv.add(i + 12)), vld1q_f32(po.add(i + 12)), va),
                );
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(
                    po.add(i),
                    vfmaq_f32(vld1q_f32(pv.add(i)), vld1q_f32(po.add(i)), va),
                );
                i += 4;
            }
            while i < n {
                *po.add(i) = *po.add(i) * alpha + *pv.add(i);
                i += 1;
            }
        }
    }

    /// Vectorized NEON online-softmax accumulate: `oh[i] += p * vh[i]`.
    pub unsafe fn attn_fma(oh: &mut [f32], vh: &[f32], p: f32) {
        unsafe {
            let n = oh.len().min(vh.len());
            let po = oh.as_mut_ptr();
            let pv = vh.as_ptr();
            let vp = vdupq_n_f32(p);
            let mut i = 0usize;
            while i + 16 <= n {
                vst1q_f32(
                    po.add(i),
                    vfmaq_f32(vld1q_f32(po.add(i)), vp, vld1q_f32(pv.add(i))),
                );
                vst1q_f32(
                    po.add(i + 4),
                    vfmaq_f32(vld1q_f32(po.add(i + 4)), vp, vld1q_f32(pv.add(i + 4))),
                );
                vst1q_f32(
                    po.add(i + 8),
                    vfmaq_f32(vld1q_f32(po.add(i + 8)), vp, vld1q_f32(pv.add(i + 8))),
                );
                vst1q_f32(
                    po.add(i + 12),
                    vfmaq_f32(vld1q_f32(po.add(i + 12)), vp, vld1q_f32(pv.add(i + 12))),
                );
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(
                    po.add(i),
                    vfmaq_f32(vld1q_f32(po.add(i)), vp, vld1q_f32(pv.add(i))),
                );
                i += 4;
            }
            while i < n {
                *po.add(i) += p * *pv.add(i);
                i += 1;
            }
        }
    }

    /// Vectorized NEON in-place scaling: `oh[i] *= s`.
    pub unsafe fn scale_inplace(oh: &mut [f32], s: f32) {
        unsafe {
            let n = oh.len();
            let po = oh.as_mut_ptr();
            let vs = vdupq_n_f32(s);
            let mut i = 0usize;
            while i + 16 <= n {
                vst1q_f32(po.add(i), vmulq_f32(vld1q_f32(po.add(i)), vs));
                vst1q_f32(po.add(i + 4), vmulq_f32(vld1q_f32(po.add(i + 4)), vs));
                vst1q_f32(po.add(i + 8), vmulq_f32(vld1q_f32(po.add(i + 8)), vs));
                vst1q_f32(po.add(i + 12), vmulq_f32(vld1q_f32(po.add(i + 12)), vs));
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(po.add(i), vmulq_f32(vld1q_f32(po.add(i)), vs));
                i += 4;
            }
            while i < n {
                *po.add(i) *= s;
                i += 1;
            }
        }
    }

    /// NEON BF16 -> F32 panel dequantization.
    pub unsafe fn dequant_bf16(src: &[u16], dst: &mut [f32]) {
        unsafe {
            let n = src.len().min(dst.len());
            let ps = src.as_ptr();
            let pd = dst.as_mut_ptr();
            let mut i = 0usize;
            while i + 8 <= n {
                let v = vld1q_u16(ps.add(i));
                vst1q_f32(
                    pd.add(i),
                    vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(v)))),
                );
                vst1q_f32(
                    pd.add(i + 4),
                    vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(v))),
                );
                i += 8;
            }
            while i < n {
                *pd.add(i) = super::bf16_to_f32(*ps.add(i));
                i += 1;
            }
        }
    }

    /// NEON Q8_0 -> F32 block dequantization for one row.
    pub unsafe fn dequant_q8_0_row(scales: &[f32], qs: &[i8], dst: &mut [f32]) {
        unsafe {
            let nb = scales.len().min(qs.len() / 32).min(dst.len() / 32);
            let ps = scales.as_ptr();
            let pq = qs.as_ptr();
            let pd = dst.as_mut_ptr();
            for bi in 0..nb {
                let d = vdupq_n_f32(*ps.add(bi));
                let qb = pq.add(bi * 32);
                let db = pd.add(bi * 32);
                let q01 = vmovl_s8(vld1_s8(qb));
                let q23 = vmovl_s8(vld1_s8(qb.add(8)));
                let q45 = vmovl_s8(vld1_s8(qb.add(16)));
                let q67 = vmovl_s8(vld1_s8(qb.add(24)));
                vst1q_f32(
                    db,
                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q01))), d),
                );
                vst1q_f32(db.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(q01)), d));
                vst1q_f32(
                    db.add(8),
                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q23))), d),
                );
                vst1q_f32(db.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(q23)), d));
                vst1q_f32(
                    db.add(16),
                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q45))), d),
                );
                vst1q_f32(db.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(q45)), d));
                vst1q_f32(
                    db.add(24),
                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q67))), d),
                );
                vst1q_f32(db.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(q67)), d));
            }
        }
    }

    /// NEON Q4_0 -> F32 block dequantization for one row.
    pub unsafe fn dequant_q4_0_row(scales: &[f32], qs: &[u8], dst: &mut [f32]) {
        unsafe {
            let nb = scales.len().min(qs.len() / 16).min(dst.len() / 32);
            let ps = scales.as_ptr();
            let pq = qs.as_ptr();
            let pd = dst.as_mut_ptr();
            let mask_lo = vdupq_n_u8(0x0F);
            let off8 = vdupq_n_s8(8);
            for bi in 0..nb {
                let d = vdupq_n_f32(*ps.add(bi));
                let bytes = vld1q_u8(pq.add(bi * 16));
                let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, mask_lo)), off8);
                let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(bytes)), off8);
                let q01 = vmovl_s8(vget_low_s8(lo));
                let q23 = vmovl_high_s8(lo);
                let q45 = vmovl_s8(vget_low_s8(hi));
                let q67 = vmovl_high_s8(hi);
                let db = pd.add(bi * 32);
                vst1q_f32(
                    db,
                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q01))), d),
                );
                vst1q_f32(db.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(q01)), d));
                vst1q_f32(
                    db.add(8),
                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q23))), d),
                );
                vst1q_f32(db.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(q23)), d));
                vst1q_f32(
                    db.add(16),
                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q45))), d),
                );
                vst1q_f32(db.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(q45)), d));
                vst1q_f32(
                    db.add(24),
                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q67))), d),
                );
                vst1q_f32(db.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(q67)), d));
            }
        }
    }
}

/// CPU backend dispatching SIMD kernels at runtime via cached feature flags + `pulp`.
pub struct CpuSimdBackend {
    arch: Arch,
    device_name: String,
    #[cfg(target_arch = "x86_64")]
    has_avx2_fma: bool,
    #[cfg(target_arch = "x86_64")]
    has_f16c: bool,
}

impl Default for CpuSimdBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuSimdBackend {
    pub fn new() -> Self {
        let arch = Arch::new();
        let name = format!("cpu-simd ({arch:?})");
        #[cfg(target_arch = "x86_64")]
        let (has_avx2_fma, has_f16c) = {
            let avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            let f16c = avx2_fma && is_x86_feature_detected!("f16c");
            (avx2_fma, f16c)
        };
        Self {
            arch,
            device_name: name,
            #[cfg(target_arch = "x86_64")]
            has_avx2_fma,
            #[cfg(target_arch = "x86_64")]
            has_f16c,
        }
    }

    #[inline]
    pub(crate) fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            return unsafe { avx2_fma::dot_f32(a, b) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { neon::dot_f32(a, b) };
        }
        #[allow(unreachable_code)]
        {
            struct Dot<'a> {
                a: &'a [f32],
                b: &'a [f32],
            }
            impl WithSimd for Dot<'_> {
                type Output = f32;
                #[inline(always)]
                fn with_simd<S: Simd>(self, simd: S) -> f32 {
                    let (a_head, a_tail) = S::as_simd_f32s(self.a);
                    let (b_head, b_tail) = S::as_simd_f32s(self.b);
                    let mut acc0 = simd.splat_f32s(0.0);
                    let mut acc1 = simd.splat_f32s(0.0);
                    let mut acc2 = simd.splat_f32s(0.0);
                    let mut acc3 = simd.splat_f32s(0.0);
                    let mut i = 0;
                    while i + 3 < a_head.len() {
                        acc0 = simd.mul_add_f32s(a_head[i], b_head[i], acc0);
                        acc1 = simd.mul_add_f32s(a_head[i + 1], b_head[i + 1], acc1);
                        acc2 = simd.mul_add_f32s(a_head[i + 2], b_head[i + 2], acc2);
                        acc3 = simd.mul_add_f32s(a_head[i + 3], b_head[i + 3], acc3);
                        i += 4;
                    }
                    while i < a_head.len() {
                        acc0 = simd.mul_add_f32s(a_head[i], b_head[i], acc0);
                        i += 1;
                    }
                    let mut sum = simd.reduce_sum_f32s(
                        simd.add_f32s(simd.add_f32s(acc0, acc1), simd.add_f32s(acc2, acc3)),
                    );
                    for (&x, &y) in a_tail.iter().zip(b_tail.iter()) {
                        sum += x * y;
                    }
                    sum
                }
            }
            self.arch.dispatch(Dot { a, b })
        }
    }

    /// Computes `(dot(x, a), dot(x, b))` in a single pass sharing `x` loads (e.g. STFT).
    #[inline]
    pub(crate) fn dot_f32_dual(&self, x: &[f32], a: &[f32], b: &[f32]) -> (f32, f32) {
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            return unsafe { avx2_fma::dot_f32_dual(x, a, b) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { neon::dot_f32_dual(x, a, b) };
        }
        #[allow(unreachable_code)]
        (self.dot_f32(x, a), self.dot_f32(x, b))
    }

    /// Computes `dot(wi, x) + dot(wh, h)` in one interleaved loop (e.g. LSTM gates).
    #[inline]
    pub(crate) fn dot_f32_pair_sum(&self, wi: &[f32], x: &[f32], wh: &[f32], h: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            return unsafe { avx2_fma::dot_f32_pair_sum(wi, x, wh, h) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { neon::dot_f32_pair_sum(wi, x, wh, h) };
        }
        #[allow(unreachable_code)]
        {
            self.dot_f32(wi, x) + self.dot_f32(wh, h)
        }
    }

    #[inline]
    fn dot_f32_bf16(&self, a: &[f32], b_bf16: &[u16]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            return unsafe { avx2_fma::dot_f32_bf16(a, b_bf16) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { neon::dot_f32_bf16(a, b_bf16) };
        }
        #[allow(unreachable_code)]
        {
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let n = a.len().min(b_bf16.len());
            let mut i = 0;
            while i + 4 <= n {
                acc0 += a[i] * bf16_to_f32(b_bf16[i]);
                acc1 += a[i + 1] * bf16_to_f32(b_bf16[i + 1]);
                acc2 += a[i + 2] * bf16_to_f32(b_bf16[i + 2]);
                acc3 += a[i + 3] * bf16_to_f32(b_bf16[i + 3]);
                i += 4;
            }
            let mut sum = (acc0 + acc1) + (acc2 + acc3);
            while i < n {
                sum += a[i] * bf16_to_f32(b_bf16[i]);
                i += 1;
            }
            sum
        }
    }

    #[inline]
    fn dot_f32_f16(&self, a: &[f32], b_f16: &[u16]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.has_f16c {
            return unsafe { avx2_fma::dot_f32_f16(a, b_f16) };
        }
        struct DotF16<'a> {
            a: &'a [f32],
            b: &'a [u16],
        }
        impl WithSimd for DotF16<'_> {
            type Output = f32;
            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> f32 {
                let n = self.a.len().min(self.b.len());
                let mut acc0 = simd.splat_f32s(0.0);
                let mut acc1 = simd.splat_f32s(0.0);
                let lanes = (core::mem::size_of::<S::f32s>() / core::mem::size_of::<f32>()).min(16);
                let mut tmp = [0.0f32; 16];
                let mut i = 0usize;
                let mut toggle = false;
                while i + lanes <= n {
                    for l in 0..lanes {
                        tmp[l] = f16::from_bits(self.b[i + l]).to_f32();
                    }
                    let (bv, _) = S::as_simd_f32s(&tmp[..lanes]);
                    let (av, _) = S::as_simd_f32s(&self.a[i..i + lanes]);
                    if toggle {
                        acc1 = simd.mul_add_f32s(av[0], bv[0], acc1);
                    } else {
                        acc0 = simd.mul_add_f32s(av[0], bv[0], acc0);
                    }
                    toggle = !toggle;
                    i += lanes;
                }
                let mut sum = simd.reduce_sum_f32s(simd.add_f32s(acc0, acc1));
                while i < n {
                    sum += self.a[i] * f16::from_bits(self.b[i]).to_f32();
                    i += 1;
                }
                sum
            }
        }
        self.arch.dispatch(DotF16 { a, b: b_f16 })
    }

    #[inline]
    fn dot_f32_q8_0(&self, x: &[f32], scales: &[f32], qs: &[i8]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            return unsafe { avx2_fma::dot_f32_q8_0(x, scales, qs) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { neon::dot_f32_q8_0(x, scales, qs) };
        }
        #[allow(unreachable_code)]
        {
            let mut total = 0.0f32;
            for (bi, (&scale, qb)) in scales.iter().zip(qs.chunks_exact(32)).enumerate() {
                let xr = &x[bi * 32..(bi + 1) * 32];
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                for j in (0..32).step_by(4) {
                    a0 += xr[j] * qb[j] as f32;
                    a1 += xr[j + 1] * qb[j + 1] as f32;
                    a2 += xr[j + 2] * qb[j + 2] as f32;
                    a3 += xr[j + 3] * qb[j + 3] as f32;
                }
                total += scale * ((a0 + a1) + (a2 + a3));
            }
            total
        }
    }

    #[inline]
    fn dot_f32_q4_0(&self, x: &[f32], scales: &[f32], qs: &[u8]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            return unsafe { avx2_fma::dot_f32_q4_0(x, scales, qs) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { neon::dot_f32_q4_0(x, scales, qs) };
        }
        #[allow(unreachable_code)]
        {
            let mut total = 0.0f32;
            for (bi, (&scale, qb)) in scales.iter().zip(qs.chunks_exact(16)).enumerate() {
                let xr = &x[bi * 32..(bi + 1) * 32];
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                for j in (0..16).step_by(2) {
                    let b0 = qb[j];
                    let b1 = qb[j + 1];
                    a0 += xr[j] * ((b0 & 0x0F) as i32 - 8) as f32;
                    a1 += xr[j + 1] * ((b1 & 0x0F) as i32 - 8) as f32;
                    a2 += xr[j + 16] * (((b0 >> 4) & 0x0F) as i32 - 8) as f32;
                    a3 += xr[j + 17] * (((b1 >> 4) & 0x0F) as i32 - 8) as f32;
                }
                total += scale * ((a0 + a1) + (a2 + a3));
            }
            total
        }
    }

    #[inline]
    fn sum_sq_f32(&self, x: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            return unsafe { avx2_fma::sum_sq_f32(x) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { neon::sum_sq_f32(x) };
        }
        #[allow(unreachable_code)]
        {
            struct SumSq<'a>(&'a [f32]);
            impl WithSimd for SumSq<'_> {
                type Output = f32;
                #[inline(always)]
                fn with_simd<S: Simd>(self, simd: S) -> f32 {
                    let (head, tail) = S::as_simd_f32s(self.0);
                    let mut a0 = simd.splat_f32s(0.0);
                    let mut a1 = simd.splat_f32s(0.0);
                    let mut a2 = simd.splat_f32s(0.0);
                    let mut a3 = simd.splat_f32s(0.0);
                    let mut i = 0;
                    while i + 3 < head.len() {
                        a0 = simd.mul_add_f32s(head[i], head[i], a0);
                        a1 = simd.mul_add_f32s(head[i + 1], head[i + 1], a1);
                        a2 = simd.mul_add_f32s(head[i + 2], head[i + 2], a2);
                        a3 = simd.mul_add_f32s(head[i + 3], head[i + 3], a3);
                        i += 4;
                    }
                    while i < head.len() {
                        a0 = simd.mul_add_f32s(head[i], head[i], a0);
                        i += 1;
                    }
                    let mut sum = simd.reduce_sum_f32s(
                        simd.add_f32s(simd.add_f32s(a0, a1), simd.add_f32s(a2, a3)),
                    );
                    for &v in tail {
                        sum += v * v;
                    }
                    sum
                }
            }
            self.arch.dispatch(SumSq(x))
        }
    }

    #[inline]
    fn rms_norm_scale(&self, x: &[f32], weight: &[f32], scale: f32, out: &mut [f32]) {
        debug_assert_eq!(x.len(), weight.len());
        debug_assert_eq!(x.len(), out.len());
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            unsafe { avx2_fma::rms_norm_scale(x, weight, scale, out) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { neon::rms_norm_scale(x, weight, scale, out) };
            return;
        }
        #[allow(unreachable_code)]
        for i in 0..x.len().min(weight.len()).min(out.len()) {
            out[i] = x[i] * scale * weight[i];
        }
    }

    #[inline]
    fn attn_alpha_add(&self, oh: &mut [f32], vh: &[f32], alpha: f32) {
        debug_assert_eq!(oh.len(), vh.len());
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            unsafe { avx2_fma::attn_alpha_add(oh, vh, alpha) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { neon::attn_alpha_add(oh, vh, alpha) };
            return;
        }
        #[allow(unreachable_code)]
        for (o, &v) in oh.iter_mut().zip(vh.iter()) {
            *o = *o * alpha + v;
        }
    }

    #[inline]
    fn attn_fma(&self, oh: &mut [f32], vh: &[f32], p: f32) {
        debug_assert_eq!(oh.len(), vh.len());
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            unsafe { avx2_fma::attn_fma(oh, vh, p) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { neon::attn_fma(oh, vh, p) };
            return;
        }
        #[allow(unreachable_code)]
        for (o, &v) in oh.iter_mut().zip(vh.iter()) {
            *o += p * v;
        }
    }

    #[inline]
    fn scale_inplace(&self, oh: &mut [f32], s: f32) {
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            unsafe { avx2_fma::scale_inplace(oh, s) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { neon::scale_inplace(oh, s) };
            return;
        }
        #[allow(unreachable_code)]
        for o in oh.iter_mut() {
            *o *= s;
        }
    }

    #[inline]
    fn dequant_bf16(&self, src: &[u16], dst: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            unsafe { avx2_fma::dequant_bf16(src, dst) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { neon::dequant_bf16(src, dst) };
            return;
        }
        #[allow(unreachable_code)]
        for (o, &bits) in dst.iter_mut().zip(src.iter()) {
            *o = bf16_to_f32(bits);
        }
    }

    #[inline]
    fn dequant_f16(&self, src: &[u16], dst: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if self.has_f16c {
            unsafe { avx2_fma::dequant_f16(src, dst) };
            return;
        }
        for (o, &bits) in dst.iter_mut().zip(src.iter()) {
            *o = f16::from_bits(bits).to_f32();
        }
    }

    #[inline]
    fn dequant_q8_0_row(&self, scales: &[f32], qs: &[i8], dst: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            unsafe { avx2_fma::dequant_q8_0_row(scales, qs, dst) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { neon::dequant_q8_0_row(scales, qs, dst) };
            return;
        }
        #[allow(unreachable_code)]
        for (bi, (&d, qb)) in scales.iter().zip(qs.chunks_exact(32)).enumerate() {
            let ob = &mut dst[bi * 32..(bi + 1) * 32];
            for i in 0..32 {
                ob[i] = qb[i] as f32 * d;
            }
        }
    }

    #[inline]
    fn dequant_q4_0_row(&self, scales: &[f32], qs: &[u8], dst: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            unsafe { avx2_fma::dequant_q4_0_row(scales, qs, dst) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { neon::dequant_q4_0_row(scales, qs, dst) };
            return;
        }
        #[allow(unreachable_code)]
        for (bi, (&d, qb)) in scales.iter().zip(qs.chunks_exact(16)).enumerate() {
            let ob = &mut dst[bi * 32..(bi + 1) * 32];
            for i in 0..16 {
                let byte = qb[i];
                ob[i] = ((byte & 0x0F) as i32 - 8) as f32 * d;
                ob[i + 16] = (((byte >> 4) & 0x0F) as i32 - 8) as f32 * d;
            }
        }
    }

    /// Runs `faer` multi-threaded GEMM for F32 matrices:
    /// `out[rows, n] = x[rows, k] * w[n, k]^T`.
    pub(crate) fn linear_faer_f32(
        &self,
        x: &[f32],
        rows: usize,
        k: usize,
        w: &[f32],
        n: usize,
        out: &mut [f32],
    ) {
        let a = MatRef::from_column_major_slice(x, k, rows);
        let wt = MatRef::from_column_major_slice(w, k, n);
        let mut ct = MatMut::from_column_major_slice_mut(out, n, rows);
        let par = if rows * n * k >= 128 * 1024 {
            Par::rayon(0)
        } else {
            Par::Seq
        };
        matmul(ct.as_mut(), Accum::Replace, wt.transpose(), a, 1.0f32, par);
    }

    /// Panel-dequantizes packed weights (`Bf16`, `F16`, `Q8_0`, `Q4_0`) into a reusable
    /// L2/L3-sized F32 tile (SIMD-accelerated & parallelized for large panels) and
    /// dispatches `faer` GEMM — eliminating repeated per-row dequantization.
    fn linear_panel_faer(
        &self,
        x: &[f32],
        rows: usize,
        w: &LinearWeight,
        out: &mut [f32],
        fill_panel: impl Fn(usize, usize, &mut [f32]) + Sync,
    ) {
        let k = w.in_features();
        let n = w.out_features();
        let panel_n = 512usize.min(n);
        let mut panel = vec![0.0f32; panel_n * k];
        let mut tmp = vec![0.0f32; rows * panel_n];
        let mut n0 = 0;
        while n0 < n {
            let cur_n = panel_n.min(n - n0);
            let dst = &mut panel[..cur_n * k];
            fill_panel(n0, cur_n, dst);
            let tmp_slice = &mut tmp[..rows * cur_n];
            self.linear_faer_f32(x, rows, k, dst, cur_n, tmp_slice);
            for r in 0..rows {
                let o_slice = &mut out[r * n + n0..r * n + n0 + cur_n];
                let t_slice = &tmp_slice[r * cur_n..(r + 1) * cur_n];
                if let Some(b) = w.bias() {
                    let bs = &b[n0..n0 + cur_n];
                    for i in 0..cur_n {
                        o_slice[i] = t_slice[i] + bs[i];
                    }
                } else {
                    o_slice.copy_from_slice(t_slice);
                }
            }
            n0 += cur_n;
        }
    }

    #[inline]
    fn compute_gemv1(&self, xv: &[f32], w: &LinearWeight, col: usize) -> f32 {
        let k = w.in_features();
        let mut acc = match w.data() {
            PackedWeightData::F32(wf) => self.dot_f32(xv, &wf[col * k..(col + 1) * k]),
            PackedWeightData::Bf16(wb) => self.dot_f32_bf16(xv, &wb[col * k..(col + 1) * k]),
            PackedWeightData::F16(wh) => self.dot_f32_f16(xv, &wh[col * k..(col + 1) * k]),
            PackedWeightData::Q8_0 {
                scales,
                qs,
                blocks_per_row,
            } => self.dot_f32_q8_0(
                xv,
                &scales[col * blocks_per_row..(col + 1) * blocks_per_row],
                &qs[col * k..(col + 1) * k],
            ),
            PackedWeightData::Q4_0 {
                scales,
                qs,
                blocks_per_row,
            } => {
                let qb = blocks_per_row * 16;
                self.dot_f32_q4_0(
                    xv,
                    &scales[col * blocks_per_row..(col + 1) * blocks_per_row],
                    &qs[col * qb..(col + 1) * qb],
                )
            }
        };
        if let Some(b) = w.bias() {
            acc += b[col];
        }
        acc
    }
}

impl ComputeBackend for CpuSimdBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::CpuSimd
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn linear(&self, x: &[f32], rows: usize, w: &LinearWeight, out: &mut [f32]) -> Result<()> {
        check_linear_dims(x, rows, w, out)?;
        let k = w.in_features();
        let n = w.out_features();
        if rows == 0 || n == 0 {
            return Ok(());
        }

        // Fast path: panel-dequantized (SIMD + parallel) or direct F32 faer GEMM for prefill.
        if rows >= 8 && rows * n >= 1024 {
            match w.data() {
                PackedWeightData::F32(wf) => {
                    self.linear_faer_f32(x, rows, k, wf, n, out);
                    if let Some(b) = w.bias() {
                        for row in out.chunks_exact_mut(n) {
                            for (o, &bv) in row.iter_mut().zip(b.iter()) {
                                *o += bv;
                            }
                        }
                    }
                    return Ok(());
                }
                PackedWeightData::Bf16(wb) if k * n >= 32 * 1024 => {
                    self.linear_panel_faer(x, rows, w, out, |n0, cur_n, dst| {
                        let src = &wb[n0 * k..(n0 + cur_n) * k];
                        if cur_n * k >= 64 * 1024 {
                            dst.par_chunks_mut(k)
                                .zip(src.par_chunks(k))
                                .for_each(|(d, s)| self.dequant_bf16(s, d));
                        } else {
                            self.dequant_bf16(src, dst);
                        }
                    });
                    return Ok(());
                }
                PackedWeightData::F16(wh) if k * n >= 32 * 1024 => {
                    self.linear_panel_faer(x, rows, w, out, |n0, cur_n, dst| {
                        let src = &wh[n0 * k..(n0 + cur_n) * k];
                        if cur_n * k >= 64 * 1024 {
                            dst.par_chunks_mut(k)
                                .zip(src.par_chunks(k))
                                .for_each(|(d, s)| self.dequant_f16(s, d));
                        } else {
                            self.dequant_f16(src, dst);
                        }
                    });
                    return Ok(());
                }
                PackedWeightData::Q8_0 {
                    scales,
                    qs,
                    blocks_per_row,
                } if k * n >= 32 * 1024 => {
                    let bpr = *blocks_per_row;
                    self.linear_panel_faer(x, rows, w, out, |n0, cur_n, dst| {
                        let work = |(r, o_slice): (usize, &mut [f32])| {
                            let row_idx = n0 + r;
                            self.dequant_q8_0_row(
                                &scales[row_idx * bpr..(row_idx + 1) * bpr],
                                &qs[row_idx * k..(row_idx + 1) * k],
                                o_slice,
                            );
                        };
                        if cur_n * k >= 64 * 1024 {
                            dst.par_chunks_exact_mut(k).enumerate().for_each(work);
                        } else {
                            dst.chunks_exact_mut(k).enumerate().for_each(work);
                        }
                    });
                    return Ok(());
                }
                PackedWeightData::Q4_0 {
                    scales,
                    qs,
                    blocks_per_row,
                } if k * n >= 32 * 1024 => {
                    let bpr = *blocks_per_row;
                    let qb = bpr * 16;
                    self.linear_panel_faer(x, rows, w, out, |n0, cur_n, dst| {
                        let work = |(r, o_slice): (usize, &mut [f32])| {
                            let row_idx = n0 + r;
                            self.dequant_q4_0_row(
                                &scales[row_idx * bpr..(row_idx + 1) * bpr],
                                &qs[row_idx * qb..(row_idx + 1) * qb],
                                o_slice,
                            );
                        };
                        if cur_n * k >= 64 * 1024 {
                            dst.par_chunks_exact_mut(k).enumerate().for_each(work);
                        } else {
                            dst.chunks_exact_mut(k).enumerate().for_each(work);
                        }
                    });
                    return Ok(());
                }
                _ => {}
            }
        }

        // Parallelize across output columns for single-token decode (sequential 1-row
        // streaming keeps x hot in L1d and avoids multi-stream prefetcher contention).
        let use_par = rows.saturating_mul(n).saturating_mul(k) >= 256 * 1024;
        if rows == 1 {
            let xv = &x[..k];
            if use_par {
                out.par_iter_mut()
                    .enumerate()
                    .for_each(|(col, slot)| *slot = self.compute_gemv1(xv, w, col));
            } else {
                for (col, slot) in out.iter_mut().enumerate() {
                    *slot = self.compute_gemv1(xv, w, col);
                }
            }
            return Ok(());
        }

        let compute_row = |(r, out_row): (usize, &mut [f32])| {
            let xr = &x[r * k..(r + 1) * k];
            for (col, slot) in out_row.iter_mut().enumerate() {
                *slot = self.compute_gemv1(xr, w, col);
            }
        };

        if use_par {
            out.par_chunks_exact_mut(n)
                .enumerate()
                .for_each(compute_row);
        } else {
            out.chunks_exact_mut(n).enumerate().for_each(compute_row);
        }
        Ok(())
    }

    fn rms_norm(
        &self,
        x: &[f32],
        rows: usize,
        dim: usize,
        weight: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> Result<()> {
        if dim == 0 {
            return Err(EngineError::InvalidInput("rms_norm dim must be > 0".into()));
        }
        let total = checked_mul(rows, dim, "rms_norm")?;
        if x.len() != total || out.len() != total || weight.len() != dim {
            return Err(EngineError::InvalidInput(
                "rms_norm buffer length mismatch".into(),
            ));
        }
        let inv_dim = 1.0 / dim as f32;
        for r in 0..rows {
            let xr = &x[r * dim..(r + 1) * dim];
            let or = &mut out[r * dim..(r + 1) * dim];
            let ss = self.sum_sq_f32(xr);
            let scale = 1.0 / (ss * inv_dim + eps).sqrt();
            self.rms_norm_scale(xr, weight, scale, or);
        }
        Ok(())
    }

    fn rope_neox(
        &self,
        x: &mut [f32],
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> Result<()> {
        if !head_dim.is_multiple_of(2) {
            return Err(EngineError::InvalidInput(format!(
                "rope_neox requires even head_dim, got {head_dim}"
            )));
        }
        let total = checked_mul(checked_mul(seq_len, num_heads, "rope")?, head_dim, "rope")?;
        if x.len() != total {
            return Err(EngineError::InvalidInput(
                "rope_neox buffer length mismatch".into(),
            ));
        }
        let half = head_dim / 2;
        if half == 0 || seq_len == 0 || num_heads == 0 {
            return Ok(());
        }
        // Avoid heap allocation for standard head sizes (head_dim <= 512).
        let mut stack_inv = [0.0f32; 256];
        let mut stack_cos = [0.0f32; 256];
        let mut stack_sin = [0.0f32; 256];
        let mut heap_inv = Vec::new();
        let mut heap_cos = Vec::new();
        let mut heap_sin = Vec::new();
        let (inv_freq, cos_buf, sin_buf) = if half <= 256 {
            (
                &mut stack_inv[..half],
                &mut stack_cos[..half],
                &mut stack_sin[..half],
            )
        } else {
            heap_inv.resize(half, 0.0);
            heap_cos.resize(half, 0.0);
            heap_sin.resize(half, 0.0);
            (&mut heap_inv[..], &mut heap_cos[..], &mut heap_sin[..])
        };
        for (i, slot) in inv_freq.iter_mut().enumerate() {
            *slot = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
        }
        // Compute sin/cos once per position and reuse across all heads.
        for t in 0..seq_len {
            let pos = (pos_offset + t) as f32;
            for i in 0..half {
                let (s, c) = (pos * inv_freq[i]).sin_cos();
                sin_buf[i] = s;
                cos_buf[i] = c;
            }
            for h in 0..num_heads {
                let base = (t * num_heads + h) * head_dim;
                for i in 0..half {
                    let x0 = x[base + i];
                    let x1 = x[base + half + i];
                    x[base + i] = x0 * cos_buf[i] - x1 * sin_buf[i];
                    x[base + half + i] = x1 * cos_buf[i] + x0 * sin_buf[i];
                }
            }
        }
        Ok(())
    }

    fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<()> {
        if gate.len() != up.len() || gate.len() != out.len() {
            return Err(EngineError::InvalidInput(
                "swiglu buffer length mismatch".into(),
            ));
        }
        for ((o, &g), &u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
            *o = silu(g) * u;
        }
        Ok(())
    }

    fn silu_inplace(&self, x: &mut [f32]) -> Result<()> {
        if x.len() >= 32_768 {
            x.par_chunks_mut(16_384).for_each(|chunk| {
                for v in chunk.iter_mut() {
                    *v = silu(*v);
                }
            });
        } else {
            for v in x.iter_mut() {
                *v = silu(*v);
            }
        }
        Ok(())
    }

    fn glu_sigmoid(&self, x: &[f32], rows: usize, dim: usize, out: &mut [f32]) -> Result<()> {
        let out_len = checked_mul(rows, dim, "glu_sigmoid")?;
        let in_len = checked_mul(out_len, 2, "glu_sigmoid")?;
        if x.len() != in_len || out.len() != out_len {
            return Err(EngineError::InvalidInput(
                "glu_sigmoid buffer length mismatch".into(),
            ));
        }
        for r in 0..rows {
            let a = &x[r * 2 * dim..r * 2 * dim + dim];
            let b = &x[r * 2 * dim + dim..(r + 1) * 2 * dim];
            let o = &mut out[r * dim..(r + 1) * dim];
            for i in 0..dim {
                o[i] = a[i] * sigmoid(b[i]);
            }
        }
        Ok(())
    }

    fn attention_gqa(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        causal: bool,
        pos_offset: usize,
        valid_kv: Option<usize>,
        out: &mut [f32],
    ) -> Result<()> {
        if n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) || head_dim == 0 {
            return Err(EngineError::InvalidInput(
                "invalid attention head configuration".into(),
            ));
        }
        let q_sz = checked_mul(checked_mul(q_len, n_heads, "attn q")?, head_dim, "attn q")?;
        let kv_sz = checked_mul(
            checked_mul(kv_len, n_kv_heads, "attn kv")?,
            head_dim,
            "attn kv",
        )?;
        if q.len() != q_sz || out.len() != q_sz || k.len() != kv_sz || v.len() != kv_sz {
            return Err(EngineError::InvalidInput(
                "attention_gqa buffer length mismatch".into(),
            ));
        }

        let scale = 1.0 / (head_dim as f32).sqrt();
        let n_rep = n_heads / n_kv_heads;
        let kv_limit = valid_kv.unwrap_or(kv_len).min(kv_len);

        // Online-softmax attention with SIMD Q·K, rescale+add, FMA, and final scale.
        let compute_q = |(qi, out_q): (usize, &mut [f32])| {
            let k_end = if causal {
                (pos_offset.saturating_add(qi).saturating_add(1)).min(kv_limit)
            } else {
                kv_limit
            };
            for hi in 0..n_heads {
                let kvh = hi / n_rep;
                let qh = &q[(qi * n_heads + hi) * head_dim..(qi * n_heads + hi + 1) * head_dim];
                let oh = &mut out_q[hi * head_dim..(hi + 1) * head_dim];
                oh.fill(0.0);

                if k_end == 0 {
                    continue;
                }
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                for ki in 0..k_end {
                    let kv_base = (ki * n_kv_heads + kvh) * head_dim;
                    let kh = &k[kv_base..kv_base + head_dim];
                    let vh = &v[kv_base..kv_base + head_dim];
                    let score = self.dot_f32(qh, kh) * scale;
                    if score == f32::NEG_INFINITY {
                        continue;
                    }
                    if score > m {
                        let alpha = if m == f32::NEG_INFINITY {
                            0.0
                        } else {
                            (m - score).exp()
                        };
                        l = l * alpha + 1.0;
                        self.attn_alpha_add(oh, vh, alpha);
                        m = score;
                    } else {
                        let p = (score - m).exp();
                        l += p;
                        self.attn_fma(oh, vh, p);
                    }
                }
                if l > 0.0 {
                    self.scale_inplace(oh, 1.0 / l);
                }
            }
        };

        if q_len.saturating_mul(n_heads).saturating_mul(kv_len) >= 64 * 1024 {
            out.par_chunks_exact_mut(n_heads * head_dim)
                .enumerate()
                .for_each(compute_q);
        } else {
            out.chunks_exact_mut(n_heads * head_dim)
                .enumerate()
                .for_each(compute_q);
        }
        Ok(())
    }

    fn depthwise_conv1d_time_major(
        &self,
        x: &[f32],
        seq_len: usize,
        channels: usize,
        weight: &[f32],
        bias: &[f32],
        kernel_size: usize,
        padding: usize,
        apply_silu: bool,
        out: &mut [f32],
    ) -> Result<()> {
        let total = checked_mul(seq_len, channels, "dwconv1d")?;
        let w_len = checked_mul(channels, kernel_size, "dwconv1d weight")?;
        if x.len() != total || out.len() != total || weight.len() != w_len || bias.len() != channels
        {
            return Err(EngineError::InvalidInput(
                "depthwise_conv1d buffer length mismatch".into(),
            ));
        }
        for t in 0..seq_len {
            let out_row = &mut out[t * channels..(t + 1) * channels];
            for c in 0..channels {
                let mut acc = bias[c];
                let wc = &weight[c * kernel_size..(c + 1) * kernel_size];
                for k in 0..kernel_size {
                    let ti = t as isize + k as isize - padding as isize;
                    if ti >= 0 && (ti as usize) < seq_len {
                        acc += x[ti as usize * channels + c] * wc[k];
                    }
                }
                out_row[c] = if apply_silu { silu(acc) } else { acc };
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_simd_dot_matches_scalar_across_tail_lengths() {
        let cpu = CpuSimdBackend::new();
        for n in [
            0usize, 1, 3, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 96, 129, 257,
        ] {
            let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin()).collect();
            let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.23).cos()).collect();
            let expected: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            let got = cpu.dot_f32(&a, &b);
            assert!(
                (got - expected).abs() < 1e-4,
                "n={n}: got={got}, expected={expected}"
            );
            let b_bf16: Vec<u16> = b
                .iter()
                .map(|&v| half::bf16::from_f32(v).to_bits())
                .collect();
            let exp_bf16: f32 = a
                .iter()
                .zip(b_bf16.iter())
                .map(|(x, &bits)| x * bf16_to_f32(bits))
                .sum();
            let got_bf16 = cpu.dot_f32_bf16(&a, &b_bf16);
            assert!(
                (got_bf16 - exp_bf16).abs() < 1e-4,
                "bf16 n={n}: got={got_bf16}, expected={exp_bf16}"
            );
            let b_f16: Vec<u16> = b.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            let exp_f16: f32 = a
                .iter()
                .zip(b_f16.iter())
                .map(|(x, &bits)| x * f16::from_bits(bits).to_f32())
                .sum();
            let got_f16 = cpu.dot_f32_f16(&a, &b_f16);
            assert!(
                (got_f16 - exp_f16).abs() < 1e-4,
                "f16 n={n}: got={got_f16}, expected={exp_f16}"
            );
        }
    }

    #[test]
    fn cpu_simd_q8_and_q4_gemv_match_reference() {
        let cpu = CpuSimdBackend::new();
        let rows = 11usize;
        let k = 128usize;
        let wf: Vec<f32> = (0..rows * k)
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.071).cos()).collect();
        let bias: Vec<f32> = (0..rows).map(|i| i as f32 * 0.01).collect();

        let w_f32 = LinearWeight::from_f32(rows, k, wf.clone(), Some(bias.clone())).unwrap();
        let w_q8 = w_f32.quantize_q8_0().unwrap();
        let w_q4 = LinearWeight::from_tensor(
            &crate::tensor::TensorData {
                dtype: crate::tensor::Dtype::Q4_0,
                shape: vec![rows, k],
                data: LinearWeight::pack_f32_to_q4_0_gguf_bytes(&wf).unwrap(),
            },
            Some(bias.clone()),
        )
        .unwrap();

        let mut y_q8 = vec![0.0f32; rows];
        cpu.linear(&x, 1, &w_q8, &mut y_q8).unwrap();
        let q8_ref = w_q8.to_f32_row_major().unwrap();
        for r in 0..rows {
            let mut exp = bias[r];
            for j in 0..k {
                exp += x[j] * q8_ref[r * k + j];
            }
            assert!(
                (y_q8[r] - exp).abs() < 1e-4,
                "q8 row {r}: {} vs {exp}",
                y_q8[r]
            );
        }

        let mut y_q4 = vec![0.0f32; rows];
        cpu.linear(&x, 1, &w_q4, &mut y_q4).unwrap();
        let q4_ref = w_q4.to_f32_row_major().unwrap();
        for r in 0..rows {
            let mut exp = bias[r];
            for j in 0..k {
                exp += x[j] * q4_ref[r * k + j];
            }
            assert!(
                (y_q4[r] - exp).abs() < 1e-4,
                "q4 row {r}: {} vs {exp}",
                y_q4[r]
            );
        }
    }

    #[test]
    fn cpu_simd_aux_helpers_match_scalar_across_tail_lengths() {
        let cpu = CpuSimdBackend::new();
        for n in [0usize, 1, 3, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 97] {
            let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin()).collect();
            let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.19).cos()).collect();
            let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.27).sin()).collect();
            let h: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.31).cos()).collect();

            let (dr, di) = cpu.dot_f32_dual(&x, &a, &b);
            let er: f32 = x.iter().zip(&a).map(|(u, v)| u * v).sum();
            let ei: f32 = x.iter().zip(&b).map(|(u, v)| u * v).sum();
            assert!(
                (dr - er).abs() < 1e-4 && (di - ei).abs() < 1e-4,
                "dual n={n}"
            );

            let ps = cpu.dot_f32_pair_sum(&a, &x, &b, &h);
            let eps: f32 = (0..n).map(|i| a[i] * x[i] + b[i] * h[i]).sum();
            assert!((ps - eps).abs() < 1e-4, "pair_sum n={n}: {ps} vs {eps}");

            let ss = cpu.sum_sq_f32(&x);
            let ess: f32 = x.iter().map(|v| v * v).sum();
            assert!((ss - ess).abs() < 1e-4, "sum_sq n={n}: {ss} vs {ess}");

            let mut rn = vec![0.0f32; n];
            cpu.rms_norm_scale(&x, &a, 0.75, &mut rn);
            for i in 0..n {
                assert!((rn[i] - x[i] * 0.75 * a[i]).abs() < 1e-5, "rms n={n}");
            }

            let mut aa = x.clone();
            cpu.attn_alpha_add(&mut aa, &a, 0.4);
            for i in 0..n {
                assert!(
                    (aa[i] - (x[i] * 0.4 + a[i])).abs() < 1e-5,
                    "alpha_add n={n}"
                );
            }

            let mut af = x.clone();
            cpu.attn_fma(&mut af, &b, 0.6);
            for i in 0..n {
                assert!((af[i] - (x[i] + 0.6 * b[i])).abs() < 1e-5, "fma n={n}");
            }

            let mut sc = x.clone();
            cpu.scale_inplace(&mut sc, 1.25);
            for i in 0..n {
                assert!((sc[i] - x[i] * 1.25).abs() < 1e-5, "scale n={n}");
            }

            let bf: Vec<u16> = x
                .iter()
                .map(|&v| half::bf16::from_f32(v).to_bits())
                .collect();
            let mut db = vec![0.0f32; n];
            cpu.dequant_bf16(&bf, &mut db);
            for i in 0..n {
                assert_eq!(
                    db[i].to_bits(),
                    bf16_to_f32(bf[i]).to_bits(),
                    "deq_bf16 n={n}"
                );
            }

            let fh: Vec<u16> = x.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            let mut df = vec![0.0f32; n];
            cpu.dequant_f16(&fh, &mut df);
            for i in 0..n {
                assert_eq!(
                    df[i].to_bits(),
                    f16::from_bits(fh[i]).to_f32().to_bits(),
                    "deq_f16 n={n}"
                );
            }
        }
        // Verify Q8_0 / Q4_0 row dequant helpers against scalar reference.
        let k = 96usize;
        let wf: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.05).sin()).collect();
        let w_f32 = LinearWeight::from_f32(1, k, wf.clone(), None).unwrap();
        let w_q8 = w_f32.quantize_q8_0().unwrap();
        if let PackedWeightData::Q8_0 { scales, qs, .. } = w_q8.data() {
            let mut out = vec![0.0f32; k];
            cpu.dequant_q8_0_row(scales, qs, &mut out);
            let exp = w_q8.to_f32_row_major().unwrap();
            assert_eq!(out, exp);
        }
        let w_q4 = LinearWeight::from_tensor(
            &crate::tensor::TensorData {
                dtype: crate::tensor::Dtype::Q4_0,
                shape: vec![1, k],
                data: LinearWeight::pack_f32_to_q4_0_gguf_bytes(&wf).unwrap(),
            },
            None,
        )
        .unwrap();
        if let PackedWeightData::Q4_0 { scales, qs, .. } = w_q4.data() {
            let mut out = vec![0.0f32; k];
            cpu.dequant_q4_0_row(scales, qs, &mut out);
            let exp = w_q4.to_f32_row_major().unwrap();
            assert_eq!(out, exp);
        }
    }
}
