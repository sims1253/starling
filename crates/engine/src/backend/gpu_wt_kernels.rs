//! Transposed-weight (`W^T`) FP16/Q4_0/Q8_0 GEMM, fused SwiGLU, 4-row/wave GEMV,
//! FP16 pointwise Conv2d, Flash-Decode Split-KV, and zero-barrier plane-native kernels.
//!
//! Why `W^T` layout (`[K, N]` / `[K/8, N]` / `[K/4, N]`) matters on GPUs:
//! - Adjacent threads in a warp/wave load adjacent `N` columns via coalesced 128-bit
//!   `Vector<u32, 4>` / 64-bit `Vector<f16, 4>` transactions instead of strided scalar reads.
//! - Loop-invariant clamping of `m` and `n` indices removes ALL control-flow branches from
//!   the inner K-loop (preventing RADV/LLVM descriptor reloads and memory stalls).
//! - Mapping `CUBE_POS_X` along `M` and `CUBE_POS_Y` along `N` reuses weights in L2 across
//!   consecutive M-tiles.
//! - Strided `tx` & `tx + 16` LDS reads eliminate 2-way bank conflicts on `Shared<[Vector<f16, 4>]>`.

use cubecl::prelude::*;
use half::f16;

#[cube]
pub(crate) fn clamp_f16_vec4(v: Vector<f32, Const<4>>) -> Vector<f16, Const<4>> {
    let hi = Vector::<f32, Const<4>>::new(65504.0f32);
    let lo = Vector::<f32, Const<4>>::new(-65504.0f32);
    Vector::<f16, Const<4>>::cast_from(v.clamp(lo, hi))
}

// ---------------------------------------------------------------------------
// 1. Packed Q4_0 W^T GEMM (`scales_f16: [K/32, N/4]`, `qs_u32: [K/8, N/4]`)
// ---------------------------------------------------------------------------

/// 32×128 `Q4_0` `W^T` GEMM (128 threads, `BK=32`, 4×8 outputs/thread, `v_pk_fma_f16`).
///
/// Requires `k_dim % 32 == 0`, `n_dim % 4 == 0`, `rows >= 1`.
/// Launch: `CubeCount::Static(rows.div_ceil(32), n_dim.div_ceil(128), 1)`, `CubeDim::new_1d(128)`.
#[cube(launch_unchecked)]
pub fn gemm_q4_0_wt_32x128_bk32_kernel(
    x: &[Vector<f32, Const<4>>],
    w_scales: &[Vector<f16, Const<4>>],
    w_qs: &[Vector<u32, Const<4>>],
    bias: &[f32],
    out: &mut [Vector<f32, Const<4>>],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    res_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize; // 0..8 -> 4 rows (32)
    let tx = tid % 16usize; // 0..16 -> tx & tx+16 vec4s (128 cols)
    let base_m = CUBE_POS_X as usize * 32usize;
    let base_nv = CUBE_POS_Y as usize * 32usize;
    let m_u = rows as usize;
    let k_v4 = (k_dim as usize) / 4usize;
    let n_v4 = (n_dim as usize) / 4usize;

    let mut sm_x: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * 9usize);
    let mut sm_w: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * 33usize);

    let z32 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c00 = z32;
    let mut c01 = z32;
    let mut c10 = z32;
    let mut c11 = z32;
    let mut c20 = z32;
    let mut c21 = z32;
    let mut c30 = z32;
    let mut c31 = z32;
    let z16 = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
    let neg8 = Vector::<f16, Const<4>>::new(f16::cast_from(-8.0f32));

    // Loop-invariant clamped X indices (64 tasks for tid < 64: 8 m_v4 × 8 k_v4).
    let x_k4 = tid % 8usize;
    let x_mv = (tid % 64usize) / 8usize;
    let xm0 = base_m + x_mv * 4usize;
    let xr0 = if xm0 < m_u { xm0 } else { m_u - 1usize };
    let xr1 = if xm0 + 1usize < m_u {
        xm0 + 1usize
    } else {
        m_u - 1usize
    };
    let xr2 = if xm0 + 2usize < m_u {
        xm0 + 2usize
    } else {
        m_u - 1usize
    };
    let xr3 = if xm0 + 3usize < m_u {
        xm0 + 3usize
    } else {
        m_u - 1usize
    };

    // Loop-invariant clamped W indices (128 tasks: 32 n_v4 × 4 k8 -> 1 load/thread).
    let w_nv = tid % 32usize;
    let w_k8 = tid / 32usize;
    let gnv_raw = base_nv + w_nv;
    let gnv = if gnv_raw < n_v4 {
        gnv_raw
    } else {
        n_v4 - 1usize
    };

    let num_kt = k_dim / 32u32;
    let mut kt = 0u32;
    while kt < num_kt {
        let kt_us = kt as usize;
        let sc = w_scales[kt_us * n_v4 + gnv];
        let qs = w_qs[(kt_us * 4usize + w_k8) * n_v4 + gnv];

        if tid < 64usize {
            let xk4 = kt_us * 8usize + x_k4;
            let r0 = clamp_f16_vec4(x[xr0 * k_v4 + xk4]);
            let r1 = clamp_f16_vec4(x[xr1 * k_v4 + xk4]);
            let r2 = clamp_f16_vec4(x[xr2 * k_v4 + xk4]);
            let r3 = clamp_f16_vec4(x[xr3 * k_v4 + xk4]);
            let kb_x = x_k4 * 4usize;
            #[unroll]
            for j in 0..4usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                v.insert(0usize, r0.extract(j));
                v.insert(1usize, r1.extract(j));
                v.insert(2usize, r2.extract(j));
                v.insert(3usize, r3.extract(j));
                sm_x[(kb_x + j) * 9usize + x_mv] = v;
            }
        }

        let q0 = qs.extract(0usize);
        let q1 = qs.extract(1usize);
        let q2 = qs.extract(2usize);
        let q3 = qs.extract(3usize);
        let neg8s = neg8 * sc;
        let kb_w = w_k8 * 8usize;
        #[unroll]
        for j in 0..8usize {
            let sh = (j * 4usize) as u32;
            let mut nv = Vector::<f16, Const<4>>::empty();
            nv.insert(0usize, f16::cast_from((q0 >> sh) & 0xFu32));
            nv.insert(1usize, f16::cast_from((q1 >> sh) & 0xFu32));
            nv.insert(2usize, f16::cast_from((q2 >> sh) & 0xFu32));
            nv.insert(3usize, f16::cast_from((q3 >> sh) & 0xFu32));
            sm_w[(kb_w + j) * 33usize + w_nv] = nv * sc + neg8s;
        }
        sync_cube();

        let mut t00 = z16;
        let mut t01 = z16;
        let mut t10 = z16;
        let mut t11 = z16;
        let mut t20 = z16;
        let mut t21 = z16;
        let mut t30 = z16;
        let mut t31 = z16;
        #[unroll]
        for p in 0..16usize {
            let a = sm_x[p * 9usize + ty];
            let wb = p * 33usize + tx;
            let b0 = sm_w[wb];
            let b1 = sm_w[wb + 16usize];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            t00 += b0 * a0;
            t01 += b1 * a0;
            t10 += b0 * a1;
            t11 += b1 * a1;
            t20 += b0 * a2;
            t21 += b1 * a2;
            t30 += b0 * a3;
            t31 += b1 * a3;
        }
        c00 += Vector::<f32, Const<4>>::cast_from(t00);
        c01 += Vector::<f32, Const<4>>::cast_from(t01);
        c10 += Vector::<f32, Const<4>>::cast_from(t10);
        c11 += Vector::<f32, Const<4>>::cast_from(t11);
        c20 += Vector::<f32, Const<4>>::cast_from(t20);
        c21 += Vector::<f32, Const<4>>::cast_from(t21);
        c30 += Vector::<f32, Const<4>>::cast_from(t30);
        c31 += Vector::<f32, Const<4>>::cast_from(t31);
        t00 = z16;
        t01 = z16;
        t10 = z16;
        t11 = z16;
        t20 = z16;
        t21 = z16;
        t30 = z16;
        t31 = z16;
        #[unroll]
        for p in 16..32usize {
            let a = sm_x[p * 9usize + ty];
            let wb = p * 33usize + tx;
            let b0 = sm_w[wb];
            let b1 = sm_w[wb + 16usize];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            t00 += b0 * a0;
            t01 += b1 * a0;
            t10 += b0 * a1;
            t11 += b1 * a1;
            t20 += b0 * a2;
            t21 += b1 * a2;
            t30 += b0 * a3;
            t31 += b1 * a3;
        }
        c00 += Vector::<f32, Const<4>>::cast_from(t00);
        c01 += Vector::<f32, Const<4>>::cast_from(t01);
        c10 += Vector::<f32, Const<4>>::cast_from(t10);
        c11 += Vector::<f32, Const<4>>::cast_from(t11);
        c20 += Vector::<f32, Const<4>>::cast_from(t20);
        c21 += Vector::<f32, Const<4>>::cast_from(t21);
        c30 += Vector::<f32, Const<4>>::cast_from(t30);
        c31 += Vector::<f32, Const<4>>::cast_from(t31);
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nv0 = base_nv + tx;
    let nv1 = nv0 + 16usize;
    let mut bv0 = z32;
    let mut bv1 = z32;
    if has_bias != 0u32 {
        if nv0 < n_v4 {
            let nr0 = nv0 * 4usize;
            #[unroll]
            for j in 0..4usize {
                bv0.insert(j, bias[nr0 + j]);
            }
        }
        if nv1 < n_v4 {
            let nr1 = nv1 * 4usize;
            #[unroll]
            for j in 0..4usize {
                bv1.insert(j, bias[nr1 + j]);
            }
        }
    }
    let rs = Vector::<f32, Const<4>>::new(res_scale);
    #[unroll]
    for ri in 0..4usize {
        let r = mr + ri;
        if r < m_u {
            let v0 = if ri == 0usize {
                c00
            } else if ri == 1usize {
                c10
            } else if ri == 2usize {
                c20
            } else {
                c30
            } + bv0;
            let v1 = if ri == 0usize {
                c01
            } else if ri == 1usize {
                c11
            } else if ri == 2usize {
                c21
            } else {
                c31
            } + bv1;
            let ob = r * n_v4;
            if add_residual != 0u32 {
                if nv0 < n_v4 {
                    out[ob + nv0] = out[ob + nv0] + v0 * rs;
                }
                if nv1 < n_v4 {
                    out[ob + nv1] = out[ob + nv1] + v1 * rs;
                }
            } else {
                if nv0 < n_v4 {
                    out[ob + nv0] = v0;
                }
                if nv1 < n_v4 {
                    out[ob + nv1] = v1;
                }
            }
        }
    }
}

/// 64×128 `Q4_0` `W^T` GEMM (256 threads, `BK=32`, 4×8 outputs/thread, `v_pk_fma_f16`).
///
/// Waves 0-1 load X in parallel with waves 2-3 loading and unpacking Q4_0 W.
/// Launch: `CubeCount::Static(rows.div_ceil(64), n_dim.div_ceil(128), 1)`, `CubeDim::new_1d(256)`.
#[cube(launch_unchecked)]
pub fn gemm_q4_0_wt_64x128_bk32_kernel(
    x: &[Vector<f32, Const<4>>],
    w_scales: &[Vector<f16, Const<4>>],
    w_qs: &[Vector<u32, Const<4>>],
    bias: &[f32],
    out: &mut [Vector<f32, Const<4>>],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    res_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize; // 0..16 -> 4 rows (64)
    let tx = tid % 16usize; // 0..16 -> tx & tx+16 vec4s (128 cols)
    let base_m = CUBE_POS_X as usize * 64usize;
    let base_nv = CUBE_POS_Y as usize * 32usize;
    let m_u = rows as usize;
    let k_v4 = (k_dim as usize) / 4usize;
    let n_v4 = (n_dim as usize) / 4usize;

    let mut sm_x: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * 17usize);
    let mut sm_w: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * 33usize);

    let z32 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c00 = z32;
    let mut c01 = z32;
    let mut c10 = z32;
    let mut c11 = z32;
    let mut c20 = z32;
    let mut c21 = z32;
    let mut c30 = z32;
    let mut c31 = z32;
    let z16 = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
    let neg8 = Vector::<f16, Const<4>>::new(f16::cast_from(-8.0f32));

    // tid < 128 -> X (16 m_v4 × 8 k_v4 = 128 tasks); tid >= 128 -> W (32 n_v4 × 4 k8 = 128 tasks).
    let sub = tid % 128usize;
    let x_k4 = sub % 8usize;
    let x_mv = sub / 8usize;
    let xm0 = base_m + x_mv * 4usize;
    let xr0 = if xm0 < m_u { xm0 } else { m_u - 1usize };
    let xr1 = if xm0 + 1usize < m_u {
        xm0 + 1usize
    } else {
        m_u - 1usize
    };
    let xr2 = if xm0 + 2usize < m_u {
        xm0 + 2usize
    } else {
        m_u - 1usize
    };
    let xr3 = if xm0 + 3usize < m_u {
        xm0 + 3usize
    } else {
        m_u - 1usize
    };

    let w_nv = sub % 32usize;
    let w_k8 = sub / 32usize;
    let gnv_raw = base_nv + w_nv;
    let gnv = if gnv_raw < n_v4 {
        gnv_raw
    } else {
        n_v4 - 1usize
    };

    let num_kt = k_dim / 32u32;
    let mut kt = 0u32;
    while kt < num_kt {
        let kt_us = kt as usize;
        if tid < 128usize {
            let xk4 = kt_us * 8usize + x_k4;
            let r0 = clamp_f16_vec4(x[xr0 * k_v4 + xk4]);
            let r1 = clamp_f16_vec4(x[xr1 * k_v4 + xk4]);
            let r2 = clamp_f16_vec4(x[xr2 * k_v4 + xk4]);
            let r3 = clamp_f16_vec4(x[xr3 * k_v4 + xk4]);
            let kb_x = x_k4 * 4usize;
            #[unroll]
            for j in 0..4usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                v.insert(0usize, r0.extract(j));
                v.insert(1usize, r1.extract(j));
                v.insert(2usize, r2.extract(j));
                v.insert(3usize, r3.extract(j));
                sm_x[(kb_x + j) * 17usize + x_mv] = v;
            }
        } else {
            let sc = w_scales[kt_us * n_v4 + gnv];
            let qs = w_qs[(kt_us * 4usize + w_k8) * n_v4 + gnv];
            let q0 = qs.extract(0usize);
            let q1 = qs.extract(1usize);
            let q2 = qs.extract(2usize);
            let q3 = qs.extract(3usize);
            let neg8s = neg8 * sc;
            let kb_w = w_k8 * 8usize;
            #[unroll]
            for j in 0..8usize {
                let sh = (j * 4usize) as u32;
                let mut nv = Vector::<f16, Const<4>>::empty();
                nv.insert(0usize, f16::cast_from((q0 >> sh) & 0xFu32));
                nv.insert(1usize, f16::cast_from((q1 >> sh) & 0xFu32));
                nv.insert(2usize, f16::cast_from((q2 >> sh) & 0xFu32));
                nv.insert(3usize, f16::cast_from((q3 >> sh) & 0xFu32));
                sm_w[(kb_w + j) * 33usize + w_nv] = nv * sc + neg8s;
            }
        }
        sync_cube();

        let mut t00 = z16;
        let mut t01 = z16;
        let mut t10 = z16;
        let mut t11 = z16;
        let mut t20 = z16;
        let mut t21 = z16;
        let mut t30 = z16;
        let mut t31 = z16;
        #[unroll]
        for p in 0..16usize {
            let a = sm_x[p * 17usize + ty];
            let wb = p * 33usize + tx;
            let b0 = sm_w[wb];
            let b1 = sm_w[wb + 16usize];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            t00 += b0 * a0;
            t01 += b1 * a0;
            t10 += b0 * a1;
            t11 += b1 * a1;
            t20 += b0 * a2;
            t21 += b1 * a2;
            t30 += b0 * a3;
            t31 += b1 * a3;
        }
        c00 += Vector::<f32, Const<4>>::cast_from(t00);
        c01 += Vector::<f32, Const<4>>::cast_from(t01);
        c10 += Vector::<f32, Const<4>>::cast_from(t10);
        c11 += Vector::<f32, Const<4>>::cast_from(t11);
        c20 += Vector::<f32, Const<4>>::cast_from(t20);
        c21 += Vector::<f32, Const<4>>::cast_from(t21);
        c30 += Vector::<f32, Const<4>>::cast_from(t30);
        c31 += Vector::<f32, Const<4>>::cast_from(t31);
        t00 = z16;
        t01 = z16;
        t10 = z16;
        t11 = z16;
        t20 = z16;
        t21 = z16;
        t30 = z16;
        t31 = z16;
        #[unroll]
        for p in 16..32usize {
            let a = sm_x[p * 17usize + ty];
            let wb = p * 33usize + tx;
            let b0 = sm_w[wb];
            let b1 = sm_w[wb + 16usize];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            t00 += b0 * a0;
            t01 += b1 * a0;
            t10 += b0 * a1;
            t11 += b1 * a1;
            t20 += b0 * a2;
            t21 += b1 * a2;
            t30 += b0 * a3;
            t31 += b1 * a3;
        }
        c00 += Vector::<f32, Const<4>>::cast_from(t00);
        c01 += Vector::<f32, Const<4>>::cast_from(t01);
        c10 += Vector::<f32, Const<4>>::cast_from(t10);
        c11 += Vector::<f32, Const<4>>::cast_from(t11);
        c20 += Vector::<f32, Const<4>>::cast_from(t20);
        c21 += Vector::<f32, Const<4>>::cast_from(t21);
        c30 += Vector::<f32, Const<4>>::cast_from(t30);
        c31 += Vector::<f32, Const<4>>::cast_from(t31);
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nv0 = base_nv + tx;
    let nv1 = nv0 + 16usize;
    let mut bv0 = z32;
    let mut bv1 = z32;
    if has_bias != 0u32 {
        if nv0 < n_v4 {
            let nr0 = nv0 * 4usize;
            #[unroll]
            for j in 0..4usize {
                bv0.insert(j, bias[nr0 + j]);
            }
        }
        if nv1 < n_v4 {
            let nr1 = nv1 * 4usize;
            #[unroll]
            for j in 0..4usize {
                bv1.insert(j, bias[nr1 + j]);
            }
        }
    }
    let rs = Vector::<f32, Const<4>>::new(res_scale);
    #[unroll]
    for ri in 0..4usize {
        let r = mr + ri;
        if r < m_u {
            let v0 = if ri == 0usize {
                c00
            } else if ri == 1usize {
                c10
            } else if ri == 2usize {
                c20
            } else {
                c30
            } + bv0;
            let v1 = if ri == 0usize {
                c01
            } else if ri == 1usize {
                c11
            } else if ri == 2usize {
                c21
            } else {
                c31
            } + bv1;
            let ob = r * n_v4;
            if add_residual != 0u32 {
                if nv0 < n_v4 {
                    out[ob + nv0] = out[ob + nv0] + v0 * rs;
                }
                if nv1 < n_v4 {
                    out[ob + nv1] = out[ob + nv1] + v1 * rs;
                }
            } else {
                if nv0 < n_v4 {
                    out[ob + nv0] = v0;
                }
                if nv1 < n_v4 {
                    out[ob + nv1] = v1;
                }
            }
        }
    }
}

/// Fused `Q4_0` `W^T` `gate + up + SwiGLU` 32×64 GEMM (128 threads, `BK=32`, 8 bindings).
///
/// Reads `x` once for both `gate` and `up`, writing `silu(gate) * up` directly to `out`.
/// Launch: `CubeCount::Static(rows.div_ceil(32), n_dim.div_ceil(64), 1)`, `CubeDim::new_1d(128)`.
#[cube(launch_unchecked)]
pub fn gemm_q4_0_wt_32x64_swiglu_kernel(
    x: &[Vector<f32, Const<4>>],
    g_scales: &[Vector<f16, Const<4>>],
    g_qs: &[Vector<u32, Const<4>>],
    g_bias: &[f32],
    u_scales: &[Vector<f16, Const<4>>],
    u_qs: &[Vector<u32, Const<4>>],
    u_bias: &[f32],
    out: &mut [Vector<f32, Const<4>>],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize;
    let tx = tid % 16usize;
    let base_m = CUBE_POS_X as usize * 32usize;
    let base_nv = CUBE_POS_Y as usize * 16usize;
    let m_u = rows as usize;
    let k_v4 = (k_dim as usize) / 4usize;
    let n_v4 = (n_dim as usize) / 4usize;

    let mut sm_x: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * 9usize);
    let mut sm_wg: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * 17usize);
    let mut sm_wu: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * 17usize);

    let z32 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut g0 = z32;
    let mut g1 = z32;
    let mut g2 = z32;
    let mut g3 = z32;
    let mut u0 = z32;
    let mut u1 = z32;
    let mut u2 = z32;
    let mut u3 = z32;
    let z16 = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
    let neg8 = Vector::<f16, Const<4>>::new(f16::cast_from(-8.0f32));

    let sub = tid % 64usize;
    let x_k4 = sub % 8usize;
    let x_mv = sub / 8usize;
    let xm0 = base_m + x_mv * 4usize;
    let xr0 = if xm0 < m_u { xm0 } else { m_u - 1usize };
    let xr1 = if xm0 + 1usize < m_u {
        xm0 + 1usize
    } else {
        m_u - 1usize
    };
    let xr2 = if xm0 + 2usize < m_u {
        xm0 + 2usize
    } else {
        m_u - 1usize
    };
    let xr3 = if xm0 + 3usize < m_u {
        xm0 + 3usize
    } else {
        m_u - 1usize
    };

    let w_nv = sub % 16usize;
    let w_k8 = sub / 16usize;
    let gnv_raw = base_nv + w_nv;
    let gnv = if gnv_raw < n_v4 {
        gnv_raw
    } else {
        n_v4 - 1usize
    };

    let num_kt = k_dim / 32u32;
    let mut kt = 0u32;
    while kt < num_kt {
        let kt_us = kt as usize;
        if tid < 64usize {
            let xk4 = kt_us * 8usize + x_k4;
            let r0 = clamp_f16_vec4(x[xr0 * k_v4 + xk4]);
            let r1 = clamp_f16_vec4(x[xr1 * k_v4 + xk4]);
            let r2 = clamp_f16_vec4(x[xr2 * k_v4 + xk4]);
            let r3 = clamp_f16_vec4(x[xr3 * k_v4 + xk4]);
            let sc = g_scales[kt_us * n_v4 + gnv];
            let qs = g_qs[(kt_us * 4usize + w_k8) * n_v4 + gnv];
            let kb_x = x_k4 * 4usize;
            #[unroll]
            for j in 0..4usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                v.insert(0usize, r0.extract(j));
                v.insert(1usize, r1.extract(j));
                v.insert(2usize, r2.extract(j));
                v.insert(3usize, r3.extract(j));
                sm_x[(kb_x + j) * 9usize + x_mv] = v;
            }
            let q0 = qs.extract(0usize);
            let q1 = qs.extract(1usize);
            let q2 = qs.extract(2usize);
            let q3 = qs.extract(3usize);
            let neg8s = neg8 * sc;
            let kb_w = w_k8 * 8usize;
            #[unroll]
            for j in 0..8usize {
                let sh = (j * 4usize) as u32;
                let mut nv = Vector::<f16, Const<4>>::empty();
                nv.insert(0usize, f16::cast_from((q0 >> sh) & 0xFu32));
                nv.insert(1usize, f16::cast_from((q1 >> sh) & 0xFu32));
                nv.insert(2usize, f16::cast_from((q2 >> sh) & 0xFu32));
                nv.insert(3usize, f16::cast_from((q3 >> sh) & 0xFu32));
                sm_wg[(kb_w + j) * 17usize + w_nv] = nv * sc + neg8s;
            }
        } else {
            let sc = u_scales[kt_us * n_v4 + gnv];
            let qs = u_qs[(kt_us * 4usize + w_k8) * n_v4 + gnv];
            let q0 = qs.extract(0usize);
            let q1 = qs.extract(1usize);
            let q2 = qs.extract(2usize);
            let q3 = qs.extract(3usize);
            let neg8s = neg8 * sc;
            let kb_w = w_k8 * 8usize;
            #[unroll]
            for j in 0..8usize {
                let sh = (j * 4usize) as u32;
                let mut nv = Vector::<f16, Const<4>>::empty();
                nv.insert(0usize, f16::cast_from((q0 >> sh) & 0xFu32));
                nv.insert(1usize, f16::cast_from((q1 >> sh) & 0xFu32));
                nv.insert(2usize, f16::cast_from((q2 >> sh) & 0xFu32));
                nv.insert(3usize, f16::cast_from((q3 >> sh) & 0xFu32));
                sm_wu[(kb_w + j) * 17usize + w_nv] = nv * sc + neg8s;
            }
        }
        sync_cube();

        let mut tg0 = z16;
        let mut tg1 = z16;
        let mut tg2 = z16;
        let mut tg3 = z16;
        let mut tu0 = z16;
        let mut tu1 = z16;
        let mut tu2 = z16;
        let mut tu3 = z16;
        #[unroll]
        for p in 0..16usize {
            let a = sm_x[p * 9usize + ty];
            let bg = sm_wg[p * 17usize + tx];
            let bu = sm_wu[p * 17usize + tx];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            tg0 += bg * a0;
            tg1 += bg * a1;
            tg2 += bg * a2;
            tg3 += bg * a3;
            tu0 += bu * a0;
            tu1 += bu * a1;
            tu2 += bu * a2;
            tu3 += bu * a3;
        }
        g0 += Vector::<f32, Const<4>>::cast_from(tg0);
        g1 += Vector::<f32, Const<4>>::cast_from(tg1);
        g2 += Vector::<f32, Const<4>>::cast_from(tg2);
        g3 += Vector::<f32, Const<4>>::cast_from(tg3);
        u0 += Vector::<f32, Const<4>>::cast_from(tu0);
        u1 += Vector::<f32, Const<4>>::cast_from(tu1);
        u2 += Vector::<f32, Const<4>>::cast_from(tu2);
        u3 += Vector::<f32, Const<4>>::cast_from(tu3);
        tg0 = z16;
        tg1 = z16;
        tg2 = z16;
        tg3 = z16;
        tu0 = z16;
        tu1 = z16;
        tu2 = z16;
        tu3 = z16;
        #[unroll]
        for p in 16..32usize {
            let a = sm_x[p * 9usize + ty];
            let bg = sm_wg[p * 17usize + tx];
            let bu = sm_wu[p * 17usize + tx];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            tg0 += bg * a0;
            tg1 += bg * a1;
            tg2 += bg * a2;
            tg3 += bg * a3;
            tu0 += bu * a0;
            tu1 += bu * a1;
            tu2 += bu * a2;
            tu3 += bu * a3;
        }
        g0 += Vector::<f32, Const<4>>::cast_from(tg0);
        g1 += Vector::<f32, Const<4>>::cast_from(tg1);
        g2 += Vector::<f32, Const<4>>::cast_from(tg2);
        g3 += Vector::<f32, Const<4>>::cast_from(tg3);
        u0 += Vector::<f32, Const<4>>::cast_from(tu0);
        u1 += Vector::<f32, Const<4>>::cast_from(tu1);
        u2 += Vector::<f32, Const<4>>::cast_from(tu2);
        u3 += Vector::<f32, Const<4>>::cast_from(tu3);
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nv = base_nv + tx;
    if nv < n_v4 {
        let nr = nv * 4usize;
        let mut bgv = z32;
        let mut buv = z32;
        if has_bias != 0u32 {
            #[unroll]
            for j in 0..4usize {
                bgv.insert(j, g_bias[nr + j]);
                buv.insert(j, u_bias[nr + j]);
            }
        }
        #[unroll]
        for ri in 0..4usize {
            let r = mr + ri;
            if r < m_u {
                let gv = if ri == 0usize {
                    g0
                } else if ri == 1usize {
                    g1
                } else if ri == 2usize {
                    g2
                } else {
                    g3
                } + bgv;
                let uv = if ri == 0usize {
                    u0
                } else if ri == 1usize {
                    u1
                } else if ri == 2usize {
                    u2
                } else {
                    u3
                } + buv;
                let mut ov = Vector::<f32, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let g = gv.extract(j);
                    let u = uv.extract(j);
                    let sig = if g < -88.0f32 {
                        0.0f32
                    } else {
                        1.0f32 / (1.0f32 + (-g).exp())
                    };
                    ov.insert(j, g * sig * u);
                }
                out[r * n_v4 + nv] = ov;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Packed Q8_0 W^T GEMM (`scales_f16: [K/32, N/4]`, `qs_u32: [K/4, N/4]`)
// ---------------------------------------------------------------------------

#[cube]
fn unpack_q8_quad_to_f16(
    qs: Vector<u32, Const<4>>,
    sc: Vector<f16, Const<4>>,
    sm_w: &mut Shared<[Vector<f16, Const<4>>]>,
    kb_w: usize,
    stride: usize,
    w_nv: usize,
) {
    let q0 = qs.extract(0usize);
    let q1 = qs.extract(1usize);
    let q2 = qs.extract(2usize);
    let q3 = qs.extract(3usize);

    let mut v0 = Vector::<f16, Const<4>>::empty();
    v0.insert(
        0usize,
        f16::cast_from((((q0 << 24u32) as i32) >> 24i32) as f32),
    );
    v0.insert(
        1usize,
        f16::cast_from((((q1 << 24u32) as i32) >> 24i32) as f32),
    );
    v0.insert(
        2usize,
        f16::cast_from((((q2 << 24u32) as i32) >> 24i32) as f32),
    );
    v0.insert(
        3usize,
        f16::cast_from((((q3 << 24u32) as i32) >> 24i32) as f32),
    );
    sm_w[kb_w * stride + w_nv] = v0 * sc;

    let mut v1 = Vector::<f16, Const<4>>::empty();
    v1.insert(
        0usize,
        f16::cast_from((((q0 << 16u32) as i32) >> 24i32) as f32),
    );
    v1.insert(
        1usize,
        f16::cast_from((((q1 << 16u32) as i32) >> 24i32) as f32),
    );
    v1.insert(
        2usize,
        f16::cast_from((((q2 << 16u32) as i32) >> 24i32) as f32),
    );
    v1.insert(
        3usize,
        f16::cast_from((((q3 << 16u32) as i32) >> 24i32) as f32),
    );
    sm_w[(kb_w + 1usize) * stride + w_nv] = v1 * sc;

    let mut v2 = Vector::<f16, Const<4>>::empty();
    v2.insert(
        0usize,
        f16::cast_from((((q0 << 8u32) as i32) >> 24i32) as f32),
    );
    v2.insert(
        1usize,
        f16::cast_from((((q1 << 8u32) as i32) >> 24i32) as f32),
    );
    v2.insert(
        2usize,
        f16::cast_from((((q2 << 8u32) as i32) >> 24i32) as f32),
    );
    v2.insert(
        3usize,
        f16::cast_from((((q3 << 8u32) as i32) >> 24i32) as f32),
    );
    sm_w[(kb_w + 2usize) * stride + w_nv] = v2 * sc;

    let mut v3 = Vector::<f16, Const<4>>::empty();
    v3.insert(0usize, f16::cast_from(((q0 as i32) >> 24i32) as f32));
    v3.insert(1usize, f16::cast_from(((q1 as i32) >> 24i32) as f32));
    v3.insert(2usize, f16::cast_from(((q2 as i32) >> 24i32) as f32));
    v3.insert(3usize, f16::cast_from(((q3 as i32) >> 24i32) as f32));
    sm_w[(kb_w + 3usize) * stride + w_nv] = v3 * sc;
}

/// 32×128 `Q8_0` `W^T` GEMM (128 threads, `BK=32`, 4×8 outputs/thread, `v_pk_fma_f16`).
#[cube(launch_unchecked)]
pub fn gemm_q8_0_wt_32x128_bk32_kernel(
    x: &[Vector<f32, Const<4>>],
    w_scales: &[Vector<f16, Const<4>>],
    w_qs: &[Vector<u32, Const<4>>],
    bias: &[f32],
    out: &mut [Vector<f32, Const<4>>],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    res_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize;
    let tx = tid % 16usize;
    let base_m = CUBE_POS_X as usize * 32usize;
    let base_nv = CUBE_POS_Y as usize * 32usize;
    let m_u = rows as usize;
    let k_v4 = (k_dim as usize) / 4usize;
    let n_v4 = (n_dim as usize) / 4usize;

    let mut sm_x: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * 9usize);
    let mut sm_w: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * 33usize);

    let z32 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c00 = z32;
    let mut c01 = z32;
    let mut c10 = z32;
    let mut c11 = z32;
    let mut c20 = z32;
    let mut c21 = z32;
    let mut c30 = z32;
    let mut c31 = z32;
    let z16 = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));

    let x_k4 = tid % 8usize;
    let x_mv = (tid % 64usize) / 8usize;
    let xm0 = base_m + x_mv * 4usize;
    let xr0 = if xm0 < m_u { xm0 } else { m_u - 1usize };
    let xr1 = if xm0 + 1usize < m_u {
        xm0 + 1usize
    } else {
        m_u - 1usize
    };
    let xr2 = if xm0 + 2usize < m_u {
        xm0 + 2usize
    } else {
        m_u - 1usize
    };
    let xr3 = if xm0 + 3usize < m_u {
        xm0 + 3usize
    } else {
        m_u - 1usize
    };

    // 32 n_v4 × 8 k4 = 256 loads across 128 threads -> 2 loads/thread sharing one scale!
    let w_nv = tid % 32usize;
    let w_k4_lo = tid / 32usize; // 0..4
    let gnv_raw = base_nv + w_nv;
    let gnv = if gnv_raw < n_v4 {
        gnv_raw
    } else {
        n_v4 - 1usize
    };

    let num_kt = k_dim / 32u32;
    let mut kt = 0u32;
    while kt < num_kt {
        let kt_us = kt as usize;
        let sc = w_scales[kt_us * n_v4 + gnv];
        let q_lo = w_qs[(kt_us * 8usize + w_k4_lo) * n_v4 + gnv];
        let q_hi = w_qs[(kt_us * 8usize + w_k4_lo + 4usize) * n_v4 + gnv];

        if tid < 64usize {
            let xk4 = kt_us * 8usize + x_k4;
            let r0 = clamp_f16_vec4(x[xr0 * k_v4 + xk4]);
            let r1 = clamp_f16_vec4(x[xr1 * k_v4 + xk4]);
            let r2 = clamp_f16_vec4(x[xr2 * k_v4 + xk4]);
            let r3 = clamp_f16_vec4(x[xr3 * k_v4 + xk4]);
            let kb_x = x_k4 * 4usize;
            #[unroll]
            for j in 0..4usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                v.insert(0usize, r0.extract(j));
                v.insert(1usize, r1.extract(j));
                v.insert(2usize, r2.extract(j));
                v.insert(3usize, r3.extract(j));
                sm_x[(kb_x + j) * 9usize + x_mv] = v;
            }
        }
        unpack_q8_quad_to_f16(q_lo, sc, &mut sm_w, w_k4_lo * 4usize, 33usize, w_nv);
        unpack_q8_quad_to_f16(
            q_hi,
            sc,
            &mut sm_w,
            (w_k4_lo + 4usize) * 4usize,
            33usize,
            w_nv,
        );
        sync_cube();

        let mut t00 = z16;
        let mut t01 = z16;
        let mut t10 = z16;
        let mut t11 = z16;
        let mut t20 = z16;
        let mut t21 = z16;
        let mut t30 = z16;
        let mut t31 = z16;
        #[unroll]
        for p in 0..16usize {
            let a = sm_x[p * 9usize + ty];
            let wb = p * 33usize + tx;
            let b0 = sm_w[wb];
            let b1 = sm_w[wb + 16usize];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            t00 += b0 * a0;
            t01 += b1 * a0;
            t10 += b0 * a1;
            t11 += b1 * a1;
            t20 += b0 * a2;
            t21 += b1 * a2;
            t30 += b0 * a3;
            t31 += b1 * a3;
        }
        c00 += Vector::<f32, Const<4>>::cast_from(t00);
        c01 += Vector::<f32, Const<4>>::cast_from(t01);
        c10 += Vector::<f32, Const<4>>::cast_from(t10);
        c11 += Vector::<f32, Const<4>>::cast_from(t11);
        c20 += Vector::<f32, Const<4>>::cast_from(t20);
        c21 += Vector::<f32, Const<4>>::cast_from(t21);
        c30 += Vector::<f32, Const<4>>::cast_from(t30);
        c31 += Vector::<f32, Const<4>>::cast_from(t31);
        t00 = z16;
        t01 = z16;
        t10 = z16;
        t11 = z16;
        t20 = z16;
        t21 = z16;
        t30 = z16;
        t31 = z16;
        #[unroll]
        for p in 16..32usize {
            let a = sm_x[p * 9usize + ty];
            let wb = p * 33usize + tx;
            let b0 = sm_w[wb];
            let b1 = sm_w[wb + 16usize];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            t00 += b0 * a0;
            t01 += b1 * a0;
            t10 += b0 * a1;
            t11 += b1 * a1;
            t20 += b0 * a2;
            t21 += b1 * a2;
            t30 += b0 * a3;
            t31 += b1 * a3;
        }
        c00 += Vector::<f32, Const<4>>::cast_from(t00);
        c01 += Vector::<f32, Const<4>>::cast_from(t01);
        c10 += Vector::<f32, Const<4>>::cast_from(t10);
        c11 += Vector::<f32, Const<4>>::cast_from(t11);
        c20 += Vector::<f32, Const<4>>::cast_from(t20);
        c21 += Vector::<f32, Const<4>>::cast_from(t21);
        c30 += Vector::<f32, Const<4>>::cast_from(t30);
        c31 += Vector::<f32, Const<4>>::cast_from(t31);
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nv0 = base_nv + tx;
    let nv1 = nv0 + 16usize;
    let mut bv0 = z32;
    let mut bv1 = z32;
    if has_bias != 0u32 {
        if nv0 < n_v4 {
            let nr0 = nv0 * 4usize;
            #[unroll]
            for j in 0..4usize {
                bv0.insert(j, bias[nr0 + j]);
            }
        }
        if nv1 < n_v4 {
            let nr1 = nv1 * 4usize;
            #[unroll]
            for j in 0..4usize {
                bv1.insert(j, bias[nr1 + j]);
            }
        }
    }
    let rs = Vector::<f32, Const<4>>::new(res_scale);
    #[unroll]
    for ri in 0..4usize {
        let r = mr + ri;
        if r < m_u {
            let v0 = if ri == 0usize {
                c00
            } else if ri == 1usize {
                c10
            } else if ri == 2usize {
                c20
            } else {
                c30
            } + bv0;
            let v1 = if ri == 0usize {
                c01
            } else if ri == 1usize {
                c11
            } else if ri == 2usize {
                c21
            } else {
                c31
            } + bv1;
            let ob = r * n_v4;
            if add_residual != 0u32 {
                if nv0 < n_v4 {
                    out[ob + nv0] = out[ob + nv0] + v0 * rs;
                }
                if nv1 < n_v4 {
                    out[ob + nv1] = out[ob + nv1] + v1 * rs;
                }
            } else {
                if nv0 < n_v4 {
                    out[ob + nv0] = v0;
                }
                if nv1 < n_v4 {
                    out[ob + nv1] = v1;
                }
            }
        }
    }
}

/// 64×128 `Q8_0` `W^T` GEMM (256 threads, `BK=32`, 4×8 outputs/thread, `v_pk_fma_f16`).
#[cube(launch_unchecked)]
pub fn gemm_q8_0_wt_64x128_bk32_kernel(
    x: &[Vector<f32, Const<4>>],
    w_scales: &[Vector<f16, Const<4>>],
    w_qs: &[Vector<u32, Const<4>>],
    bias: &[f32],
    out: &mut [Vector<f32, Const<4>>],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    res_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize;
    let tx = tid % 16usize;
    let base_m = CUBE_POS_X as usize * 64usize;
    let base_nv = CUBE_POS_Y as usize * 32usize;
    let m_u = rows as usize;
    let k_v4 = (k_dim as usize) / 4usize;
    let n_v4 = (n_dim as usize) / 4usize;

    let mut sm_x: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * 17usize);
    let mut sm_w: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * 33usize);

    let z32 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c00 = z32;
    let mut c01 = z32;
    let mut c10 = z32;
    let mut c11 = z32;
    let mut c20 = z32;
    let mut c21 = z32;
    let mut c30 = z32;
    let mut c31 = z32;
    let z16 = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));

    let sub = tid % 128usize;
    let x_k4 = sub % 8usize;
    let x_mv = sub / 8usize;
    let xm0 = base_m + x_mv * 4usize;
    let xr0 = if xm0 < m_u { xm0 } else { m_u - 1usize };
    let xr1 = if xm0 + 1usize < m_u {
        xm0 + 1usize
    } else {
        m_u - 1usize
    };
    let xr2 = if xm0 + 2usize < m_u {
        xm0 + 2usize
    } else {
        m_u - 1usize
    };
    let xr3 = if xm0 + 3usize < m_u {
        xm0 + 3usize
    } else {
        m_u - 1usize
    };

    // 32 n_v4 × 8 k4 = 256 loads -> 1 load/thread across ALL 256 threads!
    let w_nv = tid % 32usize;
    let w_k4 = tid / 32usize; // 0..8
    let gnv_raw = base_nv + w_nv;
    let gnv = if gnv_raw < n_v4 {
        gnv_raw
    } else {
        n_v4 - 1usize
    };

    let num_kt = k_dim / 32u32;
    let mut kt = 0u32;
    while kt < num_kt {
        let kt_us = kt as usize;
        let sc = w_scales[kt_us * n_v4 + gnv];
        let q = w_qs[(kt_us * 8usize + w_k4) * n_v4 + gnv];
        if tid < 128usize {
            let xk4 = kt_us * 8usize + x_k4;
            let r0 = clamp_f16_vec4(x[xr0 * k_v4 + xk4]);
            let r1 = clamp_f16_vec4(x[xr1 * k_v4 + xk4]);
            let r2 = clamp_f16_vec4(x[xr2 * k_v4 + xk4]);
            let r3 = clamp_f16_vec4(x[xr3 * k_v4 + xk4]);
            let kb_x = x_k4 * 4usize;
            #[unroll]
            for j in 0..4usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                v.insert(0usize, r0.extract(j));
                v.insert(1usize, r1.extract(j));
                v.insert(2usize, r2.extract(j));
                v.insert(3usize, r3.extract(j));
                sm_x[(kb_x + j) * 17usize + x_mv] = v;
            }
        }
        unpack_q8_quad_to_f16(q, sc, &mut sm_w, w_k4 * 4usize, 33usize, w_nv);
        sync_cube();

        let mut t00 = z16;
        let mut t01 = z16;
        let mut t10 = z16;
        let mut t11 = z16;
        let mut t20 = z16;
        let mut t21 = z16;
        let mut t30 = z16;
        let mut t31 = z16;
        #[unroll]
        for p in 0..16usize {
            let a = sm_x[p * 17usize + ty];
            let wb = p * 33usize + tx;
            let b0 = sm_w[wb];
            let b1 = sm_w[wb + 16usize];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            t00 += b0 * a0;
            t01 += b1 * a0;
            t10 += b0 * a1;
            t11 += b1 * a1;
            t20 += b0 * a2;
            t21 += b1 * a2;
            t30 += b0 * a3;
            t31 += b1 * a3;
        }
        c00 += Vector::<f32, Const<4>>::cast_from(t00);
        c01 += Vector::<f32, Const<4>>::cast_from(t01);
        c10 += Vector::<f32, Const<4>>::cast_from(t10);
        c11 += Vector::<f32, Const<4>>::cast_from(t11);
        c20 += Vector::<f32, Const<4>>::cast_from(t20);
        c21 += Vector::<f32, Const<4>>::cast_from(t21);
        c30 += Vector::<f32, Const<4>>::cast_from(t30);
        c31 += Vector::<f32, Const<4>>::cast_from(t31);
        t00 = z16;
        t01 = z16;
        t10 = z16;
        t11 = z16;
        t20 = z16;
        t21 = z16;
        t30 = z16;
        t31 = z16;
        #[unroll]
        for p in 16..32usize {
            let a = sm_x[p * 17usize + ty];
            let wb = p * 33usize + tx;
            let b0 = sm_w[wb];
            let b1 = sm_w[wb + 16usize];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            t00 += b0 * a0;
            t01 += b1 * a0;
            t10 += b0 * a1;
            t11 += b1 * a1;
            t20 += b0 * a2;
            t21 += b1 * a2;
            t30 += b0 * a3;
            t31 += b1 * a3;
        }
        c00 += Vector::<f32, Const<4>>::cast_from(t00);
        c01 += Vector::<f32, Const<4>>::cast_from(t01);
        c10 += Vector::<f32, Const<4>>::cast_from(t10);
        c11 += Vector::<f32, Const<4>>::cast_from(t11);
        c20 += Vector::<f32, Const<4>>::cast_from(t20);
        c21 += Vector::<f32, Const<4>>::cast_from(t21);
        c30 += Vector::<f32, Const<4>>::cast_from(t30);
        c31 += Vector::<f32, Const<4>>::cast_from(t31);
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nv0 = base_nv + tx;
    let nv1 = nv0 + 16usize;
    let mut bv0 = z32;
    let mut bv1 = z32;
    if has_bias != 0u32 {
        if nv0 < n_v4 {
            let nr0 = nv0 * 4usize;
            #[unroll]
            for j in 0..4usize {
                bv0.insert(j, bias[nr0 + j]);
            }
        }
        if nv1 < n_v4 {
            let nr1 = nv1 * 4usize;
            #[unroll]
            for j in 0..4usize {
                bv1.insert(j, bias[nr1 + j]);
            }
        }
    }
    let rs = Vector::<f32, Const<4>>::new(res_scale);
    #[unroll]
    for ri in 0..4usize {
        let r = mr + ri;
        if r < m_u {
            let v0 = if ri == 0usize {
                c00
            } else if ri == 1usize {
                c10
            } else if ri == 2usize {
                c20
            } else {
                c30
            } + bv0;
            let v1 = if ri == 0usize {
                c01
            } else if ri == 1usize {
                c11
            } else if ri == 2usize {
                c21
            } else {
                c31
            } + bv1;
            let ob = r * n_v4;
            if add_residual != 0u32 {
                if nv0 < n_v4 {
                    out[ob + nv0] = out[ob + nv0] + v0 * rs;
                }
                if nv1 < n_v4 {
                    out[ob + nv1] = out[ob + nv1] + v1 * rs;
                }
            } else {
                if nv0 < n_v4 {
                    out[ob + nv0] = v0;
                }
                if nv1 < n_v4 {
                    out[ob + nv1] = v1;
                }
            }
        }
    }
}

/// Fused `Q8_0` `W^T` `gate + up + SwiGLU` 32×64 GEMM (128 threads, `BK=32`, 8 bindings).
#[cube(launch_unchecked)]
pub fn gemm_q8_0_wt_32x64_swiglu_kernel(
    x: &[Vector<f32, Const<4>>],
    g_scales: &[Vector<f16, Const<4>>],
    g_qs: &[Vector<u32, Const<4>>],
    g_bias: &[f32],
    u_scales: &[Vector<f16, Const<4>>],
    u_qs: &[Vector<u32, Const<4>>],
    u_bias: &[f32],
    out: &mut [Vector<f32, Const<4>>],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize;
    let tx = tid % 16usize;
    let base_m = CUBE_POS_X as usize * 32usize;
    let base_nv = CUBE_POS_Y as usize * 16usize;
    let m_u = rows as usize;
    let k_v4 = (k_dim as usize) / 4usize;
    let n_v4 = (n_dim as usize) / 4usize;

    let mut sm_x: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * 9usize);
    let mut sm_wg: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * 17usize);
    let mut sm_wu: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * 17usize);

    let z32 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut g0 = z32;
    let mut g1 = z32;
    let mut g2 = z32;
    let mut g3 = z32;
    let mut u0 = z32;
    let mut u1 = z32;
    let mut u2 = z32;
    let mut u3 = z32;
    let z16 = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));

    let sub = tid % 64usize;
    let x_k4 = sub % 8usize;
    let x_mv = sub / 8usize;
    let xm0 = base_m + x_mv * 4usize;
    let xr0 = if xm0 < m_u { xm0 } else { m_u - 1usize };
    let xr1 = if xm0 + 1usize < m_u {
        xm0 + 1usize
    } else {
        m_u - 1usize
    };
    let xr2 = if xm0 + 2usize < m_u {
        xm0 + 2usize
    } else {
        m_u - 1usize
    };
    let xr3 = if xm0 + 3usize < m_u {
        xm0 + 3usize
    } else {
        m_u - 1usize
    };

    let w_nv = sub % 16usize;
    let w_k4_lo = sub / 16usize; // 0..4
    let gnv_raw = base_nv + w_nv;
    let gnv = if gnv_raw < n_v4 {
        gnv_raw
    } else {
        n_v4 - 1usize
    };

    let num_kt = k_dim / 32u32;
    let mut kt = 0u32;
    while kt < num_kt {
        let kt_us = kt as usize;
        if tid < 64usize {
            let xk4 = kt_us * 8usize + x_k4;
            let r0 = clamp_f16_vec4(x[xr0 * k_v4 + xk4]);
            let r1 = clamp_f16_vec4(x[xr1 * k_v4 + xk4]);
            let r2 = clamp_f16_vec4(x[xr2 * k_v4 + xk4]);
            let r3 = clamp_f16_vec4(x[xr3 * k_v4 + xk4]);
            let sc = g_scales[kt_us * n_v4 + gnv];
            let q_lo = g_qs[(kt_us * 8usize + w_k4_lo) * n_v4 + gnv];
            let q_hi = g_qs[(kt_us * 8usize + w_k4_lo + 4usize) * n_v4 + gnv];
            let kb_x = x_k4 * 4usize;
            #[unroll]
            for j in 0..4usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                v.insert(0usize, r0.extract(j));
                v.insert(1usize, r1.extract(j));
                v.insert(2usize, r2.extract(j));
                v.insert(3usize, r3.extract(j));
                sm_x[(kb_x + j) * 9usize + x_mv] = v;
            }
            unpack_q8_quad_to_f16(q_lo, sc, &mut sm_wg, w_k4_lo * 4usize, 17usize, w_nv);
            unpack_q8_quad_to_f16(
                q_hi,
                sc,
                &mut sm_wg,
                (w_k4_lo + 4usize) * 4usize,
                17usize,
                w_nv,
            );
        } else {
            let sc = u_scales[kt_us * n_v4 + gnv];
            let q_lo = u_qs[(kt_us * 8usize + w_k4_lo) * n_v4 + gnv];
            let q_hi = u_qs[(kt_us * 8usize + w_k4_lo + 4usize) * n_v4 + gnv];
            unpack_q8_quad_to_f16(q_lo, sc, &mut sm_wu, w_k4_lo * 4usize, 17usize, w_nv);
            unpack_q8_quad_to_f16(
                q_hi,
                sc,
                &mut sm_wu,
                (w_k4_lo + 4usize) * 4usize,
                17usize,
                w_nv,
            );
        }
        sync_cube();

        let mut tg0 = z16;
        let mut tg1 = z16;
        let mut tg2 = z16;
        let mut tg3 = z16;
        let mut tu0 = z16;
        let mut tu1 = z16;
        let mut tu2 = z16;
        let mut tu3 = z16;
        #[unroll]
        for p in 0..16usize {
            let a = sm_x[p * 9usize + ty];
            let bg = sm_wg[p * 17usize + tx];
            let bu = sm_wu[p * 17usize + tx];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            tg0 += bg * a0;
            tg1 += bg * a1;
            tg2 += bg * a2;
            tg3 += bg * a3;
            tu0 += bu * a0;
            tu1 += bu * a1;
            tu2 += bu * a2;
            tu3 += bu * a3;
        }
        g0 += Vector::<f32, Const<4>>::cast_from(tg0);
        g1 += Vector::<f32, Const<4>>::cast_from(tg1);
        g2 += Vector::<f32, Const<4>>::cast_from(tg2);
        g3 += Vector::<f32, Const<4>>::cast_from(tg3);
        u0 += Vector::<f32, Const<4>>::cast_from(tu0);
        u1 += Vector::<f32, Const<4>>::cast_from(tu1);
        u2 += Vector::<f32, Const<4>>::cast_from(tu2);
        u3 += Vector::<f32, Const<4>>::cast_from(tu3);
        tg0 = z16;
        tg1 = z16;
        tg2 = z16;
        tg3 = z16;
        tu0 = z16;
        tu1 = z16;
        tu2 = z16;
        tu3 = z16;
        #[unroll]
        for p in 16..32usize {
            let a = sm_x[p * 9usize + ty];
            let bg = sm_wg[p * 17usize + tx];
            let bu = sm_wu[p * 17usize + tx];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            tg0 += bg * a0;
            tg1 += bg * a1;
            tg2 += bg * a2;
            tg3 += bg * a3;
            tu0 += bu * a0;
            tu1 += bu * a1;
            tu2 += bu * a2;
            tu3 += bu * a3;
        }
        g0 += Vector::<f32, Const<4>>::cast_from(tg0);
        g1 += Vector::<f32, Const<4>>::cast_from(tg1);
        g2 += Vector::<f32, Const<4>>::cast_from(tg2);
        g3 += Vector::<f32, Const<4>>::cast_from(tg3);
        u0 += Vector::<f32, Const<4>>::cast_from(tu0);
        u1 += Vector::<f32, Const<4>>::cast_from(tu1);
        u2 += Vector::<f32, Const<4>>::cast_from(tu2);
        u3 += Vector::<f32, Const<4>>::cast_from(tu3);
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nv = base_nv + tx;
    if nv < n_v4 {
        let nr = nv * 4usize;
        let mut bgv = z32;
        let mut buv = z32;
        if has_bias != 0u32 {
            #[unroll]
            for j in 0..4usize {
                bgv.insert(j, g_bias[nr + j]);
                buv.insert(j, u_bias[nr + j]);
            }
        }
        #[unroll]
        for ri in 0..4usize {
            let r = mr + ri;
            if r < m_u {
                let gv = if ri == 0usize {
                    g0
                } else if ri == 1usize {
                    g1
                } else if ri == 2usize {
                    g2
                } else {
                    g3
                } + bgv;
                let uv = if ri == 0usize {
                    u0
                } else if ri == 1usize {
                    u1
                } else if ri == 2usize {
                    u2
                } else {
                    u3
                } + buv;
                let mut ov = Vector::<f32, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let g = gv.extract(j);
                    let u = uv.extract(j);
                    let sig = if g < -88.0f32 {
                        0.0f32
                    } else {
                        1.0f32 / (1.0f32 + (-g).exp())
                    };
                    ov.insert(j, g * sig * u);
                }
                out[r * n_v4 + nv] = ov;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Packed F16 W^T GEMM (`w_f16_wt: [K, N/4]` as `Vector<f16, 4>`)
// ---------------------------------------------------------------------------

/// 32×128 `F16` `W^T` GEMM (128 threads, `BK=16`, coalesced `vec4<f16>`, zero bank conflicts).
///
/// Requires `k_dim % 16 == 0`, `n_dim % 4 == 0`, `rows >= 1`.
#[cube(launch_unchecked)]
pub fn gemm_f16_wt_32x128_bk16_kernel(
    x: &[Vector<f32, Const<4>>],
    w_f16_wt: &[Vector<f16, Const<4>>],
    bias: &[f32],
    out: &mut [Vector<f32, Const<4>>],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    res_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize;
    let tx = tid % 16usize;
    let base_m = CUBE_POS_X as usize * 32usize;
    let base_nv = CUBE_POS_Y as usize * 32usize;
    let m_u = rows as usize;
    let k_v4 = (k_dim as usize) / 4usize;
    let n_v4 = (n_dim as usize) / 4usize;

    let mut sm_x: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(16usize * 9usize);
    let mut sm_w: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(16usize * 33usize);

    let z32 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c00 = z32;
    let mut c01 = z32;
    let mut c10 = z32;
    let mut c11 = z32;
    let mut c20 = z32;
    let mut c21 = z32;
    let mut c30 = z32;
    let mut c31 = z32;
    let z16 = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));

    // X: 8 m_v4 × 4 k_v4 = 32 tasks (tid < 32).
    let x_k4 = tid % 4usize;
    let x_mv = (tid % 32usize) / 4usize;
    let xm0 = base_m + x_mv * 4usize;
    let xr0 = if xm0 < m_u { xm0 } else { m_u - 1usize };
    let xr1 = if xm0 + 1usize < m_u {
        xm0 + 1usize
    } else {
        m_u - 1usize
    };
    let xr2 = if xm0 + 2usize < m_u {
        xm0 + 2usize
    } else {
        m_u - 1usize
    };
    let xr3 = if xm0 + 3usize < m_u {
        xm0 + 3usize
    } else {
        m_u - 1usize
    };

    // W: 16 k × 32 n_v4 = 512 vec4<f16> across 128 threads -> 4 coalesced loads/thread!
    let w_nv = tid % 32usize;
    let w_k0 = tid / 32usize; // 0..4
    let gnv_raw = base_nv + w_nv;
    let gnv = if gnv_raw < n_v4 {
        gnv_raw
    } else {
        n_v4 - 1usize
    };

    let num_kt = k_dim / 16u32;
    let mut kt = 0u32;
    while kt < num_kt {
        let kt_us = kt as usize;
        let k0 = kt_us * 16usize;
        if tid < 32usize {
            let xk4 = kt_us * 4usize + x_k4;
            let r0 = clamp_f16_vec4(x[xr0 * k_v4 + xk4]);
            let r1 = clamp_f16_vec4(x[xr1 * k_v4 + xk4]);
            let r2 = clamp_f16_vec4(x[xr2 * k_v4 + xk4]);
            let r3 = clamp_f16_vec4(x[xr3 * k_v4 + xk4]);
            let kb_x = x_k4 * 4usize;
            #[unroll]
            for j in 0..4usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                v.insert(0usize, r0.extract(j));
                v.insert(1usize, r1.extract(j));
                v.insert(2usize, r2.extract(j));
                v.insert(3usize, r3.extract(j));
                sm_x[(kb_x + j) * 9usize + x_mv] = v;
            }
        }
        #[unroll]
        for s in 0..4usize {
            let lk = w_k0 + s * 4usize;
            sm_w[lk * 33usize + w_nv] = w_f16_wt[(k0 + lk) * n_v4 + gnv];
        }
        sync_cube();

        let mut t00 = z16;
        let mut t01 = z16;
        let mut t10 = z16;
        let mut t11 = z16;
        let mut t20 = z16;
        let mut t21 = z16;
        let mut t30 = z16;
        let mut t31 = z16;
        #[unroll]
        for p in 0..16usize {
            let a = sm_x[p * 9usize + ty];
            let wb = p * 33usize + tx;
            let b0 = sm_w[wb];
            let b1 = sm_w[wb + 16usize];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            t00 += b0 * a0;
            t01 += b1 * a0;
            t10 += b0 * a1;
            t11 += b1 * a1;
            t20 += b0 * a2;
            t21 += b1 * a2;
            t30 += b0 * a3;
            t31 += b1 * a3;
        }
        c00 += Vector::<f32, Const<4>>::cast_from(t00);
        c01 += Vector::<f32, Const<4>>::cast_from(t01);
        c10 += Vector::<f32, Const<4>>::cast_from(t10);
        c11 += Vector::<f32, Const<4>>::cast_from(t11);
        c20 += Vector::<f32, Const<4>>::cast_from(t20);
        c21 += Vector::<f32, Const<4>>::cast_from(t21);
        c30 += Vector::<f32, Const<4>>::cast_from(t30);
        c31 += Vector::<f32, Const<4>>::cast_from(t31);
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nv0 = base_nv + tx;
    let nv1 = nv0 + 16usize;
    let mut bv0 = z32;
    let mut bv1 = z32;
    if has_bias != 0u32 {
        if nv0 < n_v4 {
            let nr0 = nv0 * 4usize;
            #[unroll]
            for j in 0..4usize {
                bv0.insert(j, bias[nr0 + j]);
            }
        }
        if nv1 < n_v4 {
            let nr1 = nv1 * 4usize;
            #[unroll]
            for j in 0..4usize {
                bv1.insert(j, bias[nr1 + j]);
            }
        }
    }
    let rs = Vector::<f32, Const<4>>::new(res_scale);
    #[unroll]
    for ri in 0..4usize {
        let r = mr + ri;
        if r < m_u {
            let v0 = if ri == 0usize {
                c00
            } else if ri == 1usize {
                c10
            } else if ri == 2usize {
                c20
            } else {
                c30
            } + bv0;
            let v1 = if ri == 0usize {
                c01
            } else if ri == 1usize {
                c11
            } else if ri == 2usize {
                c21
            } else {
                c31
            } + bv1;
            let ob = r * n_v4;
            if add_residual != 0u32 {
                if nv0 < n_v4 {
                    out[ob + nv0] = out[ob + nv0] + v0 * rs;
                }
                if nv1 < n_v4 {
                    out[ob + nv1] = out[ob + nv1] + v1 * rs;
                }
            } else {
                if nv0 < n_v4 {
                    out[ob + nv0] = v0;
                }
                if nv1 < n_v4 {
                    out[ob + nv1] = v1;
                }
            }
        }
    }
}

/// 64×128 `F16` `W^T` GEMM (256 threads, `BK=16`, coalesced `vec4<f16>`, zero bank conflicts).
#[cube(launch_unchecked)]
pub fn gemm_f16_wt_64x128_bk16_kernel(
    x: &[Vector<f32, Const<4>>],
    w_f16_wt: &[Vector<f16, Const<4>>],
    bias: &[f32],
    out: &mut [Vector<f32, Const<4>>],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    res_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize;
    let tx = tid % 16usize;
    let base_m = CUBE_POS_X as usize * 64usize;
    let base_nv = CUBE_POS_Y as usize * 32usize;
    let m_u = rows as usize;
    let k_v4 = (k_dim as usize) / 4usize;
    let n_v4 = (n_dim as usize) / 4usize;

    let mut sm_x: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(16usize * 17usize);
    let mut sm_w: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(16usize * 33usize);

    let z32 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c00 = z32;
    let mut c01 = z32;
    let mut c10 = z32;
    let mut c11 = z32;
    let mut c20 = z32;
    let mut c21 = z32;
    let mut c30 = z32;
    let mut c31 = z32;
    let z16 = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));

    // X: 16 m_v4 × 4 k_v4 = 64 tasks (tid < 64).
    let x_k4 = tid % 4usize;
    let x_mv = (tid % 64usize) / 4usize;
    let xm0 = base_m + x_mv * 4usize;
    let xr0 = if xm0 < m_u { xm0 } else { m_u - 1usize };
    let xr1 = if xm0 + 1usize < m_u {
        xm0 + 1usize
    } else {
        m_u - 1usize
    };
    let xr2 = if xm0 + 2usize < m_u {
        xm0 + 2usize
    } else {
        m_u - 1usize
    };
    let xr3 = if xm0 + 3usize < m_u {
        xm0 + 3usize
    } else {
        m_u - 1usize
    };

    // W: 16 k × 32 n_v4 = 512 vec4<f16> across 256 threads -> 2 coalesced loads/thread!
    let w_nv = tid % 32usize;
    let w_k0 = tid / 32usize; // 0..8
    let gnv_raw = base_nv + w_nv;
    let gnv = if gnv_raw < n_v4 {
        gnv_raw
    } else {
        n_v4 - 1usize
    };

    let num_kt = k_dim / 16u32;
    let mut kt = 0u32;
    while kt < num_kt {
        let kt_us = kt as usize;
        let k0 = kt_us * 16usize;
        if tid < 64usize {
            let xk4 = kt_us * 4usize + x_k4;
            let r0 = clamp_f16_vec4(x[xr0 * k_v4 + xk4]);
            let r1 = clamp_f16_vec4(x[xr1 * k_v4 + xk4]);
            let r2 = clamp_f16_vec4(x[xr2 * k_v4 + xk4]);
            let r3 = clamp_f16_vec4(x[xr3 * k_v4 + xk4]);
            let kb_x = x_k4 * 4usize;
            #[unroll]
            for j in 0..4usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                v.insert(0usize, r0.extract(j));
                v.insert(1usize, r1.extract(j));
                v.insert(2usize, r2.extract(j));
                v.insert(3usize, r3.extract(j));
                sm_x[(kb_x + j) * 17usize + x_mv] = v;
            }
        }
        sm_w[w_k0 * 33usize + w_nv] = w_f16_wt[(k0 + w_k0) * n_v4 + gnv];
        sm_w[(w_k0 + 8usize) * 33usize + w_nv] = w_f16_wt[(k0 + w_k0 + 8usize) * n_v4 + gnv];
        sync_cube();

        let mut t00 = z16;
        let mut t01 = z16;
        let mut t10 = z16;
        let mut t11 = z16;
        let mut t20 = z16;
        let mut t21 = z16;
        let mut t30 = z16;
        let mut t31 = z16;
        #[unroll]
        for p in 0..16usize {
            let a = sm_x[p * 17usize + ty];
            let wb = p * 33usize + tx;
            let b0 = sm_w[wb];
            let b1 = sm_w[wb + 16usize];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            t00 += b0 * a0;
            t01 += b1 * a0;
            t10 += b0 * a1;
            t11 += b1 * a1;
            t20 += b0 * a2;
            t21 += b1 * a2;
            t30 += b0 * a3;
            t31 += b1 * a3;
        }
        c00 += Vector::<f32, Const<4>>::cast_from(t00);
        c01 += Vector::<f32, Const<4>>::cast_from(t01);
        c10 += Vector::<f32, Const<4>>::cast_from(t10);
        c11 += Vector::<f32, Const<4>>::cast_from(t11);
        c20 += Vector::<f32, Const<4>>::cast_from(t20);
        c21 += Vector::<f32, Const<4>>::cast_from(t21);
        c30 += Vector::<f32, Const<4>>::cast_from(t30);
        c31 += Vector::<f32, Const<4>>::cast_from(t31);
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nv0 = base_nv + tx;
    let nv1 = nv0 + 16usize;
    let mut bv0 = z32;
    let mut bv1 = z32;
    if has_bias != 0u32 {
        if nv0 < n_v4 {
            let nr0 = nv0 * 4usize;
            #[unroll]
            for j in 0..4usize {
                bv0.insert(j, bias[nr0 + j]);
            }
        }
        if nv1 < n_v4 {
            let nr1 = nv1 * 4usize;
            #[unroll]
            for j in 0..4usize {
                bv1.insert(j, bias[nr1 + j]);
            }
        }
    }
    let rs = Vector::<f32, Const<4>>::new(res_scale);
    #[unroll]
    for ri in 0..4usize {
        let r = mr + ri;
        if r < m_u {
            let v0 = if ri == 0usize {
                c00
            } else if ri == 1usize {
                c10
            } else if ri == 2usize {
                c20
            } else {
                c30
            } + bv0;
            let v1 = if ri == 0usize {
                c01
            } else if ri == 1usize {
                c11
            } else if ri == 2usize {
                c21
            } else {
                c31
            } + bv1;
            let ob = r * n_v4;
            if add_residual != 0u32 {
                if nv0 < n_v4 {
                    out[ob + nv0] = out[ob + nv0] + v0 * rs;
                }
                if nv1 < n_v4 {
                    out[ob + nv1] = out[ob + nv1] + v1 * rs;
                }
            } else {
                if nv0 < n_v4 {
                    out[ob + nv0] = v0;
                }
                if nv1 < n_v4 {
                    out[ob + nv1] = v1;
                }
            }
        }
    }
}

/// Fused `F16` `W^T` `gate + up + SwiGLU` 32×64 GEMM (128 threads, `BK=16`, 6 bindings).
#[cube(launch_unchecked)]
pub fn gemm_f16_wt_32x64_swiglu_kernel(
    x: &[Vector<f32, Const<4>>],
    w_gate: &[Vector<f16, Const<4>>],
    b_gate: &[f32],
    w_up: &[Vector<f16, Const<4>>],
    b_up: &[f32],
    out: &mut [Vector<f32, Const<4>>],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize;
    let tx = tid % 16usize;
    let base_m = CUBE_POS_X as usize * 32usize;
    let base_nv = CUBE_POS_Y as usize * 16usize;
    let m_u = rows as usize;
    let k_v4 = (k_dim as usize) / 4usize;
    let n_v4 = (n_dim as usize) / 4usize;

    let mut sm_x: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(16usize * 9usize);
    let mut sm_wg: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(16usize * 17usize);
    let mut sm_wu: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(16usize * 17usize);

    let z32 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut g0 = z32;
    let mut g1 = z32;
    let mut g2 = z32;
    let mut g3 = z32;
    let mut u0 = z32;
    let mut u1 = z32;
    let mut u2 = z32;
    let mut u3 = z32;
    let z16 = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));

    let x_k4 = tid % 4usize;
    let x_mv = (tid % 32usize) / 4usize;
    let xm0 = base_m + x_mv * 4usize;
    let xr0 = if xm0 < m_u { xm0 } else { m_u - 1usize };
    let xr1 = if xm0 + 1usize < m_u {
        xm0 + 1usize
    } else {
        m_u - 1usize
    };
    let xr2 = if xm0 + 2usize < m_u {
        xm0 + 2usize
    } else {
        m_u - 1usize
    };
    let xr3 = if xm0 + 3usize < m_u {
        xm0 + 3usize
    } else {
        m_u - 1usize
    };

    let sub = tid % 64usize;
    let w_nv = sub % 16usize;
    let w_k0 = sub / 16usize; // 0..4
    let gnv_raw = base_nv + w_nv;
    let gnv = if gnv_raw < n_v4 {
        gnv_raw
    } else {
        n_v4 - 1usize
    };

    let num_kt = k_dim / 16u32;
    let mut kt = 0u32;
    while kt < num_kt {
        let kt_us = kt as usize;
        let k0 = kt_us * 16usize;
        if tid < 32usize {
            let xk4 = kt_us * 4usize + x_k4;
            let r0 = clamp_f16_vec4(x[xr0 * k_v4 + xk4]);
            let r1 = clamp_f16_vec4(x[xr1 * k_v4 + xk4]);
            let r2 = clamp_f16_vec4(x[xr2 * k_v4 + xk4]);
            let r3 = clamp_f16_vec4(x[xr3 * k_v4 + xk4]);
            let kb_x = x_k4 * 4usize;
            #[unroll]
            for j in 0..4usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                v.insert(0usize, r0.extract(j));
                v.insert(1usize, r1.extract(j));
                v.insert(2usize, r2.extract(j));
                v.insert(3usize, r3.extract(j));
                sm_x[(kb_x + j) * 9usize + x_mv] = v;
            }
        }
        if tid < 64usize {
            #[unroll]
            for s in 0..4usize {
                let lk = w_k0 + s * 4usize;
                sm_wg[lk * 17usize + w_nv] = w_gate[(k0 + lk) * n_v4 + gnv];
            }
        } else {
            #[unroll]
            for s in 0..4usize {
                let lk = w_k0 + s * 4usize;
                sm_wu[lk * 17usize + w_nv] = w_up[(k0 + lk) * n_v4 + gnv];
            }
        }
        sync_cube();

        let mut tg0 = z16;
        let mut tg1 = z16;
        let mut tg2 = z16;
        let mut tg3 = z16;
        let mut tu0 = z16;
        let mut tu1 = z16;
        let mut tu2 = z16;
        let mut tu3 = z16;
        #[unroll]
        for p in 0..16usize {
            let a = sm_x[p * 9usize + ty];
            let bg = sm_wg[p * 17usize + tx];
            let bu = sm_wu[p * 17usize + tx];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            tg0 += bg * a0;
            tg1 += bg * a1;
            tg2 += bg * a2;
            tg3 += bg * a3;
            tu0 += bu * a0;
            tu1 += bu * a1;
            tu2 += bu * a2;
            tu3 += bu * a3;
        }
        g0 += Vector::<f32, Const<4>>::cast_from(tg0);
        g1 += Vector::<f32, Const<4>>::cast_from(tg1);
        g2 += Vector::<f32, Const<4>>::cast_from(tg2);
        g3 += Vector::<f32, Const<4>>::cast_from(tg3);
        u0 += Vector::<f32, Const<4>>::cast_from(tu0);
        u1 += Vector::<f32, Const<4>>::cast_from(tu1);
        u2 += Vector::<f32, Const<4>>::cast_from(tu2);
        u3 += Vector::<f32, Const<4>>::cast_from(tu3);
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nv = base_nv + tx;
    if nv < n_v4 {
        let nr = nv * 4usize;
        let mut bgv = z32;
        let mut buv = z32;
        if has_bias != 0u32 {
            #[unroll]
            for j in 0..4usize {
                bgv.insert(j, b_gate[nr + j]);
                buv.insert(j, b_up[nr + j]);
            }
        }
        #[unroll]
        for ri in 0..4usize {
            let r = mr + ri;
            if r < m_u {
                let gv = if ri == 0usize {
                    g0
                } else if ri == 1usize {
                    g1
                } else if ri == 2usize {
                    g2
                } else {
                    g3
                } + bgv;
                let uv = if ri == 0usize {
                    u0
                } else if ri == 1usize {
                    u1
                } else if ri == 2usize {
                    u2
                } else {
                    u3
                } + buv;
                let mut ov = Vector::<f32, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let g = gv.extract(j);
                    let u = uv.extract(j);
                    let sig = if g < -88.0f32 {
                        0.0f32
                    } else {
                        1.0f32 / (1.0f32 + (-g).exp())
                    };
                    ov.insert(j, g * sig * u);
                }
                out[r * n_v4 + nv] = ov;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 4-row/plane Q8_0 GEMV (reuses X across 4 rows; safe for plane_size 32/64/128)
//    + Shared-memory FP16 GEMV fallback for variable-subgroup GPUs
// ---------------------------------------------------------------------------

/// 1-plane 4-row `Q8_0` GEMV (`CubeDim::new_1d(plane_size)`, <= 128 threads/cube).
/// Reuses `x` in registers across 4 output rows and keeps all `plane_sum` calls uniform.
#[cube(launch_unchecked)]
pub fn gemv_q8_0_4row_plane_kernel(
    x: &[Vector<f32, Const<4>>],
    w_scales: &[f32],
    w_qs: &[Vector<u32, Const<4>>],
    bias: &[f32],
    out: &mut [f32],
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    #[comptime] plane_size: u32,
) {
    let lane = UNIT_POS_X;
    let n_u = n_dim as usize;
    let base_col = CUBE_POS_X as usize * 4usize;
    let c0 = if base_col < n_u {
        base_col
    } else {
        n_u - 1usize
    };
    let c1 = if base_col + 1usize < n_u {
        base_col + 1usize
    } else {
        n_u - 1usize
    };
    let c2 = if base_col + 2usize < n_u {
        base_col + 2usize
    } else {
        n_u - 1usize
    };
    let c3 = if base_col + 3usize < n_u {
        base_col + 3usize
    } else {
        n_u - 1usize
    };

    let k_s16 = k_dim / 16u32;
    let ks_stride = k_s16 as usize;
    let bpr = (k_dim / 32u32) as usize;
    let qb0 = c0 * ks_stride;
    let qb1 = c1 * ks_stride;
    let qb2 = c2 * ks_stride;
    let qb3 = c3 * ks_stride;
    let sb0 = c0 * bpr;
    let sb1 = c1 * bpr;
    let sb2 = c2 * bpr;
    let sb3 = c3 * bpr;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let mut ks = lane;
    while ks < k_s16 {
        let ksu = ks as usize;
        let sb_off = ksu / 2usize;
        let k4 = ksu * 4usize;
        let v0 = w_qs[qb0 + ksu];
        let v1 = w_qs[qb1 + ksu];
        let v2 = w_qs[qb2 + ksu];
        let v3 = w_qs[qb3 + ksu];
        let s0 = w_scales[sb0 + sb_off];
        let s1 = w_scales[sb1 + sb_off];
        let s2 = w_scales[sb2 + sb_off];
        let s3 = w_scales[sb3 + sb_off];

        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;
        #[unroll]
        for j in 0..4usize {
            let xv = x[k4 + j];
            let x0 = xv.extract(0usize);
            let x1 = xv.extract(1usize);
            let x2 = xv.extract(2usize);
            let x3 = xv.extract(3usize);

            let w0 = v0.extract(j);
            d0 += (x0 * ((((w0 << 24u32) as i32) >> 24i32) as f32)
                + x1 * ((((w0 << 16u32) as i32) >> 24i32) as f32))
                + (x2 * ((((w0 << 8u32) as i32) >> 24i32) as f32)
                    + x3 * (((w0 as i32) >> 24i32) as f32));

            let w1 = v1.extract(j);
            d1 += (x0 * ((((w1 << 24u32) as i32) >> 24i32) as f32)
                + x1 * ((((w1 << 16u32) as i32) >> 24i32) as f32))
                + (x2 * ((((w1 << 8u32) as i32) >> 24i32) as f32)
                    + x3 * (((w1 as i32) >> 24i32) as f32));

            let w2 = v2.extract(j);
            d2 += (x0 * ((((w2 << 24u32) as i32) >> 24i32) as f32)
                + x1 * ((((w2 << 16u32) as i32) >> 24i32) as f32))
                + (x2 * ((((w2 << 8u32) as i32) >> 24i32) as f32)
                    + x3 * (((w2 as i32) >> 24i32) as f32));

            let w3 = v3.extract(j);
            d3 += (x0 * ((((w3 << 24u32) as i32) >> 24i32) as f32)
                + x1 * ((((w3 << 16u32) as i32) >> 24i32) as f32))
                + (x2 * ((((w3 << 8u32) as i32) >> 24i32) as f32)
                    + x3 * (((w3 as i32) >> 24i32) as f32));
        }
        acc0 += s0 * d0;
        acc1 += s1 * d1;
        acc2 += s2 * d2;
        acc3 += s3 * d3;
        ks += plane_size;
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);

    if lane == 0u32 {
        #[unroll]
        for i in 0..4usize {
            let col = base_col + i;
            if col < n_u {
                let mut val = if i == 0usize {
                    r0
                } else if i == 1usize {
                    r1
                } else if i == 2usize {
                    r2
                } else {
                    r3
                };
                if has_bias != 0u32 {
                    val += bias[col];
                }
                if add_residual != 0u32 {
                    out[col] = out[col] + val;
                } else {
                    out[col] = val;
                }
            }
        }
    }
}

/// Shared-memory `PackedF16` GEMV fallback for GPUs without a fixed subgroup size
/// (e.g. Intel, Mali, Adreno variable-width subgroups).
#[cube(launch_unchecked)]
pub fn gemv_f16_smem_kernel(
    x: &[Vector<f32, Const<4>>],
    w_f16: &[Vector<f16, Const<4>>],
    bias: &[f32],
    out: &mut [f32],
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
) {
    let local_row = UNIT_POS_Y as usize;
    let lane = UNIT_POS_X;
    let lane_us = lane as usize;
    let col = CUBE_POS_X as usize * 4usize + local_row;
    let k_v4 = k_dim / 4u32;

    let mut sm: Shared<[f32]> = Shared::new_slice(4usize * 64usize);
    let mut acc = 0.0f32;
    if col < n_dim as usize {
        let wb = col * (k_v4 as usize);
        let mut kv = lane;
        while kv < k_v4 {
            let kvu = kv as usize;
            let v = Vector::<f32, Const<4>>::cast_from(w_f16[wb + kvu]);
            let xv = x[kvu];
            acc += (xv.extract(0usize) * v.extract(0usize)
                + xv.extract(1usize) * v.extract(1usize))
                + (xv.extract(2usize) * v.extract(2usize) + xv.extract(3usize) * v.extract(3usize));
            kv += 64u32;
        }
    }
    let sbase = local_row * 64usize;
    sm[sbase + lane_us] = acc;
    sync_cube();
    let mut stride = 32u32;
    while stride > 0u32 {
        if lane < stride {
            let a = sm[sbase + lane_us];
            let b = sm[sbase + lane_us + stride as usize];
            sm[sbase + lane_us] = a + b;
        }
        sync_cube();
        stride = stride / 2u32;
    }
    if lane == 0u32 && col < n_dim as usize {
        let mut val = sm[sbase];
        if has_bias != 0u32 {
            val += bias[col];
        }
        if add_residual != 0u32 {
            out[col] = out[col] + val;
        } else {
            out[col] = val;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Fast FP16 1×1 Pointwise Conv2d + Mask + SiLU for `ConvSubsampler`
// ---------------------------------------------------------------------------

/// High-throughput FP16 32×128 pointwise 1×1 Conv2d over `[C_in, spatial]` + bias + mask + SiLU.
///
/// Requires `c_in % 16 == 0`, `c_out % 4 == 0`, `spatial % 4 == 0`.
/// Launch: `CubeCount::Static(spatial.div_ceil(128), c_out.div_ceil(32), 1)`, `CubeDim::new_1d(128)`.
#[cube(launch_unchecked)]
pub fn conv2d_pw1x1_silu_f16_kernel(
    x: &[Vector<f32, Const<4>>],
    w_f16: &[Vector<f16, Const<4>>],
    bias: &[f32],
    out: &mut [Vector<f32, Const<4>>],
    c_in: u32,
    c_out: u32,
    spatial: u32,
    w_out: u32,
    valid_h: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize; // 0..8 -> 4 C_out channels (32)
    let tx = tid % 16usize; // 0..16 -> tx & tx+16 vec4 spatial (128)
    let base_sv = CUBE_POS_X as usize * 32usize;
    let base_c = CUBE_POS_Y as usize * 32usize;
    let ci_v4 = (c_in as usize) / 4usize;
    let co_u = c_out as usize;
    let sp_v4 = (spatial as usize) / 4usize;

    let mut sm_w: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(16usize * 9usize);
    let mut sm_x: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(16usize * 33usize);

    let z32 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c00 = z32;
    let mut c01 = z32;
    let mut c10 = z32;
    let mut c11 = z32;
    let mut c20 = z32;
    let mut c21 = z32;
    let mut c30 = z32;
    let mut c31 = z32;
    let z16 = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));

    // W: 8 c_v4 × 4 k_v4 = 32 tasks (tid < 32).
    let w_k4 = tid % 4usize;
    let w_cv = (tid % 32usize) / 4usize;
    let wc0 = base_c + w_cv * 4usize;
    let cr0 = if wc0 < co_u { wc0 } else { co_u - 1usize };
    let cr1 = if wc0 + 1usize < co_u {
        wc0 + 1usize
    } else {
        co_u - 1usize
    };
    let cr2 = if wc0 + 2usize < co_u {
        wc0 + 2usize
    } else {
        co_u - 1usize
    };
    let cr3 = if wc0 + 3usize < co_u {
        wc0 + 3usize
    } else {
        co_u - 1usize
    };

    // X: 16 k × 32 s_v4 = 512 vec4<f32> -> 4 coalesced loads/thread along spatial!
    let x_sv = tid % 32usize;
    let x_k0 = tid / 32usize; // 0..4
    let gsv_raw = base_sv + x_sv;
    let gsv = if gsv_raw < sp_v4 {
        gsv_raw
    } else {
        sp_v4 - 1usize
    };

    let num_kt = c_in / 16u32;
    let mut kt = 0u32;
    while kt < num_kt {
        let kt_us = kt as usize;
        let k0 = kt_us * 16usize;
        if tid < 32usize {
            let wk4 = kt_us * 4usize + w_k4;
            let r0 = w_f16[cr0 * ci_v4 + wk4];
            let r1 = w_f16[cr1 * ci_v4 + wk4];
            let r2 = w_f16[cr2 * ci_v4 + wk4];
            let r3 = w_f16[cr3 * ci_v4 + wk4];
            let kb_w = w_k4 * 4usize;
            #[unroll]
            for j in 0..4usize {
                let mut v = Vector::<f16, Const<4>>::empty();
                v.insert(0usize, r0.extract(j));
                v.insert(1usize, r1.extract(j));
                v.insert(2usize, r2.extract(j));
                v.insert(3usize, r3.extract(j));
                sm_w[(kb_w + j) * 9usize + w_cv] = v;
            }
        }
        #[unroll]
        for s in 0..4usize {
            let lk = x_k0 + s * 4usize;
            sm_x[lk * 33usize + x_sv] = clamp_f16_vec4(x[(k0 + lk) * sp_v4 + gsv]);
        }
        sync_cube();

        let mut t00 = z16;
        let mut t01 = z16;
        let mut t10 = z16;
        let mut t11 = z16;
        let mut t20 = z16;
        let mut t21 = z16;
        let mut t30 = z16;
        let mut t31 = z16;
        #[unroll]
        for p in 0..16usize {
            let a = sm_w[p * 9usize + ty];
            let xb = p * 33usize + tx;
            let b0 = sm_x[xb];
            let b1 = sm_x[xb + 16usize];
            let a0 = Vector::<f16, Const<4>>::new(a.extract(0usize));
            let a1 = Vector::<f16, Const<4>>::new(a.extract(1usize));
            let a2 = Vector::<f16, Const<4>>::new(a.extract(2usize));
            let a3 = Vector::<f16, Const<4>>::new(a.extract(3usize));
            t00 += b0 * a0;
            t01 += b1 * a0;
            t10 += b0 * a1;
            t11 += b1 * a1;
            t20 += b0 * a2;
            t21 += b1 * a2;
            t30 += b0 * a3;
            t31 += b1 * a3;
        }
        c00 += Vector::<f32, Const<4>>::cast_from(t00);
        c01 += Vector::<f32, Const<4>>::cast_from(t01);
        c10 += Vector::<f32, Const<4>>::cast_from(t10);
        c11 += Vector::<f32, Const<4>>::cast_from(t11);
        c20 += Vector::<f32, Const<4>>::cast_from(t20);
        c21 += Vector::<f32, Const<4>>::cast_from(t21);
        c30 += Vector::<f32, Const<4>>::cast_from(t30);
        c31 += Vector::<f32, Const<4>>::cast_from(t31);
        sync_cube();
        kt += 1u32;
    }

    let wo = w_out as usize;
    let vh = valid_h as usize;
    let mc = base_c + ty * 4usize;
    let sv0 = base_sv + tx;
    let sv1 = sv0 + 16usize;

    #[unroll]
    for ri in 0..4usize {
        let gc = mc + ri;
        if gc < co_u {
            let b = Vector::<f32, Const<4>>::new(bias[gc]);
            let v0 = if ri == 0usize {
                c00
            } else if ri == 1usize {
                c10
            } else if ri == 2usize {
                c20
            } else {
                c30
            } + b;
            let v1 = if ri == 0usize {
                c01
            } else if ri == 1usize {
                c11
            } else if ri == 2usize {
                c21
            } else {
                c31
            } + b;
            let ob = gc * sp_v4;
            if sv0 < sp_v4 {
                let s_base = sv0 * 4usize;
                let mut o0 = Vector::<f32, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let val = v0.extract(j);
                    let active = (s_base + j) / wo < vh;
                    o0.insert(
                        j,
                        if active {
                            val / (1.0f32 + (-val).exp())
                        } else {
                            0.0f32
                        },
                    );
                }
                out[ob + sv0] = o0;
            }
            if sv1 < sp_v4 {
                let s_base = sv1 * 4usize;
                let mut o1 = Vector::<f32, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let val = v1.extract(j);
                    let active = (s_base + j) / wo < vh;
                    o1.insert(
                        j,
                        if active {
                            val / (1.0f32 + (-val).exp())
                        } else {
                            0.0f32
                        },
                    );
                }
                out[ob + sv1] = o1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Flash-Decode Split-KV for Single-Token Decode Attention
// ---------------------------------------------------------------------------

/// Split-KV Flash-Decode stage 1: `n_splits` parallel planes per head.
///
/// Supports `head_dim <= 4 * plane_size`.
/// Grid: `CubeCount::Static(n_heads, n_splits, 1)`, `CubeDim::new_1d(plane_size)`.
#[cube(launch_unchecked)]
pub fn flash_decode_split_plane_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    part_o: &mut [f32],
    part_m: &mut [f32],
    part_l: &mut [f32],
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    valid_kv: u32,
    n_splits: u32,
    scale: f32,
    #[comptime] plane_size: u32,
    #[comptime] use_four_regs: bool,
) {
    let hi = CUBE_POS_X as usize;
    let si = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let hd = head_dim as usize;
    let ns = n_splits as usize;
    let kvh = hi / (nh / nkv);

    let chunk = valid_kv.div_ceil(n_splits);
    let k_start = (si as u32) * chunk;
    let k_end_raw = k_start + chunk;
    let k_end = if k_end_raw < valid_kv {
        k_end_raw
    } else {
        valid_kv
    };

    let d0 = lane;
    let d1 = lane + plane_size;
    let d2 = lane + 2u32 * plane_size;
    let d3 = lane + 3u32 * plane_size;
    let q_base = hi * hd;
    let q0 = if d0 < head_dim {
        q[q_base + d0 as usize]
    } else {
        0.0f32
    };
    let q1 = if d1 < head_dim {
        q[q_base + d1 as usize]
    } else {
        0.0f32
    };
    let q2 = if use_four_regs && d2 < head_dim {
        q[q_base + d2 as usize]
    } else {
        0.0f32
    };
    let q3 = if use_four_regs && d3 < head_dim {
        q[q_base + d3 as usize]
    } else {
        0.0f32
    };

    let mut o0 = 0.0f32;
    let mut o1 = 0.0f32;
    let mut o2 = 0.0f32;
    let mut o3 = 0.0f32;
    let mut m = scale * 0.0f32 - 3.4028235e38f32;
    let mut l = 0.0f32;
    let stride_kv = nkv * hd;
    let mut ki = k_start;

    while ki + 4u32 <= k_end {
        let kb0 = (ki as usize * nkv + kvh) * hd;
        let kb1 = kb0 + stride_kv;
        let kb2 = kb1 + stride_kv;
        let kb3 = kb2 + stride_kv;
        let mut da = 0.0f32;
        let mut db = 0.0f32;
        let mut dc = 0.0f32;
        let mut dd = 0.0f32;
        if d0 < head_dim {
            let du = d0 as usize;
            da += q0 * k[kb0 + du];
            db += q0 * k[kb1 + du];
            dc += q0 * k[kb2 + du];
            dd += q0 * k[kb3 + du];
        }
        if d1 < head_dim {
            let du = d1 as usize;
            da += q1 * k[kb0 + du];
            db += q1 * k[kb1 + du];
            dc += q1 * k[kb2 + du];
            dd += q1 * k[kb3 + du];
        }
        if use_four_regs {
            if d2 < head_dim {
                let du = d2 as usize;
                da += q2 * k[kb0 + du];
                db += q2 * k[kb1 + du];
                dc += q2 * k[kb2 + du];
                dd += q2 * k[kb3 + du];
            }
            if d3 < head_dim {
                let du = d3 as usize;
                da += q3 * k[kb0 + du];
                db += q3 * k[kb1 + du];
                dc += q3 * k[kb2 + du];
                dd += q3 * k[kb3 + du];
            }
        }
        let s0 = plane_sum(da) * scale;
        let s1 = plane_sum(db) * scale;
        let s2 = plane_sum(dc) * scale;
        let s3 = plane_sum(dd) * scale;
        let m01 = if s0 > s1 { s0 } else { s1 };
        let m23 = if s2 > s3 { s2 } else { s3 };
        let mt = if m01 > m23 { m01 } else { m23 };
        let mn = if mt > m { mt } else { m };
        let alpha = if mn > m { (m - mn).exp() } else { 1.0f32 };
        let p0 = if s0 == mn { 1.0f32 } else { (s0 - mn).exp() };
        let p1 = if s1 == mn { 1.0f32 } else { (s1 - mn).exp() };
        let p2 = if s2 == mn { 1.0f32 } else { (s2 - mn).exp() };
        let p3 = if s3 == mn { 1.0f32 } else { (s3 - mn).exp() };
        m = mn;
        l = l * alpha + ((p0 + p1) + (p2 + p3));
        if d0 < head_dim {
            let du = d0 as usize;
            o0 = o0 * alpha
                + ((p0 * v[kb0 + du] + p1 * v[kb1 + du]) + (p2 * v[kb2 + du] + p3 * v[kb3 + du]));
        }
        if d1 < head_dim {
            let du = d1 as usize;
            o1 = o1 * alpha
                + ((p0 * v[kb0 + du] + p1 * v[kb1 + du]) + (p2 * v[kb2 + du] + p3 * v[kb3 + du]));
        }
        if use_four_regs {
            if d2 < head_dim {
                let du = d2 as usize;
                o2 = o2 * alpha
                    + ((p0 * v[kb0 + du] + p1 * v[kb1 + du])
                        + (p2 * v[kb2 + du] + p3 * v[kb3 + du]));
            }
            if d3 < head_dim {
                let du = d3 as usize;
                o3 = o3 * alpha
                    + ((p0 * v[kb0 + du] + p1 * v[kb1 + du])
                        + (p2 * v[kb2 + du] + p3 * v[kb3 + du]));
            }
        }
        ki += 4u32;
    }
    while ki < k_end {
        let kb = (ki as usize * nkv + kvh) * hd;
        let mut dp = 0.0f32;
        if d0 < head_dim {
            dp += q0 * k[kb + d0 as usize];
        }
        if d1 < head_dim {
            dp += q1 * k[kb + d1 as usize];
        }
        if use_four_regs {
            if d2 < head_dim {
                dp += q2 * k[kb + d2 as usize];
            }
            if d3 < head_dim {
                dp += q3 * k[kb + d3 as usize];
            }
        }
        let s = plane_sum(dp) * scale;
        let alpha = if s > m { (m - s).exp() } else { 1.0f32 };
        let pw = if s > m { 1.0f32 } else { (s - m).exp() };
        if s > m {
            l = l * alpha + 1.0f32;
            m = s;
        } else {
            l += pw;
        }
        if d0 < head_dim {
            o0 = o0 * alpha + pw * v[kb + d0 as usize];
        }
        if d1 < head_dim {
            o1 = o1 * alpha + pw * v[kb + d1 as usize];
        }
        if use_four_regs {
            if d2 < head_dim {
                o2 = o2 * alpha + pw * v[kb + d2 as usize];
            }
            if d3 < head_dim {
                o3 = o3 * alpha + pw * v[kb + d3 as usize];
            }
        }
        ki += 1u32;
    }

    let po_base = (hi * ns + si) * hd;
    if d0 < head_dim {
        part_o[po_base + d0 as usize] = o0;
    }
    if d1 < head_dim {
        part_o[po_base + d1 as usize] = o1;
    }
    if use_four_regs {
        if d2 < head_dim {
            part_o[po_base + d2 as usize] = o2;
        }
        if d3 < head_dim {
            part_o[po_base + d3 as usize] = o3;
        }
    }
    if lane == 0u32 {
        part_m[hi * ns + si] = m;
        part_l[hi * ns + si] = l;
    }
}

/// Split-KV Flash-Decode stage 2: combines `n_splits` partials per head via log-sum-exp.
///
/// Grid: `CubeCount::Static(n_heads, 1, 1)`, `CubeDim::new_1d(plane_size)`.
#[cube(launch_unchecked)]
pub fn flash_decode_combine_kernel(
    part_o: &[f32],
    part_m: &[f32],
    part_l: &[f32],
    out: &mut [f32],
    head_dim: u32,
    n_splits: u32,
    #[comptime] plane_size: u32,
    #[comptime] use_four_regs: bool,
) {
    let hi = CUBE_POS_X as usize;
    let lane = UNIT_POS_X;
    let hd = head_dim as usize;
    let ns = n_splits as usize;
    let d0 = lane;
    let d1 = lane + plane_size;
    let d2 = lane + 2u32 * plane_size;
    let d3 = lane + 3u32 * plane_size;

    let mut m_max = part_m[hi * ns];
    let mut s = 1usize;
    while s < ns {
        let mv = part_m[hi * ns + s];
        if mv > m_max {
            m_max = mv;
        }
        s += 1usize;
    }
    let mut l_tot = 0.0f32;
    let mut o0 = 0.0f32;
    let mut o1 = 0.0f32;
    let mut o2 = 0.0f32;
    let mut o3 = 0.0f32;
    s = 0usize;
    while s < ns {
        let lv = part_l[hi * ns + s];
        if lv > 0.0f32 {
            let w = (part_m[hi * ns + s] - m_max).exp();
            l_tot += lv * w;
            let pb = (hi * ns + s) * hd;
            if d0 < head_dim {
                o0 += part_o[pb + d0 as usize] * w;
            }
            if d1 < head_dim {
                o1 += part_o[pb + d1 as usize] * w;
            }
            if use_four_regs {
                if d2 < head_dim {
                    o2 += part_o[pb + d2 as usize] * w;
                }
                if d3 < head_dim {
                    o3 += part_o[pb + d3 as usize] * w;
                }
            }
        }
        s += 1usize;
    }
    let inv_l = if l_tot > 0.0f32 {
        1.0f32 / l_tot
    } else {
        0.0f32
    };
    let ob = hi * hd;
    if d0 < head_dim {
        out[ob + d0 as usize] = o0 * inv_l;
    }
    if d1 < head_dim {
        out[ob + d1 as usize] = o1 * inv_l;
    }
    if use_four_regs {
        if d2 < head_dim {
            out[ob + d2 as usize] = o2 * inv_l;
        }
        if d3 < head_dim {
            out[ob + d3 as usize] = o3 * inv_l;
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Zero-Barrier Plane RMSNorm & Fused QKV Split + QK-RMSNorm + RoPE (+ KV Append)
// ---------------------------------------------------------------------------

/// Zero-barrier, zero-LDS single-plane RMSNorm (`CubeCount::Static(rows, 1, 1)`).
#[cube(launch_unchecked)]
pub fn rmsnorm_plane_kernel(
    x: &[f32],
    weight: &[f32],
    out: &mut [f32],
    dim: u32,
    eps: f32,
    #[comptime] plane_size: u32,
) {
    let row = CUBE_POS_X as usize;
    let lane = UNIT_POS_X;
    let base = row * (dim as usize);
    let mut partial = 0.0f32;
    let mut i = lane;
    while i < dim {
        let v = x[base + i as usize];
        partial += v * v;
        i += plane_size;
    }
    let total_sq = plane_sum(partial);
    let scale = 1.0f32 / (total_sq / (dim as f32) + eps).sqrt();
    let mut j = lane;
    while j < dim {
        let idx = base + j as usize;
        out[idx] = x[idx] * scale * weight[j as usize];
        j += plane_size;
    }
}

/// Fused encoder QKV split + QK RMSNorm + NeoX RoPE (zero barriers, zero LDS, 1× trig!).
///
/// Supports `head_dim <= 4 * plane_size` (each lane handles up to 2 RoPE pairs).
/// Grid: `CubeCount::Static(n_heads, seq_len, 1)`, `CubeDim::new_1d(plane_size)`.
#[cube(launch_unchecked)]
pub fn enc_qkv_split_rmsnorm_rope_plane_kernel(
    qkv: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
    n_heads: u32,
    head_dim: u32,
    eps: f32,
    ln_theta: f32,
    #[comptime] plane_size: u32,
    #[comptime] use_two_pairs: bool,
) {
    let hi = CUBE_POS_X as usize;
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X;
    let nh = n_heads as usize;
    let hd = head_dim as usize;
    let half = hd / 2usize;
    let half_u = head_dim / 2u32;
    let h_dim = nh * hd;

    let q_in_b = t * 3usize * h_dim + hi * hd;
    let k_in_b = q_in_b + h_dim;
    let v_in_b = q_in_b + 2usize * h_dim;
    let out_b = (t * nh + hi) * hd;

    let p0 = lane;
    let p1 = lane + plane_size;

    let mut q_sq = 0.0f32;
    let mut k_sq = 0.0f32;

    let mut q0a = 0.0f32;
    let mut q0b = 0.0f32;
    let mut k0a = 0.0f32;
    let mut k0b = 0.0f32;
    if p0 < half_u {
        let pu = p0 as usize;
        q0a = qkv[q_in_b + pu];
        q0b = qkv[q_in_b + half + pu];
        k0a = qkv[k_in_b + pu];
        k0b = qkv[k_in_b + half + pu];
        q_sq += q0a * q0a + q0b * q0b;
        k_sq += k0a * k0a + k0b * k0b;
        v_out[out_b + pu] = qkv[v_in_b + pu];
        v_out[out_b + half + pu] = qkv[v_in_b + half + pu];
    }

    let mut q1a = 0.0f32;
    let mut q1b = 0.0f32;
    let mut k1a = 0.0f32;
    let mut k1b = 0.0f32;
    if use_two_pairs && p1 < half_u {
        let pu = p1 as usize;
        q1a = qkv[q_in_b + pu];
        q1b = qkv[q_in_b + half + pu];
        k1a = qkv[k_in_b + pu];
        k1b = qkv[k_in_b + half + pu];
        q_sq += q1a * q1a + q1b * q1b;
        k_sq += k1a * k1a + k1b * k1b;
        v_out[out_b + pu] = qkv[v_in_b + pu];
        v_out[out_b + half + pu] = qkv[v_in_b + half + pu];
    }

    let q_scale = 1.0f32 / (plane_sum(q_sq) / (head_dim as f32) + eps).sqrt();
    let k_scale = 1.0f32 / (plane_sum(k_sq) / (head_dim as f32) + eps).sqrt();
    let tf = t as f32;
    let inv_hd = 2.0f32 / (head_dim as f32);

    if p0 < half_u {
        let pu = p0 as usize;
        let angle = tf * (-(pu as f32) * inv_hd * ln_theta).exp();
        let c = angle.cos();
        let s = angle.sin();
        let qa = q0a * q_scale * q_norm[pu];
        let qb = q0b * q_scale * q_norm[half + pu];
        q_out[out_b + pu] = qa * c - qb * s;
        q_out[out_b + half + pu] = qb * c + qa * s;
        let ka = k0a * k_scale * k_norm[pu];
        let kb = k0b * k_scale * k_norm[half + pu];
        k_out[out_b + pu] = ka * c - kb * s;
        k_out[out_b + half + pu] = kb * c + ka * s;
    }
    if use_two_pairs && p1 < half_u {
        let pu = p1 as usize;
        let angle = tf * (-(pu as f32) * inv_hd * ln_theta).exp();
        let c = angle.cos();
        let s = angle.sin();
        let qa = q1a * q_scale * q_norm[pu];
        let qb = q1b * q_scale * q_norm[half + pu];
        q_out[out_b + pu] = qa * c - qb * s;
        q_out[out_b + half + pu] = qb * c + qa * s;
        let ka = k1a * k_scale * k_norm[pu];
        let kb = k1b * k_scale * k_norm[half + pu];
        k_out[out_b + pu] = ka * c - kb * s;
        k_out[out_b + half + pu] = kb * c + ka * s;
    }
}

/// Shared-memory fallback for fused encoder QKV split + QK RMSNorm + NeoX RoPE.
#[cube(launch_unchecked)]
pub fn enc_qkv_split_rmsnorm_rope_smem_kernel(
    qkv: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
    n_heads: u32,
    head_dim: u32,
    eps: f32,
    ln_theta: f32,
    half_block: u32,
    #[comptime] block_size: usize,
) {
    let hi = CUBE_POS_X as usize;
    let t = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X;
    let tid_us = tid as usize;
    let nh = n_heads as usize;
    let hd = head_dim as usize;
    let half = hd / 2usize;
    let half_u = head_dim / 2u32;
    let h_dim = nh * hd;

    let q_in_b = t * 3usize * h_dim + hi * hd;
    let k_in_b = q_in_b + h_dim;
    let v_in_b = q_in_b + 2usize * h_dim;
    let out_b = (t * nh + hi) * hd;

    let mut q_sq = 0.0f32;
    let mut k_sq = 0.0f32;
    let mut i = tid;
    while i < head_dim {
        let iu = i as usize;
        let qv = qkv[q_in_b + iu];
        let kv = qkv[k_in_b + iu];
        q_sq += qv * qv;
        k_sq += kv * kv;
        v_out[out_b + iu] = qkv[v_in_b + iu];
        i += block_size as u32;
    }
    let mut sm_q: Shared<[f32]> = Shared::new_slice(block_size);
    let mut sm_k: Shared<[f32]> = Shared::new_slice(block_size);
    sm_q[tid_us] = q_sq;
    sm_k[tid_us] = k_sq;
    sync_cube();
    let mut stride = half_block;
    while stride > 0u32 {
        if tid < stride {
            let su = stride as usize;
            sm_q[tid_us] = sm_q[tid_us] + sm_q[tid_us + su];
            sm_k[tid_us] = sm_k[tid_us] + sm_k[tid_us + su];
        }
        sync_cube();
        stride = stride / 2u32;
    }
    let q_scale = 1.0f32 / (sm_q[0usize] / (head_dim as f32) + eps).sqrt();
    let k_scale = 1.0f32 / (sm_k[0usize] / (head_dim as f32) + eps).sqrt();
    let tf = t as f32;
    let inv_hd = 2.0f32 / (head_dim as f32);

    let mut p = tid;
    while p < half_u {
        let pu = p as usize;
        let angle = tf * (-(pu as f32) * inv_hd * ln_theta).exp();
        let c = angle.cos();
        let s = angle.sin();
        let qa = qkv[q_in_b + pu] * q_scale * q_norm[pu];
        let qb = qkv[q_in_b + half + pu] * q_scale * q_norm[half + pu];
        q_out[out_b + pu] = qa * c - qb * s;
        q_out[out_b + half + pu] = qb * c + qa * s;
        let ka = qkv[k_in_b + pu] * k_scale * k_norm[pu];
        let kb = qkv[k_in_b + half + pu] * k_scale * k_norm[half + pu];
        k_out[out_b + pu] = ka * c - kb * s;
        k_out[out_b + half + pu] = kb * c + ka * s;
        p += block_size as u32;
    }
}

/// Fused decoder self-QKV split + QK RMSNorm + NeoX RoPE + direct self-KV cache append!
///
/// Replaces 4 separate launches (`rmsnorm_rope(q)`, `rmsnorm_rope(k)`, `kv_append(k)`, `kv_append(v)`).
/// Grid: `CubeCount::Static(n_heads, seq_len, 1)`, `CubeDim::new_1d(plane_size)`.
#[cube(launch_unchecked)]
pub fn dec_qkv_rope_append_plane_kernel(
    qkv: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    q_out: &mut [f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    eps: f32,
    ln_theta: f32,
    #[comptime] plane_size: u32,
    #[comptime] use_two_pairs: bool,
) {
    let hi = CUBE_POS_X as usize;
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let hd = head_dim as usize;
    let half = hd / 2usize;
    let half_u = head_dim / 2u32;
    let h_dim = nh * hd;
    let kv_dim = nkv * hd;
    let qkv_stride = h_dim + 2usize * kv_dim;

    let row_b = t * qkv_stride;
    let q_in_b = row_b + hi * hd;
    let q_out_b = (t * nh + hi) * hd;

    let p0 = lane;
    let p1 = lane + plane_size;
    let tf = (pos_offset as usize + t) as f32;
    let inv_hd = 2.0f32 / (head_dim as f32);

    let mut q_sq = 0.0f32;
    let mut q0a = 0.0f32;
    let mut q0b = 0.0f32;
    if p0 < half_u {
        let pu = p0 as usize;
        q0a = qkv[q_in_b + pu];
        q0b = qkv[q_in_b + half + pu];
        q_sq += q0a * q0a + q0b * q0b;
    }
    let mut q1a = 0.0f32;
    let mut q1b = 0.0f32;
    if use_two_pairs && p1 < half_u {
        let pu = p1 as usize;
        q1a = qkv[q_in_b + pu];
        q1b = qkv[q_in_b + half + pu];
        q_sq += q1a * q1a + q1b * q1b;
    }
    let q_scale = 1.0f32 / (plane_sum(q_sq) / (head_dim as f32) + eps).sqrt();

    let mut c0 = 1.0f32;
    let mut s0 = 0.0f32;
    if p0 < half_u {
        let pu = p0 as usize;
        let angle = tf * (-(pu as f32) * inv_hd * ln_theta).exp();
        c0 = angle.cos();
        s0 = angle.sin();
        let qa = q0a * q_scale * q_norm[pu];
        let qb = q0b * q_scale * q_norm[half + pu];
        q_out[q_out_b + pu] = qa * c0 - qb * s0;
        q_out[q_out_b + half + pu] = qb * c0 + qa * s0;
    }
    let mut c1 = 1.0f32;
    let mut s1 = 0.0f32;
    if use_two_pairs && p1 < half_u {
        let pu = p1 as usize;
        let angle = tf * (-(pu as f32) * inv_hd * ln_theta).exp();
        c1 = angle.cos();
        s1 = angle.sin();
        let qa = q1a * q_scale * q_norm[pu];
        let qb = q1b * q_scale * q_norm[half + pu];
        q_out[q_out_b + pu] = qa * c1 - qb * s1;
        q_out[q_out_b + half + pu] = qb * c1 + qa * s1;
    }

    // `hi = CUBE_POS_X` is workgroup-uniform, so `plane_sum` below is strictly subgroup-uniform.
    if hi < nkv {
        let k_in_b = row_b + h_dim + hi * hd;
        let v_in_b = row_b + h_dim + kv_dim + hi * hd;
        let kv_out_b = ((pos_offset as usize + t) * nkv + hi) * hd;
        let mut k_sq = 0.0f32;
        let mut k0a = 0.0f32;
        let mut k0b = 0.0f32;
        if p0 < half_u {
            let pu = p0 as usize;
            k0a = qkv[k_in_b + pu];
            k0b = qkv[k_in_b + half + pu];
            k_sq += k0a * k0a + k0b * k0b;
            v_cache[kv_out_b + pu] = qkv[v_in_b + pu];
            v_cache[kv_out_b + half + pu] = qkv[v_in_b + half + pu];
        }
        let mut k1a = 0.0f32;
        let mut k1b = 0.0f32;
        if use_two_pairs && p1 < half_u {
            let pu = p1 as usize;
            k1a = qkv[k_in_b + pu];
            k1b = qkv[k_in_b + half + pu];
            k_sq += k1a * k1a + k1b * k1b;
            v_cache[kv_out_b + pu] = qkv[v_in_b + pu];
            v_cache[kv_out_b + half + pu] = qkv[v_in_b + half + pu];
        }
        let k_scale = 1.0f32 / (plane_sum(k_sq) / (head_dim as f32) + eps).sqrt();
        if p0 < half_u {
            let pu = p0 as usize;
            let ka = k0a * k_scale * k_norm[pu];
            let kb = k0b * k_scale * k_norm[half + pu];
            k_cache[kv_out_b + pu] = ka * c0 - kb * s0;
            k_cache[kv_out_b + half + pu] = kb * c0 + ka * s0;
        }
        if use_two_pairs && p1 < half_u {
            let pu = p1 as usize;
            let ka = k1a * k_scale * k_norm[pu];
            let kb = k1b * k_scale * k_norm[half + pu];
            k_cache[kv_out_b + pu] = ka * c1 - kb * s1;
            k_cache[kv_out_b + half + pu] = kb * c1 + ka * s1;
        }
    }
}

/// Shared-memory fallback for fused decoder self-QKV split + QK RMSNorm + RoPE + KV append.
#[cube(launch_unchecked)]
pub fn dec_qkv_rope_append_smem_kernel(
    qkv: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    q_out: &mut [f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    eps: f32,
    ln_theta: f32,
    half_block: u32,
    #[comptime] block_size: usize,
) {
    let hi = CUBE_POS_X as usize;
    let t = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X;
    let tid_us = tid as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let hd = head_dim as usize;
    let half = hd / 2usize;
    let half_u = head_dim / 2u32;
    let h_dim = nh * hd;
    let kv_dim = nkv * hd;
    let qkv_stride = h_dim + 2usize * kv_dim;
    let row_b = t * qkv_stride;
    let q_in_b = row_b + hi * hd;
    let q_out_b = (t * nh + hi) * hd;

    let mut q_sq = 0.0f32;
    let mut i = tid;
    while i < head_dim {
        let v = qkv[q_in_b + i as usize];
        q_sq += v * v;
        i += block_size as u32;
    }
    let mut sm: Shared<[f32]> = Shared::new_slice(block_size);
    sm[tid_us] = q_sq;
    sync_cube();
    let mut stride = half_block;
    while stride > 0u32 {
        if tid < stride {
            sm[tid_us] = sm[tid_us] + sm[tid_us + stride as usize];
        }
        sync_cube();
        stride = stride / 2u32;
    }
    let q_scale = 1.0f32 / (sm[0usize] / (head_dim as f32) + eps).sqrt();
    let tf = (pos_offset as usize + t) as f32;
    let inv_hd = 2.0f32 / (head_dim as f32);

    let mut p = tid;
    while p < half_u {
        let pu = p as usize;
        let angle = tf * (-(pu as f32) * inv_hd * ln_theta).exp();
        let c = angle.cos();
        let s = angle.sin();
        let qa = qkv[q_in_b + pu] * q_scale * q_norm[pu];
        let qb = qkv[q_in_b + half + pu] * q_scale * q_norm[half + pu];
        q_out[q_out_b + pu] = qa * c - qb * s;
        q_out[q_out_b + half + pu] = qb * c + qa * s;
        p += block_size as u32;
    }

    if hi < nkv {
        let k_in_b = row_b + h_dim + hi * hd;
        let v_in_b = row_b + h_dim + kv_dim + hi * hd;
        let kv_out_b = ((pos_offset as usize + t) * nkv + hi) * hd;
        let mut k_sq = 0.0f32;
        let mut ki = tid;
        while ki < head_dim {
            let iu = ki as usize;
            let kv = qkv[k_in_b + iu];
            k_sq += kv * kv;
            v_cache[kv_out_b + iu] = qkv[v_in_b + iu];
            ki += block_size as u32;
        }
        sync_cube();
        sm[tid_us] = k_sq;
        sync_cube();
        let mut st = half_block;
        while st > 0u32 {
            if tid < st {
                sm[tid_us] = sm[tid_us] + sm[tid_us + st as usize];
            }
            sync_cube();
            st = st / 2u32;
        }
        let k_scale = 1.0f32 / (sm[0usize] / (head_dim as f32) + eps).sqrt();
        let mut kp = tid;
        while kp < half_u {
            let pu = kp as usize;
            let angle = tf * (-(pu as f32) * inv_hd * ln_theta).exp();
            let c = angle.cos();
            let s = angle.sin();
            let ka = qkv[k_in_b + pu] * k_scale * k_norm[pu];
            let kb = qkv[k_in_b + half + pu] * k_scale * k_norm[half + pu];
            k_cache[kv_out_b + pu] = ka * c - kb * s;
            k_cache[kv_out_b + half + pu] = kb * c + ka * s;
            kp += block_size as u32;
        }
    }
}

/// Batched single-cube argmax for K-step GPU decoding: writes `(best_id, best_val)` to
/// `(batch_ids[slot], batch_vals[slot])` and stores a bounds-clamped token id into
/// `cur_id[0]` so subsequent GPU decode steps feed directly without a host round-trip.
#[cube(launch_unchecked)]
pub fn argmax_batch_dev_kernel(
    logits: &[f32],
    cur_id: &mut [u32],
    batch_ids: &mut [u32],
    batch_vals: &mut [f32],
    slot: u32,
    n: u32,
    half_block: u32,
    init_neg_inf: f32,
    #[comptime] block_size: usize,
) {
    let tid = UNIT_POS_X;
    let tid_us = tid as usize;
    let mut best_v = init_neg_inf;
    let mut best_i = n;
    let mut i = tid;
    while i < n {
        let v = logits[i as usize];
        if v > best_v || (v == best_v && i < best_i) {
            best_v = v;
            best_i = i;
        }
        i += block_size as u32;
    }
    let mut sm_v: Shared<[f32]> = Shared::new_slice(block_size);
    let mut sm_i: Shared<[u32]> = Shared::new_slice(block_size);
    sm_v[tid_us] = best_v;
    sm_i[tid_us] = best_i;
    sync_cube();

    let mut stride = half_block;
    while stride > 0u32 {
        if tid < stride {
            let v0 = sm_v[tid_us];
            let i0 = sm_i[tid_us];
            let v1 = sm_v[tid_us + stride as usize];
            let i1 = sm_i[tid_us + stride as usize];
            if v1 > v0 || (v1 == v0 && i1 < i0) {
                sm_v[tid_us] = v1;
                sm_i[tid_us] = i1;
            }
        }
        sync_cube();
        stride = stride / 2u32;
    }
    if tid == 0u32 {
        let bi = sm_i[0usize];
        let bv = sm_v[0usize];
        batch_ids[slot as usize] = bi;
        batch_vals[slot as usize] = bv;
        cur_id[0usize] = if bi < n { bi } else { 0u32 };
    }
}

// ---------------------------------------------------------------------------
// 8. Spatial-Tiled Conv2d(1 -> C_out, 3x3 s=2 p=1) + Tiled FP16 FlashAttention-2
//    + FP16 Cross-KV Decode Attention
// ---------------------------------------------------------------------------

/// Spatial-tiled `Conv2d(1 -> C_out, 3x3, stride=2, pad=1) + time mask + SiLU`.
///
/// Loads each 3x3 input patch once into registers and broadcasts `w[c, 0..9]` across
/// 16 output channels per workgroup (~5-17x faster than per-element conv0).
/// Grid: `CubeCount::Static((h_out * w_out).div_ceil(64), c_out.div_ceil(16), 1)`, `CubeDim::new_1d(64)`.
#[cube(launch_unchecked)]
pub fn conv2d_c1_3x3_s2_p1_silu_tiled_kernel(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    c_out: u32,
    h_in: u32,
    w_in: u32,
    h_out: u32,
    w_out: u32,
    valid_h: u32,
) {
    let s = CUBE_POS_X as usize * 64usize + UNIT_POS_X as usize;
    let plane = (h_out * w_out) as usize;
    let c_base = CUBE_POS_Y as usize * 16usize;
    let co_u = c_out as usize;
    if s < plane {
        let wo = w_out as usize;
        let oh = s / wo;
        let ow = s % wo;
        let active = oh < valid_h as usize;
        let mut x00 = 0.0f32;
        let mut x01 = 0.0f32;
        let mut x02 = 0.0f32;
        let mut x10 = 0.0f32;
        let mut x11 = 0.0f32;
        let mut x12 = 0.0f32;
        let mut x20 = 0.0f32;
        let mut x21 = 0.0f32;
        let mut x22 = 0.0f32;
        if active {
            let hi = h_in as i32;
            let wi = w_in as i32;
            let wus = w_in as usize;
            let ih0 = (oh * 2) as i32 - 1;
            let ih1 = ih0 + 1;
            let ih2 = ih0 + 2;
            let iw0 = (ow * 2) as i32 - 1;
            let iw1 = iw0 + 1;
            let iw2 = iw0 + 2;
            let v_w0 = iw0 >= 0 && iw0 < wi;
            let v_w1 = iw1 >= 0 && iw1 < wi;
            let v_w2 = iw2 >= 0 && iw2 < wi;
            if ih0 >= 0 && ih0 < hi {
                let r = ih0 as usize * wus;
                if v_w0 {
                    x00 = x[r + iw0 as usize];
                }
                if v_w1 {
                    x01 = x[r + iw1 as usize];
                }
                if v_w2 {
                    x02 = x[r + iw2 as usize];
                }
            }
            if ih1 >= 0 && ih1 < hi {
                let r = ih1 as usize * wus;
                if v_w0 {
                    x10 = x[r + iw0 as usize];
                }
                if v_w1 {
                    x11 = x[r + iw1 as usize];
                }
                if v_w2 {
                    x12 = x[r + iw2 as usize];
                }
            }
            if ih2 >= 0 && ih2 < hi {
                let r = ih2 as usize * wus;
                if v_w0 {
                    x20 = x[r + iw0 as usize];
                }
                if v_w1 {
                    x21 = x[r + iw1 as usize];
                }
                if v_w2 {
                    x22 = x[r + iw2 as usize];
                }
            }
        }
        #[unroll]
        for lc in 0..16usize {
            let c = c_base + lc;
            if c < co_u {
                let val = if active {
                    let wb = c * 9usize;
                    let acc = bias[c]
                        + (x00 * w[wb] + x01 * w[wb + 1usize] + x02 * w[wb + 2usize])
                        + (x10 * w[wb + 3usize] + x11 * w[wb + 4usize] + x12 * w[wb + 5usize])
                        + (x20 * w[wb + 6usize] + x21 * w[wb + 7usize] + x22 * w[wb + 8usize]);
                    acc / (1.0f32 + (-acc).exp())
                } else {
                    0.0f32
                };
                out[c * plane + s] = val;
            }
        }
    }
}

/// Tiled FP16 FlashAttention-2 for bidirectional multi-query self-attention (`BQ=32, BK=32`).
///
/// Shares K/V tiles across 32 queries in LDS and computes both `Q @ K^T` and `P @ V`
/// with `v_pk_fma_f16` (3.1x faster at T=93, 6.6x faster at T=372).
/// Supports `d_v4 in {16, 24, 32}` (`head_dim in {64, 96, 128}`).
/// Grid: `CubeCount::Static(q_len.div_ceil(32), n_heads, 1)`, `CubeDim::new_1d(128)`.
#[cube(launch_unchecked)]
pub fn flash_attention_f16_tiled_kernel(
    q: &[Vector<f32, Const<4>>],
    k: &[Vector<f32, Const<4>>],
    v: &[Vector<f32, Const<4>>],
    out: &mut [Vector<f32, Const<4>>],
    q_len: u32,
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    valid_kv: u32,
    scale: f32,
    #[comptime] d_v4: usize,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 8usize; // 0..16 (2 queries/thread -> 32 queries)
    let tx = tid % 8usize; // 0..8  (4 keys/thread in S; d_v4/8 vec4 cols in O)
    let base_q = CUBE_POS_X as usize * 32usize;
    let hi = CUBE_POS_Y as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kvh = hi / (nh / nkv);
    let q_u = q_len as usize;
    let k_end = if kv_len < valid_kv { kv_len } else { valid_kv } as usize;
    let q_stride = nh * d_v4;
    let kv_stride = nkv * d_v4;
    let d_stride = d_v4 + 1usize;

    let mut sm_q: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * d_stride);
    let mut sm_kv: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(32usize * d_stride);
    let mut sm_s: Shared<[f32]> = Shared::new_slice(32usize * 33usize);
    let mut sm_m: Shared<[f32]> = Shared::new_slice(32usize);
    let mut sm_l: Shared<[f32]> = Shared::new_slice(32usize);
    let mut sm_alpha: Shared<[f32]> = Shared::new_slice(32usize);

    let z16 = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
    let q_tot = 32usize * d_v4;
    let mut idx = tid;
    while idx < q_tot {
        let qr = idx / d_v4;
        let dv = idx % d_v4;
        let gq = base_q + qr;
        sm_q[qr * d_stride + dv] = if gq < q_u {
            clamp_f16_vec4(q[gq * q_stride + hi * d_v4 + dv])
        } else {
            z16
        };
        idx += 128usize;
    }
    if tid < 32usize {
        sm_m[tid] = scale * 0.0f32 - 3.4028235e38f32;
        sm_l[tid] = 0.0f32;
    }
    sync_cube();

    let z32 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut o00 = z32;
    let mut o01 = z32;
    let mut o02 = z32;
    let mut o03 = z32;
    let mut o10 = z32;
    let mut o11 = z32;
    let mut o12 = z32;
    let mut o13 = z32;

    let num_kt = k_end.div_ceil(32usize);
    let mut kt = 0usize;
    while kt < num_kt {
        let k0 = kt * 32usize;
        let mut li = tid;
        while li < q_tot {
            let kr = li / d_v4;
            let dv = li % d_v4;
            let gk = k0 + kr;
            sm_kv[kr * d_stride + dv] = if gk < k_end {
                clamp_f16_vec4(k[gk * kv_stride + kvh * d_v4 + dv])
            } else {
                z16
            };
            li += 128usize;
        }
        sync_cube();

        let q0 = ty * 2usize;
        let q1 = q0 + 1usize;
        let kc0 = tx * 4usize;
        let mut s00 = z32;
        let mut s01 = z32;
        let mut s02 = z32;
        let mut s03 = z32;
        let mut s10 = z32;
        let mut s11 = z32;
        let mut s12 = z32;
        let mut s13 = z32;
        let mut d00 = z16;
        let mut d01 = z16;
        let mut d02 = z16;
        let mut d03 = z16;
        let mut d10 = z16;
        let mut d11 = z16;
        let mut d12 = z16;
        let mut d13 = z16;
        #[unroll]
        for dv in 0..d_v4 {
            let qa = sm_q[q0 * d_stride + dv];
            let qb = sm_q[q1 * d_stride + dv];
            let kb0 = sm_kv[kc0 * d_stride + dv];
            let kb1 = sm_kv[(kc0 + 1usize) * d_stride + dv];
            let kb2 = sm_kv[(kc0 + 2usize) * d_stride + dv];
            let kb3 = sm_kv[(kc0 + 3usize) * d_stride + dv];
            d00 += qa * kb0;
            d01 += qa * kb1;
            d02 += qa * kb2;
            d03 += qa * kb3;
            d10 += qb * kb0;
            d11 += qb * kb1;
            d12 += qb * kb2;
            d13 += qb * kb3;
            if (dv + 1usize) % 8usize == 0usize {
                s00 += Vector::<f32, Const<4>>::cast_from(d00);
                s01 += Vector::<f32, Const<4>>::cast_from(d01);
                s02 += Vector::<f32, Const<4>>::cast_from(d02);
                s03 += Vector::<f32, Const<4>>::cast_from(d03);
                s10 += Vector::<f32, Const<4>>::cast_from(d10);
                s11 += Vector::<f32, Const<4>>::cast_from(d11);
                s12 += Vector::<f32, Const<4>>::cast_from(d12);
                s13 += Vector::<f32, Const<4>>::cast_from(d13);
                d00 = z16;
                d01 = z16;
                d02 = z16;
                d03 = z16;
                d10 = z16;
                d11 = z16;
                d12 = z16;
                d13 = z16;
            }
        }
        sm_s[q0 * 33usize + kc0] = ((s00.extract(0usize) + s00.extract(1usize))
            + (s00.extract(2usize) + s00.extract(3usize)))
            * scale;
        sm_s[q0 * 33usize + kc0 + 1usize] = ((s01.extract(0usize) + s01.extract(1usize))
            + (s01.extract(2usize) + s01.extract(3usize)))
            * scale;
        sm_s[q0 * 33usize + kc0 + 2usize] = ((s02.extract(0usize) + s02.extract(1usize))
            + (s02.extract(2usize) + s02.extract(3usize)))
            * scale;
        sm_s[q0 * 33usize + kc0 + 3usize] = ((s03.extract(0usize) + s03.extract(1usize))
            + (s03.extract(2usize) + s03.extract(3usize)))
            * scale;
        sm_s[q1 * 33usize + kc0] = ((s10.extract(0usize) + s10.extract(1usize))
            + (s10.extract(2usize) + s10.extract(3usize)))
            * scale;
        sm_s[q1 * 33usize + kc0 + 1usize] = ((s11.extract(0usize) + s11.extract(1usize))
            + (s11.extract(2usize) + s11.extract(3usize)))
            * scale;
        sm_s[q1 * 33usize + kc0 + 2usize] = ((s12.extract(0usize) + s12.extract(1usize))
            + (s12.extract(2usize) + s12.extract(3usize)))
            * scale;
        sm_s[q1 * 33usize + kc0 + 3usize] = ((s13.extract(0usize) + s13.extract(1usize))
            + (s13.extract(2usize) + s13.extract(3usize)))
            * scale;
        sync_cube();

        // Online softmax in-place in `sm_s` + load V tile into `sm_kv`.
        let valid_k = if k0 + 32usize <= k_end {
            32usize
        } else {
            k_end - k0
        };
        if tid < 32usize {
            let row_b = tid * 33usize;
            let mut m_t = scale * 0.0f32 - 3.4028235e38f32;
            let mut kk = 0usize;
            while kk < valid_k {
                let sv = sm_s[row_b + kk];
                if sv > m_t {
                    m_t = sv;
                }
                kk += 1usize;
            }
            let m_old = sm_m[tid];
            let m_new = if m_t > m_old { m_t } else { m_old };
            let alpha = if m_new > m_old {
                (m_old - m_new).exp()
            } else {
                1.0f32
            };
            let mut l_tile = 0.0f32;
            kk = 0usize;
            while kk < valid_k {
                let p = (sm_s[row_b + kk] - m_new).exp();
                l_tile += p;
                sm_s[row_b + kk] = p;
                kk += 1usize;
            }
            while kk < 32usize {
                sm_s[row_b + kk] = 0.0f32;
                kk += 1usize;
            }
            sm_m[tid] = m_new;
            sm_l[tid] = sm_l[tid] * alpha + l_tile;
            sm_alpha[tid] = alpha;
        }
        let mut vi = tid;
        while vi < q_tot {
            let kr = vi / d_v4;
            let dv = vi % d_v4;
            let gk = k0 + kr;
            sm_kv[kr * d_stride + dv] = if gk < k_end {
                clamp_f16_vec4(v[gk * kv_stride + kvh * d_v4 + dv])
            } else {
                z16
            };
            vi += 128usize;
        }
        sync_cube();

        let a0 = Vector::<f32, Const<4>>::new(sm_alpha[q0]);
        let a1 = Vector::<f32, Const<4>>::new(sm_alpha[q1]);
        o00 = o00 * a0;
        o01 = o01 * a0;
        o02 = o02 * a0;
        o03 = o03 * a0;
        o10 = o10 * a1;
        o11 = o11 * a1;
        o12 = o12 * a1;
        o13 = o13 * a1;

        let c0 = tx;
        let c1 = tx + 8usize;
        let c2 = tx + 16usize;
        let c3 = tx + 24usize;
        let mut p00 = z16;
        let mut p01 = z16;
        let mut p02 = z16;
        let mut p03 = z16;
        let mut p10 = z16;
        let mut p11 = z16;
        let mut p12 = z16;
        let mut p13 = z16;
        #[unroll]
        for p in 0..16usize {
            let w0 = Vector::<f16, Const<4>>::new(f16::cast_from(sm_s[q0 * 33usize + p]));
            let w1 = Vector::<f16, Const<4>>::new(f16::cast_from(sm_s[q1 * 33usize + p]));
            let vb = p * d_stride;
            let v0 = sm_kv[vb + c0];
            let v1 = sm_kv[vb + c1];
            p00 += w0 * v0;
            p01 += w0 * v1;
            p10 += w1 * v0;
            p11 += w1 * v1;
            if d_v4 > 16usize {
                let v2 = sm_kv[vb + c2];
                p02 += w0 * v2;
                p12 += w1 * v2;
            }
            if d_v4 > 24usize {
                let v3 = sm_kv[vb + c3];
                p03 += w0 * v3;
                p13 += w1 * v3;
            }
        }
        o00 += Vector::<f32, Const<4>>::cast_from(p00);
        o01 += Vector::<f32, Const<4>>::cast_from(p01);
        o10 += Vector::<f32, Const<4>>::cast_from(p10);
        o11 += Vector::<f32, Const<4>>::cast_from(p11);
        if d_v4 > 16usize {
            o02 += Vector::<f32, Const<4>>::cast_from(p02);
            o12 += Vector::<f32, Const<4>>::cast_from(p12);
        }
        if d_v4 > 24usize {
            o03 += Vector::<f32, Const<4>>::cast_from(p03);
            o13 += Vector::<f32, Const<4>>::cast_from(p13);
        }
        p00 = z16;
        p01 = z16;
        p02 = z16;
        p03 = z16;
        p10 = z16;
        p11 = z16;
        p12 = z16;
        p13 = z16;
        #[unroll]
        for p in 16..32usize {
            let w0 = Vector::<f16, Const<4>>::new(f16::cast_from(sm_s[q0 * 33usize + p]));
            let w1 = Vector::<f16, Const<4>>::new(f16::cast_from(sm_s[q1 * 33usize + p]));
            let vb = p * d_stride;
            let v0 = sm_kv[vb + c0];
            let v1 = sm_kv[vb + c1];
            p00 += w0 * v0;
            p01 += w0 * v1;
            p10 += w1 * v0;
            p11 += w1 * v1;
            if d_v4 > 16usize {
                let v2 = sm_kv[vb + c2];
                p02 += w0 * v2;
                p12 += w1 * v2;
            }
            if d_v4 > 24usize {
                let v3 = sm_kv[vb + c3];
                p03 += w0 * v3;
                p13 += w1 * v3;
            }
        }
        o00 += Vector::<f32, Const<4>>::cast_from(p00);
        o01 += Vector::<f32, Const<4>>::cast_from(p01);
        o10 += Vector::<f32, Const<4>>::cast_from(p10);
        o11 += Vector::<f32, Const<4>>::cast_from(p11);
        if d_v4 > 16usize {
            o02 += Vector::<f32, Const<4>>::cast_from(p02);
            o12 += Vector::<f32, Const<4>>::cast_from(p12);
        }
        if d_v4 > 24usize {
            o03 += Vector::<f32, Const<4>>::cast_from(p03);
            o13 += Vector::<f32, Const<4>>::cast_from(p13);
        }
        sync_cube();
        kt += 1usize;
    }

    let q0 = ty * 2usize;
    let q1 = q0 + 1usize;
    let gq0 = base_q + q0;
    let gq1 = base_q + q1;
    let c0 = tx;
    let c1 = tx + 8usize;
    let c2 = tx + 16usize;
    let c3 = tx + 24usize;
    if gq0 < q_u {
        let l0 = sm_l[q0];
        let inv0 = Vector::<f32, Const<4>>::new(if l0 > 0.0f32 { 1.0f32 / l0 } else { 0.0f32 });
        let ob = gq0 * q_stride + hi * d_v4;
        out[ob + c0] = o00 * inv0;
        out[ob + c1] = o01 * inv0;
        if d_v4 > 16usize {
            out[ob + c2] = o02 * inv0;
        }
        if d_v4 > 24usize {
            out[ob + c3] = o03 * inv0;
        }
    }
    if gq1 < q_u {
        let l1 = sm_l[q1];
        let inv1 = Vector::<f32, Const<4>>::new(if l1 > 0.0f32 { 1.0f32 / l1 } else { 0.0f32 });
        let ob = gq1 * q_stride + hi * d_v4;
        out[ob + c0] = o10 * inv1;
        out[ob + c1] = o11 * inv1;
        if d_v4 > 16usize {
            out[ob + c2] = o12 * inv1;
        }
        if d_v4 > 24usize {
            out[ob + c3] = o13 * inv1;
        }
    }
}

/// Converts clamped `f32` buffer to `f16` (used for 2x-smaller decoder FP16 cross-KV cache).
#[cube(launch_unchecked)]
pub fn f32_to_f16_dev_kernel(src: &[f32], dst: &mut [f16], n: u32) {
    let idx = ABSOLUTE_POS;
    if idx < n as usize {
        let v = src[idx];
        let clamped = if v > 65504.0f32 {
            65504.0f32
        } else if v < -65504.0f32 {
            -65504.0f32
        } else {
            v
        };
        dst[idx] = f16::cast_from(clamped);
    }
}

/// Split-KV Flash-Decode stage 1 reading FP16 K/V cache (2x less DRAM bandwidth per decode step).
#[cube(launch_unchecked)]
pub fn flash_decode_split_f16kv_plane_kernel(
    q: &[f32],
    k: &[f16],
    v: &[f16],
    part_o: &mut [f32],
    part_m: &mut [f32],
    part_l: &mut [f32],
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    valid_kv: u32,
    n_splits: u32,
    scale: f32,
    #[comptime] plane_size: u32,
    #[comptime] use_four_regs: bool,
) {
    let hi = CUBE_POS_X as usize;
    let si = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let hd = head_dim as usize;
    let ns = n_splits as usize;
    let kvh = hi / (nh / nkv);

    let chunk = valid_kv.div_ceil(n_splits);
    let k_start = (si as u32) * chunk;
    let k_end_raw = k_start + chunk;
    let k_end = if k_end_raw < valid_kv {
        k_end_raw
    } else {
        valid_kv
    };

    let d0 = lane;
    let d1 = lane + plane_size;
    let d2 = lane + 2u32 * plane_size;
    let d3 = lane + 3u32 * plane_size;
    let q_base = hi * hd;
    let q0 = if d0 < head_dim {
        q[q_base + d0 as usize]
    } else {
        0.0f32
    };
    let q1 = if d1 < head_dim {
        q[q_base + d1 as usize]
    } else {
        0.0f32
    };
    let q2 = if use_four_regs && d2 < head_dim {
        q[q_base + d2 as usize]
    } else {
        0.0f32
    };
    let q3 = if use_four_regs && d3 < head_dim {
        q[q_base + d3 as usize]
    } else {
        0.0f32
    };

    let mut o0 = 0.0f32;
    let mut o1 = 0.0f32;
    let mut o2 = 0.0f32;
    let mut o3 = 0.0f32;
    let mut m = scale * 0.0f32 - 3.4028235e38f32;
    let mut l = 0.0f32;
    let stride_kv = nkv * hd;
    let mut ki = k_start;

    while ki + 4u32 <= k_end {
        let kb0 = (ki as usize * nkv + kvh) * hd;
        let kb1 = kb0 + stride_kv;
        let kb2 = kb1 + stride_kv;
        let kb3 = kb2 + stride_kv;
        let mut da = 0.0f32;
        let mut db = 0.0f32;
        let mut dc = 0.0f32;
        let mut dd = 0.0f32;
        if d0 < head_dim {
            let du = d0 as usize;
            da += q0 * f32::cast_from(k[kb0 + du]);
            db += q0 * f32::cast_from(k[kb1 + du]);
            dc += q0 * f32::cast_from(k[kb2 + du]);
            dd += q0 * f32::cast_from(k[kb3 + du]);
        }
        if d1 < head_dim {
            let du = d1 as usize;
            da += q1 * f32::cast_from(k[kb0 + du]);
            db += q1 * f32::cast_from(k[kb1 + du]);
            dc += q1 * f32::cast_from(k[kb2 + du]);
            dd += q1 * f32::cast_from(k[kb3 + du]);
        }
        if use_four_regs {
            if d2 < head_dim {
                let du = d2 as usize;
                da += q2 * f32::cast_from(k[kb0 + du]);
                db += q2 * f32::cast_from(k[kb1 + du]);
                dc += q2 * f32::cast_from(k[kb2 + du]);
                dd += q2 * f32::cast_from(k[kb3 + du]);
            }
            if d3 < head_dim {
                let du = d3 as usize;
                da += q3 * f32::cast_from(k[kb0 + du]);
                db += q3 * f32::cast_from(k[kb1 + du]);
                dc += q3 * f32::cast_from(k[kb2 + du]);
                dd += q3 * f32::cast_from(k[kb3 + du]);
            }
        }
        let s0 = plane_sum(da) * scale;
        let s1 = plane_sum(db) * scale;
        let s2 = plane_sum(dc) * scale;
        let s3 = plane_sum(dd) * scale;
        let m01 = if s0 > s1 { s0 } else { s1 };
        let m23 = if s2 > s3 { s2 } else { s3 };
        let mt = if m01 > m23 { m01 } else { m23 };
        let mn = if mt > m { mt } else { m };
        let alpha = if mn > m { (m - mn).exp() } else { 1.0f32 };
        let p0 = if s0 == mn { 1.0f32 } else { (s0 - mn).exp() };
        let p1 = if s1 == mn { 1.0f32 } else { (s1 - mn).exp() };
        let p2 = if s2 == mn { 1.0f32 } else { (s2 - mn).exp() };
        let p3 = if s3 == mn { 1.0f32 } else { (s3 - mn).exp() };
        m = mn;
        l = l * alpha + ((p0 + p1) + (p2 + p3));
        if d0 < head_dim {
            let du = d0 as usize;
            o0 = o0 * alpha
                + ((p0 * f32::cast_from(v[kb0 + du]) + p1 * f32::cast_from(v[kb1 + du]))
                    + (p2 * f32::cast_from(v[kb2 + du]) + p3 * f32::cast_from(v[kb3 + du])));
        }
        if d1 < head_dim {
            let du = d1 as usize;
            o1 = o1 * alpha
                + ((p0 * f32::cast_from(v[kb0 + du]) + p1 * f32::cast_from(v[kb1 + du]))
                    + (p2 * f32::cast_from(v[kb2 + du]) + p3 * f32::cast_from(v[kb3 + du])));
        }
        if use_four_regs {
            if d2 < head_dim {
                let du = d2 as usize;
                o2 = o2 * alpha
                    + ((p0 * f32::cast_from(v[kb0 + du]) + p1 * f32::cast_from(v[kb1 + du]))
                        + (p2 * f32::cast_from(v[kb2 + du]) + p3 * f32::cast_from(v[kb3 + du])));
            }
            if d3 < head_dim {
                let du = d3 as usize;
                o3 = o3 * alpha
                    + ((p0 * f32::cast_from(v[kb0 + du]) + p1 * f32::cast_from(v[kb1 + du]))
                        + (p2 * f32::cast_from(v[kb2 + du]) + p3 * f32::cast_from(v[kb3 + du])));
            }
        }
        ki += 4u32;
    }
    while ki < k_end {
        let kb = (ki as usize * nkv + kvh) * hd;
        let mut dp = 0.0f32;
        if d0 < head_dim {
            dp += q0 * f32::cast_from(k[kb + d0 as usize]);
        }
        if d1 < head_dim {
            dp += q1 * f32::cast_from(k[kb + d1 as usize]);
        }
        if use_four_regs {
            if d2 < head_dim {
                dp += q2 * f32::cast_from(k[kb + d2 as usize]);
            }
            if d3 < head_dim {
                dp += q3 * f32::cast_from(k[kb + d3 as usize]);
            }
        }
        let s = plane_sum(dp) * scale;
        let alpha = if s > m { (m - s).exp() } else { 1.0f32 };
        let pw = if s > m { 1.0f32 } else { (s - m).exp() };
        if s > m {
            l = l * alpha + 1.0f32;
            m = s;
        } else {
            l += pw;
        }
        if d0 < head_dim {
            o0 = o0 * alpha + pw * f32::cast_from(v[kb + d0 as usize]);
        }
        if d1 < head_dim {
            o1 = o1 * alpha + pw * f32::cast_from(v[kb + d1 as usize]);
        }
        if use_four_regs {
            if d2 < head_dim {
                o2 = o2 * alpha + pw * f32::cast_from(v[kb + d2 as usize]);
            }
            if d3 < head_dim {
                o3 = o3 * alpha + pw * f32::cast_from(v[kb + d3 as usize]);
            }
        }
        ki += 1u32;
    }

    let po_base = (hi * ns + si) * hd;
    if d0 < head_dim {
        part_o[po_base + d0 as usize] = o0;
    }
    if d1 < head_dim {
        part_o[po_base + d1 as usize] = o1;
    }
    if use_four_regs {
        if d2 < head_dim {
            part_o[po_base + d2 as usize] = o2;
        }
        if d3 < head_dim {
            part_o[po_base + d3 as usize] = o3;
        }
    }
    if lane == 0u32 {
        part_m[hi * ns + si] = m;
        part_l[hi * ns + si] = l;
    }
}

/// Plane-native online-softmax GQA FlashAttention reading FP16 K/V (used for prefill/short cross-KV).
#[cube(launch_unchecked)]
pub fn flash_attention_gqa_f16kv_plane_kernel(
    q: &[f32],
    k: &[f16],
    v: &[f16],
    out: &mut [f32],
    q_len: u32,
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    valid_kv: u32,
    scale: f32,
    #[comptime] plane_size: u32,
    #[comptime] use_four_regs: bool,
) {
    let qh_idx = CUBE_POS_X as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let hd = head_dim as usize;
    let total_qh = (q_len * n_heads) as usize;
    if qh_idx < total_qh {
        let qi = qh_idx / nh;
        let hi = qh_idx % nh;
        let kvh = hi / (nh / nkv);
        let lane = UNIT_POS_X;
        let k_end = if kv_len < valid_kv { kv_len } else { valid_kv };
        let q_base = (qi * nh + hi) * hd;
        let d0 = lane;
        let d1 = lane + plane_size;
        let d2 = lane + 2u32 * plane_size;
        let d3 = lane + 3u32 * plane_size;
        let q0 = if d0 < head_dim {
            q[q_base + d0 as usize]
        } else {
            0.0f32
        };
        let q1 = if d1 < head_dim {
            q[q_base + d1 as usize]
        } else {
            0.0f32
        };
        let q2 = if use_four_regs && d2 < head_dim {
            q[q_base + d2 as usize]
        } else {
            0.0f32
        };
        let q3 = if use_four_regs && d3 < head_dim {
            q[q_base + d3 as usize]
        } else {
            0.0f32
        };

        let mut o0 = 0.0f32;
        let mut o1 = 0.0f32;
        let mut o2 = 0.0f32;
        let mut o3 = 0.0f32;
        let mut m = scale * 0.0f32 - 3.4028235e38f32;
        let mut l = 0.0f32;
        let mut ki = 0u32;
        while ki < k_end {
            let kb = (ki as usize * nkv + kvh) * hd;
            let mut dp = 0.0f32;
            if d0 < head_dim {
                dp += q0 * f32::cast_from(k[kb + d0 as usize]);
            }
            if d1 < head_dim {
                dp += q1 * f32::cast_from(k[kb + d1 as usize]);
            }
            if use_four_regs {
                if d2 < head_dim {
                    dp += q2 * f32::cast_from(k[kb + d2 as usize]);
                }
                if d3 < head_dim {
                    dp += q3 * f32::cast_from(k[kb + d3 as usize]);
                }
            }
            let s = plane_sum(dp) * scale;
            let alpha = if s > m { (m - s).exp() } else { 1.0f32 };
            let pw = if s > m { 1.0f32 } else { (s - m).exp() };
            if s > m {
                l = l * alpha + 1.0f32;
                m = s;
            } else {
                l += pw;
            }
            if d0 < head_dim {
                o0 = o0 * alpha + pw * f32::cast_from(v[kb + d0 as usize]);
            }
            if d1 < head_dim {
                o1 = o1 * alpha + pw * f32::cast_from(v[kb + d1 as usize]);
            }
            if use_four_regs {
                if d2 < head_dim {
                    o2 = o2 * alpha + pw * f32::cast_from(v[kb + d2 as usize]);
                }
                if d3 < head_dim {
                    o3 = o3 * alpha + pw * f32::cast_from(v[kb + d3 as usize]);
                }
            }
            ki += 1u32;
        }
        let inv_l = if l > 0.0f32 { 1.0f32 / l } else { 0.0f32 };
        if d0 < head_dim {
            out[q_base + d0 as usize] = o0 * inv_l;
        }
        if d1 < head_dim {
            out[q_base + d1 as usize] = o1 * inv_l;
        }
        if use_four_regs {
            if d2 < head_dim {
                out[q_base + d2 as usize] = o2 * inv_l;
            }
            if d3 < head_dim {
                out[q_base + d3 as usize] = o3 * inv_l;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Row-major Q4_0 Decoder Kernels (GEMV / Fused SwiGLU / Embed / Fallback GEMM)
//    + Fast Small-M (2 <= rows <= 16) Q8_0 & Q4_0 Plane GEMMs
//    + Multi-Row Argmax for GPU Speculative Verification
// ---------------------------------------------------------------------------

#[cube]
fn dot_q4_u32_x2_unsigned(word: u32, xa: Vector<f32, Const<4>>, xb: Vector<f32, Const<4>>) -> f32 {
    let a = ((word & 0x0Fu32) as f32) * xa.extract(0usize)
        + (((word >> 4u32) & 0x0Fu32) as f32) * xa.extract(1usize)
        + (((word >> 8u32) & 0x0Fu32) as f32) * xa.extract(2usize)
        + (((word >> 12u32) & 0x0Fu32) as f32) * xa.extract(3usize);
    let b = (((word >> 16u32) & 0x0Fu32) as f32) * xb.extract(0usize)
        + (((word >> 20u32) & 0x0Fu32) as f32) * xb.extract(1usize)
        + (((word >> 24u32) & 0x0Fu32) as f32) * xb.extract(2usize)
        + (((word >> 28u32) & 0x0Fu32) as f32) * xb.extract(3usize);
    a + b
}

#[cube]
fn unpack_q4_lo4_scaled(word: u32, sc: f32) -> Vector<f32, Const<4>> {
    let mut v = Vector::<f32, Const<4>>::empty();
    v.insert(0usize, (((word & 0x0Fu32) as i32 - 8i32) as f32) * sc);
    v.insert(
        1usize,
        ((((word >> 4u32) & 0x0Fu32) as i32 - 8i32) as f32) * sc,
    );
    v.insert(
        2usize,
        ((((word >> 8u32) & 0x0Fu32) as i32 - 8i32) as f32) * sc,
    );
    v.insert(
        3usize,
        ((((word >> 12u32) & 0x0Fu32) as i32 - 8i32) as f32) * sc,
    );
    v
}

#[cube]
fn unpack_q4_hi4_scaled(word: u32, sc: f32) -> Vector<f32, Const<4>> {
    let mut v = Vector::<f32, Const<4>>::empty();
    v.insert(
        0usize,
        ((((word >> 16u32) & 0x0Fu32) as i32 - 8i32) as f32) * sc,
    );
    v.insert(
        1usize,
        ((((word >> 20u32) & 0x0Fu32) as i32 - 8i32) as f32) * sc,
    );
    v.insert(
        2usize,
        ((((word >> 24u32) & 0x0Fu32) as i32 - 8i32) as f32) * sc,
    );
    v.insert(
        3usize,
        ((((word >> 28u32) & 0x0Fu32) as i32 - 8i32) as f32) * sc,
    );
    v
}

#[cube]
fn dot_vec4_f32(a: Vector<f32, Const<4>>, b: Vector<f32, Const<4>>) -> f32 {
    let p = a * b;
    (p.extract(0usize) + p.extract(1usize)) + (p.extract(2usize) + p.extract(3usize))
}

/// 1-plane 4-row `Q4_0` GEMV (`CubeDim::new_1d(plane_size)`, <= 128 threads/cube).
/// Uses 64-bit `Vector<u32, Const<2>>` loads (16 consecutive nibbles/lane -> all 64
/// lanes stay active at `K = 1024`) and factors `-8 * sum(x)` out of all 4 rows.
#[cube(launch_unchecked)]
pub fn gemv_q4_0_4row_plane_kernel(
    x: &[Vector<f32, Const<4>>],
    w_scales: &[f32],
    w_qs: &[Vector<u32, Const<2>>],
    bias: &[f32],
    out: &mut [f32],
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    #[comptime] plane_size: u32,
) {
    let lane = UNIT_POS_X;
    let n_u = n_dim as usize;
    let base_col = CUBE_POS_X as usize * 4usize;
    let c0 = if base_col < n_u {
        base_col
    } else {
        n_u - 1usize
    };
    let c1 = if base_col + 1usize < n_u {
        base_col + 1usize
    } else {
        n_u - 1usize
    };
    let c2 = if base_col + 2usize < n_u {
        base_col + 2usize
    } else {
        n_u - 1usize
    };
    let c3 = if base_col + 3usize < n_u {
        base_col + 3usize
    } else {
        n_u - 1usize
    };

    let k_s16 = k_dim / 16u32;
    let ks_stride = k_s16 as usize;
    let bpr = (k_dim / 32u32) as usize;
    let qb0 = c0 * ks_stride;
    let qb1 = c1 * ks_stride;
    let qb2 = c2 * ks_stride;
    let qb3 = c3 * ks_stride;
    let sb0 = c0 * bpr;
    let sb1 = c1 * bpr;
    let sb2 = c2 * bpr;
    let sb3 = c3 * bpr;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let mut ks = lane;
    while ks < k_s16 {
        let ksu = ks as usize;
        let sb_off = ksu / 2usize;
        let k4 = ksu * 4usize;
        let xa = x[k4];
        let xb = x[k4 + 1usize];
        let xc = x[k4 + 2usize];
        let xd = x[k4 + 3usize];
        let xs_v = (xa + xb) + (xc + xd);
        let x_sum8 = 8.0f32
            * ((xs_v.extract(0usize) + xs_v.extract(1usize))
                + (xs_v.extract(2usize) + xs_v.extract(3usize)));

        let v0 = w_qs[qb0 + ksu];
        let v1 = w_qs[qb1 + ksu];
        let v2 = w_qs[qb2 + ksu];
        let v3 = w_qs[qb3 + ksu];
        let s0 = w_scales[sb0 + sb_off];
        let s1 = w_scales[sb1 + sb_off];
        let s2 = w_scales[sb2 + sb_off];
        let s3 = w_scales[sb3 + sb_off];

        let d0 = dot_q4_u32_x2_unsigned(v0.extract(0usize), xa, xb)
            + dot_q4_u32_x2_unsigned(v0.extract(1usize), xc, xd)
            - x_sum8;
        let d1 = dot_q4_u32_x2_unsigned(v1.extract(0usize), xa, xb)
            + dot_q4_u32_x2_unsigned(v1.extract(1usize), xc, xd)
            - x_sum8;
        let d2 = dot_q4_u32_x2_unsigned(v2.extract(0usize), xa, xb)
            + dot_q4_u32_x2_unsigned(v2.extract(1usize), xc, xd)
            - x_sum8;
        let d3 = dot_q4_u32_x2_unsigned(v3.extract(0usize), xa, xb)
            + dot_q4_u32_x2_unsigned(v3.extract(1usize), xc, xd)
            - x_sum8;

        acc0 += s0 * d0;
        acc1 += s1 * d1;
        acc2 += s2 * d2;
        acc3 += s3 * d3;
        ks += plane_size;
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);

    if lane == 0u32 {
        #[unroll]
        for i in 0..4usize {
            let col = base_col + i;
            if col < n_u {
                let mut val = if i == 0usize {
                    r0
                } else if i == 1usize {
                    r1
                } else if i == 2usize {
                    r2
                } else {
                    r3
                };
                if has_bias != 0u32 {
                    val += bias[col];
                }
                if add_residual != 0u32 {
                    out[col] = out[col] + val;
                } else {
                    out[col] = val;
                }
            }
        }
    }
}

/// Fused 1-plane 2-row `Q4_0` SwiGLU GEMV (`rows == 1`, `silu(x @ W_g^T) * (x @ W_u^T)`).
/// Shares `x` across both `gate` and `up` weights for 2 rows (4 weight streams per load).
#[cube(launch_unchecked)]
pub fn gemv_q4_0_vec2_swiglu_plane_kernel(
    x: &[Vector<f32, Const<4>>],
    g_scales: &[f32],
    g_qs: &[Vector<u32, Const<2>>],
    g_bias: &[f32],
    u_scales: &[f32],
    u_qs: &[Vector<u32, Const<2>>],
    u_bias: &[f32],
    out: &mut [f32],
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    #[comptime] plane_size: u32,
) {
    let lane = UNIT_POS_X;
    let n_u = n_dim as usize;
    let base_col = CUBE_POS_X as usize * 2usize;
    let c0 = if base_col < n_u {
        base_col
    } else {
        n_u - 1usize
    };
    let c1 = if base_col + 1usize < n_u {
        base_col + 1usize
    } else {
        n_u - 1usize
    };

    let k_s16 = k_dim / 16u32;
    let ks_stride = k_s16 as usize;
    let bpr = (k_dim / 32u32) as usize;
    let qb0 = c0 * ks_stride;
    let qb1 = c1 * ks_stride;
    let sb0 = c0 * bpr;
    let sb1 = c1 * bpr;

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;

    let mut ks = lane;
    while ks < k_s16 {
        let ksu = ks as usize;
        let sb_off = ksu / 2usize;
        let k4 = ksu * 4usize;
        let xa = x[k4];
        let xb = x[k4 + 1usize];
        let xc = x[k4 + 2usize];
        let xd = x[k4 + 3usize];
        let xs_v = (xa + xb) + (xc + xd);
        let x_sum8 = 8.0f32
            * ((xs_v.extract(0usize) + xs_v.extract(1usize))
                + (xs_v.extract(2usize) + xs_v.extract(3usize)));

        let vg0 = g_qs[qb0 + ksu];
        let vg1 = g_qs[qb1 + ksu];
        let vu0 = u_qs[qb0 + ksu];
        let vu1 = u_qs[qb1 + ksu];
        let sg0 = g_scales[sb0 + sb_off];
        let sg1 = g_scales[sb1 + sb_off];
        let su0 = u_scales[sb0 + sb_off];
        let su1 = u_scales[sb1 + sb_off];

        g0 += sg0
            * (dot_q4_u32_x2_unsigned(vg0.extract(0usize), xa, xb)
                + dot_q4_u32_x2_unsigned(vg0.extract(1usize), xc, xd)
                - x_sum8);
        g1 += sg1
            * (dot_q4_u32_x2_unsigned(vg1.extract(0usize), xa, xb)
                + dot_q4_u32_x2_unsigned(vg1.extract(1usize), xc, xd)
                - x_sum8);
        u0 += su0
            * (dot_q4_u32_x2_unsigned(vu0.extract(0usize), xa, xb)
                + dot_q4_u32_x2_unsigned(vu0.extract(1usize), xc, xd)
                - x_sum8);
        u1 += su1
            * (dot_q4_u32_x2_unsigned(vu1.extract(0usize), xa, xb)
                + dot_q4_u32_x2_unsigned(vu1.extract(1usize), xc, xd)
                - x_sum8);
        ks += plane_size;
    }

    let rg0 = plane_sum(g0);
    let rg1 = plane_sum(g1);
    let ru0 = plane_sum(u0);
    let ru1 = plane_sum(u1);

    if lane == 0u32 {
        #[unroll]
        for i in 0..2usize {
            let col = base_col + i;
            if col < n_u {
                let mut gv = if i == 0usize { rg0 } else { rg1 };
                let mut uv = if i == 0usize { ru0 } else { ru1 };
                if has_bias != 0u32 {
                    gv += g_bias[col];
                    uv += u_bias[col];
                }
                let sig = if gv < -88.0f32 {
                    0.0f32
                } else {
                    1.0f32 / (1.0f32 + (-gv).exp())
                };
                out[col] = gv * sig * uv;
            }
        }
    }
}

/// Shared-memory `PackedQ4_0` GEMV fallback for GPUs without a fixed subgroup size.
#[cube(launch_unchecked)]
pub fn gemv_q4_0_smem_kernel(
    x: &[f32],
    w_scales: &[f32],
    w_qs: &[u32],
    bias: &[f32],
    out: &mut [f32],
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
) {
    let local_row = UNIT_POS_Y as usize;
    let lane = UNIT_POS_X;
    let col = CUBE_POS_X as usize * 4usize + local_row;
    let mut acc = 0.0f32;
    if col < n_dim as usize {
        let k_octs = k_dim / 8u32;
        let bpr = (k_dim / 32u32) as usize;
        let q_base = col * (k_octs as usize);
        let s_base = col * bpr;
        let mut ko = lane;
        while ko < k_octs {
            let kou = ko as usize;
            let word = w_qs[q_base + kou];
            let sc = w_scales[s_base + kou / 4usize];
            let k0 = kou * 8usize;
            let mut d = 0.0f32;
            #[unroll]
            for j in 0..8usize {
                let sh = (j as u32) * 4u32;
                let q = (((word >> sh) & 0x0Fu32) as i32 - 8i32) as f32;
                d += q * x[k0 + j];
            }
            acc += sc * d;
            ko += 64u32;
        }
    }
    let mut sm: Shared<[f32]> = Shared::new_slice(256usize);
    let idx = local_row * 64usize + lane as usize;
    sm[idx] = acc;
    sync_cube();
    let mut stride = 32usize;
    while stride > 0usize {
        if (lane as usize) < stride {
            sm[idx] = sm[idx] + sm[idx + stride];
        }
        sync_cube();
        stride = stride / 2usize;
    }
    if lane == 0u32 && col < n_dim as usize {
        let mut val = sm[local_row * 64usize];
        if has_bias != 0u32 {
            val += bias[col];
        }
        if add_residual != 0u32 {
            out[col] = out[col] + val;
        } else {
            out[col] = val;
        }
    }
}

/// General 32×64 register-tiled `PackedQ4_0` row-major GEMM fallback (`rows > 16` or variable subgroup).
#[cube(launch_unchecked)]
pub fn gemm_q4_0_reg32x64_kernel(
    x: &[f32],
    w_scales: &[f32],
    w_qs: &[u32],
    bias: &[f32],
    out: &mut [f32],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    res_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize; // 0..8
    let tx = tid % 16usize; // 0..16
    let base_m = CUBE_POS_Y as usize * 32usize;
    let base_n = CUBE_POS_X as usize * 64usize;
    let m_u = rows as usize;
    let k_u = k_dim as usize;
    let n_u = n_dim as usize;
    let bpr = k_u / 32usize;
    let k_octs = k_u / 8usize;

    let mut sm_x: Shared<[f32]> = Shared::new_slice(16usize * 33usize);
    let mut sm_w: Shared<[f32]> = Shared::new_slice(16usize * 65usize);

    let mut c00 = 0.0f32;
    let mut c01 = 0.0f32;
    let mut c02 = 0.0f32;
    let mut c03 = 0.0f32;
    let mut c10 = 0.0f32;
    let mut c11 = 0.0f32;
    let mut c12 = 0.0f32;
    let mut c13 = 0.0f32;
    let mut c20 = 0.0f32;
    let mut c21 = 0.0f32;
    let mut c22 = 0.0f32;
    let mut c23 = 0.0f32;
    let mut c30 = 0.0f32;
    let mut c31 = 0.0f32;
    let mut c32 = 0.0f32;
    let mut c33 = 0.0f32;

    let num_kt = k_dim / 16u32;
    let mut kt = 0u32;
    while kt < num_kt {
        let k0 = (kt * 16u32) as usize;
        // 128 threads load 32×16 X = 512 elems (4/thread)
        #[unroll]
        for s in 0..4usize {
            let elem = tid + s * 128usize;
            let lr = elem / 16usize;
            let lk = elem % 16usize;
            let gr = base_m + lr;
            sm_x[lk * 33usize + lr] = if gr < m_u {
                x[gr * k_u + k0 + lk]
            } else {
                0.0f32
            };
        }
        // 128 threads load 64×16 W = 128 octets (1 u32 = 8 nibbles per thread!)
        let wn = tid / 2usize; // 0..64
        let wk_half = tid % 2usize; // 0..2 (each 8 k-values)
        let gn = base_n + wn;
        if gn < n_u {
            let blk = k0 / 32usize;
            let sc = w_scales[gn * bpr + blk];
            let word = w_qs[gn * k_octs + (k0 / 8usize) + wk_half];
            let lk_base = wk_half * 8usize;
            #[unroll]
            for j in 0..8usize {
                let sh = (j as u32) * 4u32;
                let q = (((word >> sh) & 0x0Fu32) as i32 - 8i32) as f32;
                sm_w[(lk_base + j) * 65usize + wn] = q * sc;
            }
        } else {
            let lk_base = wk_half * 8usize;
            #[unroll]
            for j in 0..8usize {
                sm_w[(lk_base + j) * 65usize + wn] = 0.0f32;
            }
        }
        sync_cube();

        #[unroll]
        for p in 0..16usize {
            let xb = p * 33usize + ty * 4usize;
            let a0 = sm_x[xb];
            let a1 = sm_x[xb + 1usize];
            let a2 = sm_x[xb + 2usize];
            let a3 = sm_x[xb + 3usize];
            let wb = p * 65usize + tx * 4usize;
            let b0 = sm_w[wb];
            let b1 = sm_w[wb + 1usize];
            let b2 = sm_w[wb + 2usize];
            let b3 = sm_w[wb + 3usize];

            c00 += a0 * b0;
            c01 += a0 * b1;
            c02 += a0 * b2;
            c03 += a0 * b3;
            c10 += a1 * b0;
            c11 += a1 * b1;
            c12 += a1 * b2;
            c13 += a1 * b3;
            c20 += a2 * b0;
            c21 += a2 * b1;
            c22 += a2 * b2;
            c23 += a2 * b3;
            c30 += a3 * b0;
            c31 += a3 * b1;
            c32 += a3 * b2;
            c33 += a3 * b3;
        }
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nc = base_n + tx * 4usize;
    let b0 = if has_bias != 0u32 && nc < n_u {
        bias[nc]
    } else {
        0.0f32
    };
    let b1 = if has_bias != 0u32 && nc + 1usize < n_u {
        bias[nc + 1usize]
    } else {
        0.0f32
    };
    let b2 = if has_bias != 0u32 && nc + 2usize < n_u {
        bias[nc + 2usize]
    } else {
        0.0f32
    };
    let b3 = if has_bias != 0u32 && nc + 3usize < n_u {
        bias[nc + 3usize]
    } else {
        0.0f32
    };

    #[unroll]
    for ri in 0..4usize {
        let r = mr + ri;
        if r < m_u {
            let v0 = if ri == 0usize {
                c00
            } else if ri == 1usize {
                c10
            } else if ri == 2usize {
                c20
            } else {
                c30
            } + b0;
            let v1 = if ri == 0usize {
                c01
            } else if ri == 1usize {
                c11
            } else if ri == 2usize {
                c21
            } else {
                c31
            } + b1;
            let v2 = if ri == 0usize {
                c02
            } else if ri == 1usize {
                c12
            } else if ri == 2usize {
                c22
            } else {
                c32
            } + b2;
            let v3 = if ri == 0usize {
                c03
            } else if ri == 1usize {
                c13
            } else if ri == 2usize {
                c23
            } else {
                c33
            } + b3;
            let ob = r * n_u + nc;
            if add_residual != 0u32 {
                if nc < n_u {
                    out[ob] = out[ob] + v0 * res_scale;
                }
                if nc + 1usize < n_u {
                    out[ob + 1usize] = out[ob + 1usize] + v1 * res_scale;
                }
                if nc + 2usize < n_u {
                    out[ob + 2usize] = out[ob + 2usize] + v2 * res_scale;
                }
                if nc + 3usize < n_u {
                    out[ob + 3usize] = out[ob + 3usize] + v3 * res_scale;
                }
            } else {
                if nc < n_u {
                    out[ob] = v0;
                }
                if nc + 1usize < n_u {
                    out[ob + 1usize] = v1;
                }
                if nc + 2usize < n_u {
                    out[ob + 2usize] = v2;
                }
                if nc + 3usize < n_u {
                    out[ob + 3usize] = v3;
                }
            }
        }
    }
}

/// GPU embedding table lookup for `PackedQ4_0` tied `dec.embed` (`w_qs: [V, H/8]`).
#[cube(launch_unchecked)]
pub fn embed_lookup_q4_0_dev_kernel(
    w_scales: &[f32],
    w_qs: &[u32],
    ids: &[u32],
    out: &mut [f32],
    total: u32,
    h_dim: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx < total as usize {
        let h_u = h_dim as usize;
        let row = idx / h_u;
        let d = idx % h_u;
        let tok = ids[row] as usize;
        let bpr = h_u / 32usize;
        let octs = h_u / 8usize;
        let sc = w_scales[tok * bpr + d / 32usize];
        let word = w_qs[tok * octs + d / 8usize];
        let sh = ((d % 8usize) as u32) * 4u32;
        let q = (((word >> sh) & 0x0Fu32) as i32 - 8i32) as f32;
        out[idx] = q * sc;
    }
}

/// Multi-row on-device argmax for batched GPU speculative verification.
///
/// Grid: `CubeCount::Static(rows, 1, 1)`, `CubeDim::new_1d(block_size)`.
/// Each cube reduces one row `[vocab]` with deterministic lowest-ID tie-breaking.
#[cube(launch_unchecked)]
pub fn argmax_rows_dev_kernel(
    logits: &[f32],
    out_ids: &mut [u32],
    out_vals: &mut [f32],
    vocab: u32,
    half_block: u32,
    init_neg_inf: f32,
    #[comptime] block_size: usize,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X;
    let tid_us = tid as usize;
    let base = row * (vocab as usize);
    let mut best_v = init_neg_inf;
    let mut best_i = vocab;
    let mut i = tid;
    while i < vocab {
        let v = logits[base + i as usize];
        if v > best_v || (v == best_v && i < best_i) {
            best_v = v;
            best_i = i;
        }
        i += block_size as u32;
    }
    let mut sm_v: Shared<[f32]> = Shared::new_slice(block_size);
    let mut sm_i: Shared<[u32]> = Shared::new_slice(block_size);
    sm_v[tid_us] = best_v;
    sm_i[tid_us] = best_i;
    sync_cube();

    let mut stride = half_block;
    while stride > 0u32 {
        if tid < stride {
            let v0 = sm_v[tid_us];
            let i0 = sm_i[tid_us];
            let v1 = sm_v[tid_us + stride as usize];
            let i1 = sm_i[tid_us + stride as usize];
            if v1 > v0 || (v1 == v0 && i1 < i0) {
                sm_v[tid_us] = v1;
                sm_i[tid_us] = i1;
            }
        }
        sync_cube();
        stride = stride / 2u32;
    }
    if tid == 0u32 {
        out_ids[row] = sm_i[0usize];
        out_vals[row] = sm_v[0usize];
    }
}

/// Coalesced 4-row × multi-plane `f32` small-batch `PackedQ4_0` GEMM (`1 <= rows <= 16`).
///
/// Uses `num_planes` (`1`, `2`, or `4`) planes of width `plane_size`, where each plane
/// owns 4 tokens (`m = plane_id * 4 + 0..4`) and all `num_planes` cooperatively load
/// 4 output weight rows **ONCE** with 100% coalesced `k`-contiguous 64-bit loads into
/// 3 KB LDS. Zero register spills, full `f32` parity with `gemv_q4_0_4row_plane_kernel`.
/// Grid: `CubeCount::Static(n_dim.div_ceil(4), 1, 1)`, `CubeDim::new_2d(plane_size, num_planes)`.
#[cube(launch_unchecked)]
pub fn gemm_q4_0_4row_mplane_kernel(
    x: &[Vector<f32, Const<4>>],
    w_scales: &[f32],
    w_qs: &[Vector<u32, Const<2>>],
    bias: &[f32],
    out: &mut [f32],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    res_scale: f32,
    #[comptime] plane_size: u32,
    #[comptime] num_planes: usize,
) {
    let lane = UNIT_POS_X;
    let lane_us = lane as usize;
    let plane_id = UNIT_POS_Y as usize;
    let ps_us = comptime!(plane_size as usize);
    let m_u = rows as usize;
    let n_u = n_dim as usize;
    let base_col = CUBE_POS_X as usize * 4usize;
    let c0 = if base_col < n_u {
        base_col
    } else {
        n_u - 1usize
    };
    let c1 = if base_col + 1usize < n_u {
        base_col + 1usize
    } else {
        n_u - 1usize
    };
    let c2 = if base_col + 2usize < n_u {
        base_col + 2usize
    } else {
        n_u - 1usize
    };
    let c3 = if base_col + 3usize < n_u {
        base_col + 3usize
    } else {
        n_u - 1usize
    };

    let k_s16 = k_dim / 16u32;
    let ks_stride = k_s16 as usize;
    let k_v4 = (k_dim / 4u32) as usize;
    let bpr = (k_dim / 32u32) as usize;
    let qb0 = c0 * ks_stride;
    let qb1 = c1 * ks_stride;
    let qb2 = c2 * ks_stride;
    let qb3 = c3 * ks_stride;
    let sb0 = c0 * bpr;
    let sb1 = c1 * bpr;
    let sb2 = c2 * bpr;
    let sb3 = c3 * bpr;

    let mut sm_w: Shared<[Vector<u32, Const<2>>]> = Shared::new_slice(comptime!(4usize * ps_us));
    let mut sm_s: Shared<[f32]> = Shared::new_slice(comptime!(4usize * ps_us));

    let m0 = plane_id * 4usize;
    let m1 = m0 + 1usize;
    let m2 = m0 + 2usize;
    let m3 = m0 + 3usize;

    let mut a00 = 0.0f32;
    let mut a01 = 0.0f32;
    let mut a02 = 0.0f32;
    let mut a03 = 0.0f32;
    let mut a10 = 0.0f32;
    let mut a11 = 0.0f32;
    let mut a12 = 0.0f32;
    let mut a13 = 0.0f32;
    let mut a20 = 0.0f32;
    let mut a21 = 0.0f32;
    let mut a22 = 0.0f32;
    let mut a23 = 0.0f32;
    let mut a30 = 0.0f32;
    let mut a31 = 0.0f32;
    let mut a32 = 0.0f32;
    let mut a33 = 0.0f32;

    let mut ks_base = 0u32;
    while ks_base < k_s16 {
        let ks = ks_base + lane;
        let in_k = ks < k_s16;
        let ksu = if in_k { ks as usize } else { 0usize };
        let sb_off = ksu / 2usize;

        if comptime!(num_planes == 4usize) {
            if in_k {
                let (qb, sb) = if plane_id == 0usize {
                    (qb0, sb0)
                } else if plane_id == 1usize {
                    (qb1, sb1)
                } else if plane_id == 2usize {
                    (qb2, sb2)
                } else {
                    (qb3, sb3)
                };
                sm_w[plane_id * ps_us + lane_us] = w_qs[qb + ksu];
                sm_s[plane_id * ps_us + lane_us] = w_scales[sb + sb_off];
            }
            sync_cube();
        } else if comptime!(num_planes == 2usize) {
            if in_k {
                if plane_id == 0usize {
                    sm_w[lane_us] = w_qs[qb0 + ksu];
                    sm_s[lane_us] = w_scales[sb0 + sb_off];
                    sm_w[ps_us + lane_us] = w_qs[qb1 + ksu];
                    sm_s[ps_us + lane_us] = w_scales[sb1 + sb_off];
                } else {
                    sm_w[2usize * ps_us + lane_us] = w_qs[qb2 + ksu];
                    sm_s[2usize * ps_us + lane_us] = w_scales[sb2 + sb_off];
                    sm_w[3usize * ps_us + lane_us] = w_qs[qb3 + ksu];
                    sm_s[3usize * ps_us + lane_us] = w_scales[sb3 + sb_off];
                }
            }
            sync_cube();
        }

        if in_k {
            let (v0, v1, v2, v3, s0, s1, s2, s3) = if comptime!(num_planes == 1usize) {
                (
                    w_qs[qb0 + ksu],
                    w_qs[qb1 + ksu],
                    w_qs[qb2 + ksu],
                    w_qs[qb3 + ksu],
                    w_scales[sb0 + sb_off],
                    w_scales[sb1 + sb_off],
                    w_scales[sb2 + sb_off],
                    w_scales[sb3 + sb_off],
                )
            } else {
                (
                    sm_w[lane_us],
                    sm_w[ps_us + lane_us],
                    sm_w[2usize * ps_us + lane_us],
                    sm_w[3usize * ps_us + lane_us],
                    sm_s[lane_us],
                    sm_s[ps_us + lane_us],
                    sm_s[2usize * ps_us + lane_us],
                    sm_s[3usize * ps_us + lane_us],
                )
            };
            let v0a = v0.extract(0usize);
            let v0b = v0.extract(1usize);
            let v1a = v1.extract(0usize);
            let v1b = v1.extract(1usize);
            let v2a = v2.extract(0usize);
            let v2b = v2.extract(1usize);
            let v3a = v3.extract(0usize);
            let v3b = v3.extract(1usize);
            let k4 = ksu * 4usize;

            if m0 < m_u {
                let xb = m0 * k_v4 + k4;
                let xa = x[xb];
                let x1 = x[xb + 1usize];
                let x2 = x[xb + 2usize];
                let x3 = x[xb + 3usize];
                let xs = (xa + x1) + (x2 + x3);
                let x_sum8 = 8.0f32
                    * ((xs.extract(0usize) + xs.extract(1usize))
                        + (xs.extract(2usize) + xs.extract(3usize)));
                a00 += s0
                    * (dot_q4_u32_x2_unsigned(v0a, xa, x1) + dot_q4_u32_x2_unsigned(v0b, x2, x3)
                        - x_sum8);
                a01 += s1
                    * (dot_q4_u32_x2_unsigned(v1a, xa, x1) + dot_q4_u32_x2_unsigned(v1b, x2, x3)
                        - x_sum8);
                a02 += s2
                    * (dot_q4_u32_x2_unsigned(v2a, xa, x1) + dot_q4_u32_x2_unsigned(v2b, x2, x3)
                        - x_sum8);
                a03 += s3
                    * (dot_q4_u32_x2_unsigned(v3a, xa, x1) + dot_q4_u32_x2_unsigned(v3b, x2, x3)
                        - x_sum8);
            }
            if m1 < m_u {
                let xb = m1 * k_v4 + k4;
                let xa = x[xb];
                let x1 = x[xb + 1usize];
                let x2 = x[xb + 2usize];
                let x3 = x[xb + 3usize];
                let xs = (xa + x1) + (x2 + x3);
                let x_sum8 = 8.0f32
                    * ((xs.extract(0usize) + xs.extract(1usize))
                        + (xs.extract(2usize) + xs.extract(3usize)));
                a10 += s0
                    * (dot_q4_u32_x2_unsigned(v0a, xa, x1) + dot_q4_u32_x2_unsigned(v0b, x2, x3)
                        - x_sum8);
                a11 += s1
                    * (dot_q4_u32_x2_unsigned(v1a, xa, x1) + dot_q4_u32_x2_unsigned(v1b, x2, x3)
                        - x_sum8);
                a12 += s2
                    * (dot_q4_u32_x2_unsigned(v2a, xa, x1) + dot_q4_u32_x2_unsigned(v2b, x2, x3)
                        - x_sum8);
                a13 += s3
                    * (dot_q4_u32_x2_unsigned(v3a, xa, x1) + dot_q4_u32_x2_unsigned(v3b, x2, x3)
                        - x_sum8);
            }
            if m2 < m_u {
                let xb = m2 * k_v4 + k4;
                let xa = x[xb];
                let x1 = x[xb + 1usize];
                let x2 = x[xb + 2usize];
                let x3 = x[xb + 3usize];
                let xs = (xa + x1) + (x2 + x3);
                let x_sum8 = 8.0f32
                    * ((xs.extract(0usize) + xs.extract(1usize))
                        + (xs.extract(2usize) + xs.extract(3usize)));
                a20 += s0
                    * (dot_q4_u32_x2_unsigned(v0a, xa, x1) + dot_q4_u32_x2_unsigned(v0b, x2, x3)
                        - x_sum8);
                a21 += s1
                    * (dot_q4_u32_x2_unsigned(v1a, xa, x1) + dot_q4_u32_x2_unsigned(v1b, x2, x3)
                        - x_sum8);
                a22 += s2
                    * (dot_q4_u32_x2_unsigned(v2a, xa, x1) + dot_q4_u32_x2_unsigned(v2b, x2, x3)
                        - x_sum8);
                a23 += s3
                    * (dot_q4_u32_x2_unsigned(v3a, xa, x1) + dot_q4_u32_x2_unsigned(v3b, x2, x3)
                        - x_sum8);
            }
            if m3 < m_u {
                let xb = m3 * k_v4 + k4;
                let xa = x[xb];
                let x1 = x[xb + 1usize];
                let x2 = x[xb + 2usize];
                let x3 = x[xb + 3usize];
                let xs = (xa + x1) + (x2 + x3);
                let x_sum8 = 8.0f32
                    * ((xs.extract(0usize) + xs.extract(1usize))
                        + (xs.extract(2usize) + xs.extract(3usize)));
                a30 += s0
                    * (dot_q4_u32_x2_unsigned(v0a, xa, x1) + dot_q4_u32_x2_unsigned(v0b, x2, x3)
                        - x_sum8);
                a31 += s1
                    * (dot_q4_u32_x2_unsigned(v1a, xa, x1) + dot_q4_u32_x2_unsigned(v1b, x2, x3)
                        - x_sum8);
                a32 += s2
                    * (dot_q4_u32_x2_unsigned(v2a, xa, x1) + dot_q4_u32_x2_unsigned(v2b, x2, x3)
                        - x_sum8);
                a33 += s3
                    * (dot_q4_u32_x2_unsigned(v3a, xa, x1) + dot_q4_u32_x2_unsigned(v3b, x2, x3)
                        - x_sum8);
            }
        }
        if comptime!(num_planes > 1usize) {
            sync_cube();
        }
        ks_base += plane_size;
    }

    let r00 = plane_sum(a00);
    let r01 = plane_sum(a01);
    let r02 = plane_sum(a02);
    let r03 = plane_sum(a03);
    let r10 = plane_sum(a10);
    let r11 = plane_sum(a11);
    let r12 = plane_sum(a12);
    let r13 = plane_sum(a13);
    let r20 = plane_sum(a20);
    let r21 = plane_sum(a21);
    let r22 = plane_sum(a22);
    let r23 = plane_sum(a23);
    let r30 = plane_sum(a30);
    let r31 = plane_sum(a31);
    let r32 = plane_sum(a32);
    let r33 = plane_sum(a33);

    if lane == 0u32 {
        let b0 = if has_bias != 0u32 && base_col < n_u {
            bias[base_col]
        } else {
            0.0f32
        };
        let b1 = if has_bias != 0u32 && base_col + 1usize < n_u {
            bias[base_col + 1usize]
        } else {
            0.0f32
        };
        let b2 = if has_bias != 0u32 && base_col + 2usize < n_u {
            bias[base_col + 2usize]
        } else {
            0.0f32
        };
        let b3 = if has_bias != 0u32 && base_col + 3usize < n_u {
            bias[base_col + 3usize]
        } else {
            0.0f32
        };
        #[unroll]
        for mi in 0..4usize {
            let m = m0 + mi;
            if m < m_u {
                let (v0, v1, v2, v3) = if mi == 0usize {
                    (r00 + b0, r01 + b1, r02 + b2, r03 + b3)
                } else if mi == 1usize {
                    (r10 + b0, r11 + b1, r12 + b2, r13 + b3)
                } else if mi == 2usize {
                    (r20 + b0, r21 + b1, r22 + b2, r23 + b3)
                } else {
                    (r30 + b0, r31 + b1, r32 + b2, r33 + b3)
                };
                let ob = m * n_u + base_col;
                if add_residual != 0u32 {
                    if base_col < n_u {
                        out[ob] = out[ob] + v0 * res_scale;
                    }
                    if base_col + 1usize < n_u {
                        out[ob + 1usize] = out[ob + 1usize] + v1 * res_scale;
                    }
                    if base_col + 2usize < n_u {
                        out[ob + 2usize] = out[ob + 2usize] + v2 * res_scale;
                    }
                    if base_col + 3usize < n_u {
                        out[ob + 3usize] = out[ob + 3usize] + v3 * res_scale;
                    }
                } else {
                    if base_col < n_u {
                        out[ob] = v0;
                    }
                    if base_col + 1usize < n_u {
                        out[ob + 1usize] = v1;
                    }
                    if base_col + 2usize < n_u {
                        out[ob + 2usize] = v2;
                    }
                    if base_col + 3usize < n_u {
                        out[ob + 3usize] = v3;
                    }
                }
            }
        }
    }
}

#[cube]
fn dot_q8_vec4_x4(
    w: Vector<u32, Const<4>>,
    x0: Vector<f32, Const<4>>,
    x1: Vector<f32, Const<4>>,
    x2: Vector<f32, Const<4>>,
    x3: Vector<f32, Const<4>>,
) -> f32 {
    let mut d = 0.0f32;
    #[unroll]
    for j in 0..4usize {
        let xv = if j == 0usize {
            x0
        } else if j == 1usize {
            x1
        } else if j == 2usize {
            x2
        } else {
            x3
        };
        let ww = w.extract(j);
        d += (xv.extract(0usize) * ((((ww << 24u32) as i32) >> 24i32) as f32)
            + xv.extract(1usize) * ((((ww << 16u32) as i32) >> 24i32) as f32))
            + (xv.extract(2usize) * ((((ww << 8u32) as i32) >> 24i32) as f32)
                + xv.extract(3usize) * (((ww as i32) >> 24i32) as f32));
    }
    d
}

/// Coalesced 4-row × multi-plane `f32` small-batch `PackedQ8_0` GEMM (`1 <= rows <= 16`).
///
/// Cooperative 100%-coalesced 128-bit weight loads across `num_planes` (`1`, `2`, or `4`)
/// into 5 KB LDS; each plane accumulates 4 tokens × 4 rows in scalar registers with zero spills.
/// Grid: `CubeCount::Static(n_dim.div_ceil(4), 1, 1)`, `CubeDim::new_2d(plane_size, num_planes)`.
#[cube(launch_unchecked)]
pub fn gemm_q8_0_4row_mplane_kernel(
    x: &[Vector<f32, Const<4>>],
    w_scales: &[f32],
    w_qs: &[Vector<u32, Const<4>>],
    bias: &[f32],
    out: &mut [f32],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    res_scale: f32,
    #[comptime] plane_size: u32,
    #[comptime] num_planes: usize,
) {
    let lane = UNIT_POS_X;
    let lane_us = lane as usize;
    let plane_id = UNIT_POS_Y as usize;
    let ps_us = comptime!(plane_size as usize);
    let m_u = rows as usize;
    let n_u = n_dim as usize;
    let base_col = CUBE_POS_X as usize * 4usize;
    let c0 = if base_col < n_u {
        base_col
    } else {
        n_u - 1usize
    };
    let c1 = if base_col + 1usize < n_u {
        base_col + 1usize
    } else {
        n_u - 1usize
    };
    let c2 = if base_col + 2usize < n_u {
        base_col + 2usize
    } else {
        n_u - 1usize
    };
    let c3 = if base_col + 3usize < n_u {
        base_col + 3usize
    } else {
        n_u - 1usize
    };

    let k_s16 = k_dim / 16u32;
    let ks_stride = k_s16 as usize;
    let k_v4 = (k_dim / 4u32) as usize;
    let bpr = (k_dim / 32u32) as usize;
    let qb0 = c0 * ks_stride;
    let qb1 = c1 * ks_stride;
    let qb2 = c2 * ks_stride;
    let qb3 = c3 * ks_stride;
    let sb0 = c0 * bpr;
    let sb1 = c1 * bpr;
    let sb2 = c2 * bpr;
    let sb3 = c3 * bpr;

    let mut sm_w: Shared<[Vector<u32, Const<4>>]> = Shared::new_slice(comptime!(4usize * ps_us));
    let mut sm_s: Shared<[f32]> = Shared::new_slice(comptime!(4usize * ps_us));

    let m0 = plane_id * 4usize;
    let m1 = m0 + 1usize;
    let m2 = m0 + 2usize;
    let m3 = m0 + 3usize;

    let mut a00 = 0.0f32;
    let mut a01 = 0.0f32;
    let mut a02 = 0.0f32;
    let mut a03 = 0.0f32;
    let mut a10 = 0.0f32;
    let mut a11 = 0.0f32;
    let mut a12 = 0.0f32;
    let mut a13 = 0.0f32;
    let mut a20 = 0.0f32;
    let mut a21 = 0.0f32;
    let mut a22 = 0.0f32;
    let mut a23 = 0.0f32;
    let mut a30 = 0.0f32;
    let mut a31 = 0.0f32;
    let mut a32 = 0.0f32;
    let mut a33 = 0.0f32;

    let mut ks_base = 0u32;
    while ks_base < k_s16 {
        let ks = ks_base + lane;
        let in_k = ks < k_s16;
        let ksu = if in_k { ks as usize } else { 0usize };
        let sb_off = ksu / 2usize;

        if comptime!(num_planes == 4usize) {
            if in_k {
                let (qb, sb) = if plane_id == 0usize {
                    (qb0, sb0)
                } else if plane_id == 1usize {
                    (qb1, sb1)
                } else if plane_id == 2usize {
                    (qb2, sb2)
                } else {
                    (qb3, sb3)
                };
                sm_w[plane_id * ps_us + lane_us] = w_qs[qb + ksu];
                sm_s[plane_id * ps_us + lane_us] = w_scales[sb + sb_off];
            }
            sync_cube();
        } else if comptime!(num_planes == 2usize) {
            if in_k {
                if plane_id == 0usize {
                    sm_w[lane_us] = w_qs[qb0 + ksu];
                    sm_s[lane_us] = w_scales[sb0 + sb_off];
                    sm_w[ps_us + lane_us] = w_qs[qb1 + ksu];
                    sm_s[ps_us + lane_us] = w_scales[sb1 + sb_off];
                } else {
                    sm_w[2usize * ps_us + lane_us] = w_qs[qb2 + ksu];
                    sm_s[2usize * ps_us + lane_us] = w_scales[sb2 + sb_off];
                    sm_w[3usize * ps_us + lane_us] = w_qs[qb3 + ksu];
                    sm_s[3usize * ps_us + lane_us] = w_scales[sb3 + sb_off];
                }
            }
            sync_cube();
        }

        if in_k {
            let (v0, v1, v2, v3, s0, s1, s2, s3) = if comptime!(num_planes == 1usize) {
                (
                    w_qs[qb0 + ksu],
                    w_qs[qb1 + ksu],
                    w_qs[qb2 + ksu],
                    w_qs[qb3 + ksu],
                    w_scales[sb0 + sb_off],
                    w_scales[sb1 + sb_off],
                    w_scales[sb2 + sb_off],
                    w_scales[sb3 + sb_off],
                )
            } else {
                (
                    sm_w[lane_us],
                    sm_w[ps_us + lane_us],
                    sm_w[2usize * ps_us + lane_us],
                    sm_w[3usize * ps_us + lane_us],
                    sm_s[lane_us],
                    sm_s[ps_us + lane_us],
                    sm_s[2usize * ps_us + lane_us],
                    sm_s[3usize * ps_us + lane_us],
                )
            };
            let k4 = ksu * 4usize;

            if m0 < m_u {
                let xb = m0 * k_v4 + k4;
                let xa = x[xb];
                let x1 = x[xb + 1usize];
                let x2 = x[xb + 2usize];
                let x3 = x[xb + 3usize];
                a00 += s0 * dot_q8_vec4_x4(v0, xa, x1, x2, x3);
                a01 += s1 * dot_q8_vec4_x4(v1, xa, x1, x2, x3);
                a02 += s2 * dot_q8_vec4_x4(v2, xa, x1, x2, x3);
                a03 += s3 * dot_q8_vec4_x4(v3, xa, x1, x2, x3);
            }
            if m1 < m_u {
                let xb = m1 * k_v4 + k4;
                let xa = x[xb];
                let x1 = x[xb + 1usize];
                let x2 = x[xb + 2usize];
                let x3 = x[xb + 3usize];
                a10 += s0 * dot_q8_vec4_x4(v0, xa, x1, x2, x3);
                a11 += s1 * dot_q8_vec4_x4(v1, xa, x1, x2, x3);
                a12 += s2 * dot_q8_vec4_x4(v2, xa, x1, x2, x3);
                a13 += s3 * dot_q8_vec4_x4(v3, xa, x1, x2, x3);
            }
            if m2 < m_u {
                let xb = m2 * k_v4 + k4;
                let xa = x[xb];
                let x1 = x[xb + 1usize];
                let x2 = x[xb + 2usize];
                let x3 = x[xb + 3usize];
                a20 += s0 * dot_q8_vec4_x4(v0, xa, x1, x2, x3);
                a21 += s1 * dot_q8_vec4_x4(v1, xa, x1, x2, x3);
                a22 += s2 * dot_q8_vec4_x4(v2, xa, x1, x2, x3);
                a23 += s3 * dot_q8_vec4_x4(v3, xa, x1, x2, x3);
            }
            if m3 < m_u {
                let xb = m3 * k_v4 + k4;
                let xa = x[xb];
                let x1 = x[xb + 1usize];
                let x2 = x[xb + 2usize];
                let x3 = x[xb + 3usize];
                a30 += s0 * dot_q8_vec4_x4(v0, xa, x1, x2, x3);
                a31 += s1 * dot_q8_vec4_x4(v1, xa, x1, x2, x3);
                a32 += s2 * dot_q8_vec4_x4(v2, xa, x1, x2, x3);
                a33 += s3 * dot_q8_vec4_x4(v3, xa, x1, x2, x3);
            }
        }
        if comptime!(num_planes > 1usize) {
            sync_cube();
        }
        ks_base += plane_size;
    }

    let r00 = plane_sum(a00);
    let r01 = plane_sum(a01);
    let r02 = plane_sum(a02);
    let r03 = plane_sum(a03);
    let r10 = plane_sum(a10);
    let r11 = plane_sum(a11);
    let r12 = plane_sum(a12);
    let r13 = plane_sum(a13);
    let r20 = plane_sum(a20);
    let r21 = plane_sum(a21);
    let r22 = plane_sum(a22);
    let r23 = plane_sum(a23);
    let r30 = plane_sum(a30);
    let r31 = plane_sum(a31);
    let r32 = plane_sum(a32);
    let r33 = plane_sum(a33);

    if lane == 0u32 {
        let b0 = if has_bias != 0u32 && base_col < n_u {
            bias[base_col]
        } else {
            0.0f32
        };
        let b1 = if has_bias != 0u32 && base_col + 1usize < n_u {
            bias[base_col + 1usize]
        } else {
            0.0f32
        };
        let b2 = if has_bias != 0u32 && base_col + 2usize < n_u {
            bias[base_col + 2usize]
        } else {
            0.0f32
        };
        let b3 = if has_bias != 0u32 && base_col + 3usize < n_u {
            bias[base_col + 3usize]
        } else {
            0.0f32
        };
        #[unroll]
        for mi in 0..4usize {
            let m = m0 + mi;
            if m < m_u {
                let (v0, v1, v2, v3) = if mi == 0usize {
                    (r00 + b0, r01 + b1, r02 + b2, r03 + b3)
                } else if mi == 1usize {
                    (r10 + b0, r11 + b1, r12 + b2, r13 + b3)
                } else if mi == 2usize {
                    (r20 + b0, r21 + b1, r22 + b2, r23 + b3)
                } else {
                    (r30 + b0, r31 + b1, r32 + b2, r33 + b3)
                };
                let ob = m * n_u + base_col;
                if add_residual != 0u32 {
                    if base_col < n_u {
                        out[ob] = out[ob] + v0 * res_scale;
                    }
                    if base_col + 1usize < n_u {
                        out[ob + 1usize] = out[ob + 1usize] + v1 * res_scale;
                    }
                    if base_col + 2usize < n_u {
                        out[ob + 2usize] = out[ob + 2usize] + v2 * res_scale;
                    }
                    if base_col + 3usize < n_u {
                        out[ob + 3usize] = out[ob + 3usize] + v3 * res_scale;
                    }
                } else {
                    if base_col < n_u {
                        out[ob] = v0;
                    }
                    if base_col + 1usize < n_u {
                        out[ob + 1usize] = v1;
                    }
                    if base_col + 2usize < n_u {
                        out[ob + 2usize] = v2;
                    }
                    if base_col + 3usize < n_u {
                        out[ob + 3usize] = v3;
                    }
                }
            }
        }
    }
}

/// Small-batch (`1 <= rows <= 16`) `PackedF16` decoder verification GEMM with exact
/// `f32`-input and `f32`-accumulator arithmetic (matching `gemv_f16_vec4_plane_kernel`).
///
/// Cooperative 100%-coalesced `Vector<f16, 4>` weight loads across `num_planes` (`1`, `2`,
/// or `4`) into 2 KB LDS; each plane accumulates 4 tokens × 4 rows in scalar `f32` registers
/// with zero `f16` rounding of activations or partial sums.
/// Requires `k_dim % 4 == 0`.
/// Grid: `CubeCount::Static(n_dim.div_ceil(4), 1, 1)`, `CubeDim::new_2d(plane_size, num_planes)`.
#[cube(launch_unchecked)]
pub fn gemm_f16_4row_mplane_kernel(
    x: &[Vector<f32, Const<4>>],
    w_f16: &[Vector<f16, Const<4>>],
    bias: &[f32],
    out: &mut [f32],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    res_scale: f32,
    #[comptime] plane_size: u32,
    #[comptime] num_planes: usize,
) {
    let lane = UNIT_POS_X;
    let lane_us = lane as usize;
    let plane_id = UNIT_POS_Y as usize;
    let ps_us = comptime!(plane_size as usize);
    let m_u = rows as usize;
    let n_u = n_dim as usize;
    let base_col = CUBE_POS_X as usize * 4usize;
    let c0 = if base_col < n_u {
        base_col
    } else {
        n_u - 1usize
    };
    let c1 = if base_col + 1usize < n_u {
        base_col + 1usize
    } else {
        n_u - 1usize
    };
    let c2 = if base_col + 2usize < n_u {
        base_col + 2usize
    } else {
        n_u - 1usize
    };
    let c3 = if base_col + 3usize < n_u {
        base_col + 3usize
    } else {
        n_u - 1usize
    };

    let k_v4 = k_dim / 4u32;
    let k_v4_us = k_v4 as usize;
    let wb0 = c0 * k_v4_us;
    let wb1 = c1 * k_v4_us;
    let wb2 = c2 * k_v4_us;
    let wb3 = c3 * k_v4_us;

    let mut sm_w: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(comptime!(4usize * ps_us));

    let m0 = plane_id * 4usize;
    let m1 = m0 + 1usize;
    let m2 = m0 + 2usize;
    let m3 = m0 + 3usize;

    let mut a00 = 0.0f32;
    let mut a01 = 0.0f32;
    let mut a02 = 0.0f32;
    let mut a03 = 0.0f32;
    let mut a10 = 0.0f32;
    let mut a11 = 0.0f32;
    let mut a12 = 0.0f32;
    let mut a13 = 0.0f32;
    let mut a20 = 0.0f32;
    let mut a21 = 0.0f32;
    let mut a22 = 0.0f32;
    let mut a23 = 0.0f32;
    let mut a30 = 0.0f32;
    let mut a31 = 0.0f32;
    let mut a32 = 0.0f32;
    let mut a33 = 0.0f32;

    let mut kv_base = 0u32;
    while kv_base < k_v4 {
        let kv = kv_base + lane;
        let in_k = kv < k_v4;
        let kvu = if in_k { kv as usize } else { 0usize };

        if comptime!(num_planes == 4usize) {
            if in_k {
                let wb = if plane_id == 0usize {
                    wb0
                } else if plane_id == 1usize {
                    wb1
                } else if plane_id == 2usize {
                    wb2
                } else {
                    wb3
                };
                sm_w[plane_id * ps_us + lane_us] = w_f16[wb + kvu];
            }
            sync_cube();
        } else if comptime!(num_planes == 2usize) {
            if in_k {
                if plane_id == 0usize {
                    sm_w[lane_us] = w_f16[wb0 + kvu];
                    sm_w[ps_us + lane_us] = w_f16[wb1 + kvu];
                } else {
                    sm_w[2usize * ps_us + lane_us] = w_f16[wb2 + kvu];
                    sm_w[3usize * ps_us + lane_us] = w_f16[wb3 + kvu];
                }
            }
            sync_cube();
        }

        if in_k {
            let (h0, h1, h2, h3) = if comptime!(num_planes == 1usize) {
                (
                    w_f16[wb0 + kvu],
                    w_f16[wb1 + kvu],
                    w_f16[wb2 + kvu],
                    w_f16[wb3 + kvu],
                )
            } else {
                (
                    sm_w[lane_us],
                    sm_w[ps_us + lane_us],
                    sm_w[2usize * ps_us + lane_us],
                    sm_w[3usize * ps_us + lane_us],
                )
            };
            let w0 = Vector::<f32, Const<4>>::cast_from(h0);
            let w1 = Vector::<f32, Const<4>>::cast_from(h1);
            let w2 = Vector::<f32, Const<4>>::cast_from(h2);
            let w3 = Vector::<f32, Const<4>>::cast_from(h3);

            if m0 < m_u {
                let xv = x[m0 * k_v4_us + kvu];
                a00 += dot_vec4_f32(xv, w0);
                a01 += dot_vec4_f32(xv, w1);
                a02 += dot_vec4_f32(xv, w2);
                a03 += dot_vec4_f32(xv, w3);
            }
            if m1 < m_u {
                let xv = x[m1 * k_v4_us + kvu];
                a10 += dot_vec4_f32(xv, w0);
                a11 += dot_vec4_f32(xv, w1);
                a12 += dot_vec4_f32(xv, w2);
                a13 += dot_vec4_f32(xv, w3);
            }
            if m2 < m_u {
                let xv = x[m2 * k_v4_us + kvu];
                a20 += dot_vec4_f32(xv, w0);
                a21 += dot_vec4_f32(xv, w1);
                a22 += dot_vec4_f32(xv, w2);
                a23 += dot_vec4_f32(xv, w3);
            }
            if m3 < m_u {
                let xv = x[m3 * k_v4_us + kvu];
                a30 += dot_vec4_f32(xv, w0);
                a31 += dot_vec4_f32(xv, w1);
                a32 += dot_vec4_f32(xv, w2);
                a33 += dot_vec4_f32(xv, w3);
            }
        }
        if comptime!(num_planes > 1usize) {
            sync_cube();
        }
        kv_base += plane_size;
    }

    let r00 = plane_sum(a00);
    let r01 = plane_sum(a01);
    let r02 = plane_sum(a02);
    let r03 = plane_sum(a03);
    let r10 = plane_sum(a10);
    let r11 = plane_sum(a11);
    let r12 = plane_sum(a12);
    let r13 = plane_sum(a13);
    let r20 = plane_sum(a20);
    let r21 = plane_sum(a21);
    let r22 = plane_sum(a22);
    let r23 = plane_sum(a23);
    let r30 = plane_sum(a30);
    let r31 = plane_sum(a31);
    let r32 = plane_sum(a32);
    let r33 = plane_sum(a33);

    if lane == 0u32 {
        let b0 = if has_bias != 0u32 && base_col < n_u {
            bias[base_col]
        } else {
            0.0f32
        };
        let b1 = if has_bias != 0u32 && base_col + 1usize < n_u {
            bias[base_col + 1usize]
        } else {
            0.0f32
        };
        let b2 = if has_bias != 0u32 && base_col + 2usize < n_u {
            bias[base_col + 2usize]
        } else {
            0.0f32
        };
        let b3 = if has_bias != 0u32 && base_col + 3usize < n_u {
            bias[base_col + 3usize]
        } else {
            0.0f32
        };
        #[unroll]
        for mi in 0..4usize {
            let m = m0 + mi;
            if m < m_u {
                let (v0, v1, v2, v3) = if mi == 0usize {
                    (r00 + b0, r01 + b1, r02 + b2, r03 + b3)
                } else if mi == 1usize {
                    (r10 + b0, r11 + b1, r12 + b2, r13 + b3)
                } else if mi == 2usize {
                    (r20 + b0, r21 + b1, r22 + b2, r23 + b3)
                } else {
                    (r30 + b0, r31 + b1, r32 + b2, r33 + b3)
                };
                let ob = m * n_u + base_col;
                if add_residual != 0u32 {
                    if base_col < n_u {
                        out[ob] = out[ob] + v0 * res_scale;
                    }
                    if base_col + 1usize < n_u {
                        out[ob + 1usize] = out[ob + 1usize] + v1 * res_scale;
                    }
                    if base_col + 2usize < n_u {
                        out[ob + 2usize] = out[ob + 2usize] + v2 * res_scale;
                    }
                    if base_col + 3usize < n_u {
                        out[ob + 3usize] = out[ob + 3usize] + v3 * res_scale;
                    }
                } else {
                    if base_col < n_u {
                        out[ob] = v0;
                    }
                    if base_col + 1usize < n_u {
                        out[ob + 1usize] = v1;
                    }
                    if base_col + 2usize < n_u {
                        out[ob + 2usize] = v2;
                    }
                    if base_col + 3usize < n_u {
                        out[ob + 3usize] = v3;
                    }
                }
            }
        }
    }
}
