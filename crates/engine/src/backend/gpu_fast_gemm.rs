//! High-throughput vectorized (`Vector<f32, 4>` / `Vector<f16, 4>`) and fused GEMM/GEMV
//! kernels for CubeCL GPU execution.
//!
//! Key wins over scalar-LDS kernels:
//! - `Shared<[Vector<f32, Const<4>>]>` emits 128-bit `ds_read_b128` LDS loads (4× fewer
//!   shared-memory instructions than 4 scalar `ds_read_b32` reads).
//! - Odd vector strides (`9` for BM=32, `17` for BM=64, `33` for BN=128) eliminate LDS
//!   bank conflicts while preserving 16-byte alignment.
//! - Native `f16` compute kernels unlock 2× Rapid Packed Math on AMD Vega/RDNA, Apple
//!   Metal, and NVIDIA GPUs (with automatic fallback when `f16` is unavailable).
//! - Fused `gate + up + SwiGLU` cuts 2 launches and 2 full intermediate buffers per FFN.

use cubecl::prelude::*;
use half::f16;

/// Returns true when the device supports native `f16` arithmetic, conversion, and buffer storage.
pub fn supports_f16(client: &Client) -> bool {
    use cubecl::features::TypeUsage;
    use cubecl::ir::{ElemType, FloatKind};
    let u = client
        .properties()
        .type_usage(ElemType::Float(FloatKind::F16));
    u.contains(TypeUsage::Arithmetic)
        && u.contains(TypeUsage::Conversion)
        && u.contains(TypeUsage::Buffer)
}

/// Returns true when the device supports vectorized `u32×4` loads.
pub fn supports_vec4_u32(client: &Client) -> bool {
    client.io_optimized_vector_sizes(4).any(|v| v == 4)
}

/// 128-bit vectorized BF16 GEMV using `Vector<u32, Const<4>>` (8 BF16 weights / load)
/// + `Vector<f32, Const<4>>` activation loads + 4 independent accumulators + 2× loop unroll
/// + zero-barrier `plane_sum` (outside column guard for strict WGSL uniformity).
#[cube(launch_unchecked)]
pub fn gemv_bf16_vec4_plane_kernel(
    x: &[Vector<f32, Const<4>>],
    w_bf16: &[Vector<u32, Const<4>>],
    bias: &[f32],
    out: &mut [f32],
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    #[comptime] plane_size: u32,
) {
    let local_row = UNIT_POS_Y as usize;
    let lane = UNIT_POS_X;
    let col = CUBE_POS_X as usize * 4usize + local_row;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    if col < n_dim as usize {
        let k_octs = k_dim / 8u32;
        let wb = col * (k_octs as usize);
        let ps_us = plane_size as usize;
        let mut ko = lane;
        while ko + plane_size < k_octs {
            let ko0 = ko as usize;
            let ko1 = ko0 + ps_us;
            let v0 = w_bf16[wb + ko0];
            let v1 = w_bf16[wb + ko1];
            let x0a = x[ko0 * 2usize];
            let x0b = x[ko0 * 2usize + 1usize];
            let x1a = x[ko1 * 2usize];
            let x1b = x[ko1 * 2usize + 1usize];

            let p00 = v0.extract(0usize);
            let p01 = v0.extract(1usize);
            let p02 = v0.extract(2usize);
            let p03 = v0.extract(3usize);
            acc0 += x0a.extract(0usize) * f32::from_bits(p00 << 16u32)
                + x0a.extract(1usize) * f32::from_bits(p00 & 0xFFFF_0000u32);
            acc1 += x0a.extract(2usize) * f32::from_bits(p01 << 16u32)
                + x0a.extract(3usize) * f32::from_bits(p01 & 0xFFFF_0000u32);
            acc2 += x0b.extract(0usize) * f32::from_bits(p02 << 16u32)
                + x0b.extract(1usize) * f32::from_bits(p02 & 0xFFFF_0000u32);
            acc3 += x0b.extract(2usize) * f32::from_bits(p03 << 16u32)
                + x0b.extract(3usize) * f32::from_bits(p03 & 0xFFFF_0000u32);

            let p10 = v1.extract(0usize);
            let p11 = v1.extract(1usize);
            let p12 = v1.extract(2usize);
            let p13 = v1.extract(3usize);
            acc0 += x1a.extract(0usize) * f32::from_bits(p10 << 16u32)
                + x1a.extract(1usize) * f32::from_bits(p10 & 0xFFFF_0000u32);
            acc1 += x1a.extract(2usize) * f32::from_bits(p11 << 16u32)
                + x1a.extract(3usize) * f32::from_bits(p11 & 0xFFFF_0000u32);
            acc2 += x1b.extract(0usize) * f32::from_bits(p12 << 16u32)
                + x1b.extract(1usize) * f32::from_bits(p12 & 0xFFFF_0000u32);
            acc3 += x1b.extract(2usize) * f32::from_bits(p13 << 16u32)
                + x1b.extract(3usize) * f32::from_bits(p13 & 0xFFFF_0000u32);

            ko += plane_size * 2u32;
        }
        while ko < k_octs {
            let ko0 = ko as usize;
            let v = w_bf16[wb + ko0];
            let xa = x[ko0 * 2usize];
            let xb = x[ko0 * 2usize + 1usize];
            let p0 = v.extract(0usize);
            let p1 = v.extract(1usize);
            let p2 = v.extract(2usize);
            let p3 = v.extract(3usize);
            acc0 += xa.extract(0usize) * f32::from_bits(p0 << 16u32)
                + xa.extract(1usize) * f32::from_bits(p0 & 0xFFFF_0000u32);
            acc1 += xa.extract(2usize) * f32::from_bits(p1 << 16u32)
                + xa.extract(3usize) * f32::from_bits(p1 & 0xFFFF_0000u32);
            acc2 += xb.extract(0usize) * f32::from_bits(p2 << 16u32)
                + xb.extract(1usize) * f32::from_bits(p2 & 0xFFFF_0000u32);
            acc3 += xb.extract(2usize) * f32::from_bits(p3 << 16u32)
                + xb.extract(3usize) * f32::from_bits(p3 & 0xFFFF_0000u32);
            ko += plane_size;
        }
    }
    let sum = plane_sum((acc0 + acc1) + (acc2 + acc3));
    if lane == 0u32 && col < n_dim as usize {
        let mut val = sum;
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

/// Fused single-token decoder `gate + up + SwiGLU` Q8_0 GEMV!
/// Shares `Vector<f32, Const<4>>` activation loads across `w_gate` and `w_up`,
/// cuts 2 kernel launches + 2 full intermediate buffers per decoder layer.
#[cube(launch_unchecked)]
pub fn gemv_q8_0_vec4_swiglu_plane_kernel(
    x: &[Vector<f32, Const<4>>],
    g_scales: &[f32],
    g_qs: &[Vector<u32, Const<4>>],
    g_bias: &[f32],
    u_scales: &[f32],
    u_qs: &[Vector<u32, Const<4>>],
    u_bias: &[f32],
    out: &mut [f32],
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    #[comptime] plane_size: u32,
) {
    let local_row = UNIT_POS_Y as usize;
    let lane = UNIT_POS_X;
    let col = CUBE_POS_X as usize * 4usize + local_row;
    let mut g_acc0 = 0.0f32;
    let mut g_acc1 = 0.0f32;
    let mut u_acc0 = 0.0f32;
    let mut u_acc1 = 0.0f32;
    if col < n_dim as usize {
        let k_s16 = k_dim / 16u32;
        let bpr = (k_dim / 32u32) as usize;
        let qb = col * (k_s16 as usize);
        let sb = col * bpr;
        let mut ks = lane;
        while ks < k_s16 {
            let ks_us = ks as usize;
            let gv = g_qs[qb + ks_us];
            let uv = u_qs[qb + ks_us];
            let gs = g_scales[sb + ks_us / 2usize];
            let us = u_scales[sb + ks_us / 2usize];
            let k4 = ks_us * 4usize;

            let mut gb0 = 0.0f32;
            let mut gb1 = 0.0f32;
            let mut ub0 = 0.0f32;
            let mut ub1 = 0.0f32;
            #[unroll]
            for j in 0..4usize {
                let xv = x[k4 + j];
                let x0 = xv.extract(0usize);
                let x1 = xv.extract(1usize);
                let x2 = xv.extract(2usize);
                let x3 = xv.extract(3usize);

                let gw = gv.extract(j);
                let gd = (x0 * ((((gw << 24u32) as i32) >> 24i32) as f32)
                    + x1 * ((((gw << 16u32) as i32) >> 24i32) as f32))
                    + (x2 * ((((gw << 8u32) as i32) >> 24i32) as f32)
                        + x3 * (((gw as i32) >> 24i32) as f32));

                let uw = uv.extract(j);
                let ud = (x0 * ((((uw << 24u32) as i32) >> 24i32) as f32)
                    + x1 * ((((uw << 16u32) as i32) >> 24i32) as f32))
                    + (x2 * ((((uw << 8u32) as i32) >> 24i32) as f32)
                        + x3 * (((uw as i32) >> 24i32) as f32));

                if j < 2usize {
                    gb0 += gd;
                    ub0 += ud;
                } else {
                    gb1 += gd;
                    ub1 += ud;
                }
            }
            g_acc0 += gs * gb0;
            g_acc1 += gs * gb1;
            u_acc0 += us * ub0;
            u_acc1 += us * ub1;
            ks += plane_size;
        }
    }
    let g_sum = plane_sum(g_acc0 + g_acc1);
    let u_sum = plane_sum(u_acc0 + u_acc1);
    if lane == 0u32 && col < n_dim as usize {
        let mut gv = g_sum;
        let mut uv = u_sum;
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

/// Pre-packed native `f16` 32×64 GEMM (`w_f16` packs two `f16` weights per `u32`).
#[cube(launch_unchecked)]
pub fn gemm_f16_pre_32x64_kernel(
    x: &[f32],
    w_f16: &[f16],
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
    let ty = tid / 16usize;
    let tx = tid % 16usize;
    let base_m = CUBE_POS_Y as usize * 32usize;
    let base_n = CUBE_POS_X as usize * 64usize;
    let m_u = rows as usize;
    let k_u = k_dim as usize;
    let n_u = n_dim as usize;

    let mut sm_x: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(16usize * 9usize);
    let mut sm_w: Shared<[Vector<f16, Const<4>>]> = Shared::new_slice(16usize * 17usize);

    let z32 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c0 = z32;
    let mut c1 = z32;
    let mut c2 = z32;
    let mut c3 = z32;
    let z16 = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));

    let num_kt = k_dim.div_ceil(16u32);
    let mut kt = 0u32;
    while kt < num_kt {
        let k0 = (kt * 16u32) as usize;
        let gk = k0 + tx;
        let m_base_r = base_m + ty * 4usize;
        let mut xv = Vector::<f16, Const<4>>::empty();
        #[unroll]
        for r in 0..4usize {
            let gr = m_base_r + r;
            let val = if gr < m_u && gk < k_u {
                x[gr * k_u + gk]
            } else {
                0.0f32
            };
            let clamped = if val > 65504.0f32 {
                65504.0f32
            } else if val < -65504.0f32 {
                -65504.0f32
            } else {
                val
            };
            xv.insert(r, f16::cast_from(clamped));
        }
        sm_x[tx * 9usize + ty] = xv;

        let gk0 = k0 + ty * 2usize;
        let nw_base = base_n + tx * 4usize;
        let mut wl = Vector::<f16, Const<4>>::empty();
        let mut wh = Vector::<f16, Const<4>>::empty();
        #[unroll]
        for r in 0..4usize {
            let gn = nw_base + r;
            let z = f16::cast_from(0.0f32);
            let v0 = if gn < n_u && gk0 < k_u {
                w_f16[gn * k_u + gk0]
            } else {
                z
            };
            let v1 = if gn < n_u && gk0 + 1usize < k_u {
                w_f16[gn * k_u + gk0 + 1usize]
            } else {
                z
            };
            wl.insert(r, v0);
            wh.insert(r, v1);
        }
        sm_w[(ty * 2usize) * 17usize + tx] = wl;
        sm_w[(ty * 2usize + 1usize) * 17usize + tx] = wh;
        sync_cube();

        let mut t0 = z16;
        let mut t1 = z16;
        let mut t2 = z16;
        let mut t3 = z16;
        #[unroll]
        for p in 0..16usize {
            let a = sm_x[p * 9usize + ty];
            let b = sm_w[p * 17usize + tx];
            t0 += b * Vector::<f16, Const<4>>::new(a.extract(0usize));
            t1 += b * Vector::<f16, Const<4>>::new(a.extract(1usize));
            t2 += b * Vector::<f16, Const<4>>::new(a.extract(2usize));
            t3 += b * Vector::<f16, Const<4>>::new(a.extract(3usize));
        }
        c0 += Vector::<f32, Const<4>>::cast_from(t0);
        c1 += Vector::<f32, Const<4>>::cast_from(t1);
        c2 += Vector::<f32, Const<4>>::cast_from(t2);
        c3 += Vector::<f32, Const<4>>::cast_from(t3);
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nr = base_n + tx * 4usize;
    let mut bv = Vector::<f32, Const<4>>::new(0.0f32);
    if has_bias != 0u32 {
        #[unroll]
        for j in 0..4usize {
            if nr + j < n_u {
                bv.insert(j, bias[nr + j]);
            }
        }
    }
    #[unroll]
    for ri in 0..4usize {
        let r = mr + ri;
        if r < m_u {
            let cv = if ri == 0usize {
                c0
            } else if ri == 1usize {
                c1
            } else if ri == 2usize {
                c2
            } else {
                c3
            } + bv;
            let ob = r * n_u + nr;
            if add_residual != 0u32 {
                #[unroll]
                for j in 0..4usize {
                    if nr + j < n_u {
                        out[ob + j] = out[ob + j] + res_scale * cv.extract(j);
                    }
                }
            } else {
                #[unroll]
                for j in 0..4usize {
                    if nr + j < n_u {
                        out[ob + j] = cv.extract(j);
                    }
                }
            }
        }
    }
}

/// 64-bit vectorized pre-packed `f16` GEMV (`Vector<f16, Const<4>>` = 4 `f16` weights/load)
/// + `Vector<f32, Const<4>>` activation loads + 4 independent accumulators + 2× loop unroll
/// + zero-barrier `plane_sum` (outside column guard for strict WGSL uniformity).
#[cube(launch_unchecked)]
pub fn gemv_f16_vec4_plane_kernel(
    x: &[Vector<f32, Const<4>>],
    w_f16: &[Vector<f16, Const<4>>],
    bias: &[f32],
    out: &mut [f32],
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    #[comptime] plane_size: u32,
) {
    let local_row = UNIT_POS_Y as usize;
    let lane = UNIT_POS_X;
    let col = CUBE_POS_X as usize * 4usize + local_row;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    if col < n_dim as usize {
        let k_v4 = k_dim / 4u32;
        let wb = col * (k_v4 as usize);
        let ps_us = plane_size as usize;
        let mut kv = lane;
        while kv + plane_size < k_v4 {
            let kv0 = kv as usize;
            let kv1 = kv0 + ps_us;
            let v0 = Vector::<f32, Const<4>>::cast_from(w_f16[wb + kv0]);
            let v1 = Vector::<f32, Const<4>>::cast_from(w_f16[wb + kv1]);
            let x0 = x[kv0];
            let x1 = x[kv1];
            acc0 +=
                x0.extract(0usize) * v0.extract(0usize) + x1.extract(0usize) * v1.extract(0usize);
            acc1 +=
                x0.extract(1usize) * v0.extract(1usize) + x1.extract(1usize) * v1.extract(1usize);
            acc2 +=
                x0.extract(2usize) * v0.extract(2usize) + x1.extract(2usize) * v1.extract(2usize);
            acc3 +=
                x0.extract(3usize) * v0.extract(3usize) + x1.extract(3usize) * v1.extract(3usize);
            kv += plane_size * 2u32;
        }
        while kv < k_v4 {
            let kv0 = kv as usize;
            let v = Vector::<f32, Const<4>>::cast_from(w_f16[wb + kv0]);
            let xv = x[kv0];
            acc0 += xv.extract(0usize) * v.extract(0usize);
            acc1 += xv.extract(1usize) * v.extract(1usize);
            acc2 += xv.extract(2usize) * v.extract(2usize);
            acc3 += xv.extract(3usize) * v.extract(3usize);
            kv += plane_size;
        }
    }
    let sum = plane_sum((acc0 + acc1) + (acc2 + acc3));
    if lane == 0u32 && col < n_dim as usize {
        let mut val = sum;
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

/// GPU depthwise 2D Conv(C -> C, 3×3, stride=2, pad=1) + optional time mask & SiLU.
#[cube(launch_unchecked)]
pub fn conv2d_dw_3x3_s2_p1_kernel(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    total: u32,
    h_in: u32,
    w_in: u32,
    h_out: u32,
    w_out: u32,
    valid_h: u32,
    apply_silu: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx < total as usize {
        let wo = w_out as usize;
        let ho = h_out as usize;
        let plane = ho * wo;
        let c = idx / plane;
        let rem = idx % plane;
        let oh = rem / wo;
        let ow = rem % wo;
        if oh >= valid_h as usize {
            out[idx] = 0.0f32;
        } else {
            let hi = h_in as i32;
            let wi = w_in as i32;
            let wus = w_in as usize;
            let xcb = c * (h_in as usize) * wus;
            let wb = c * 9usize;
            let mut acc = bias[c];
            #[unroll]
            for ky in 0..3usize {
                let ih = (oh * 2) as i32 - 1 + ky as i32;
                if ih >= 0 && ih < hi {
                    let xr = xcb + ih as usize * wus;
                    #[unroll]
                    for kx in 0..3usize {
                        let iw = (ow * 2) as i32 - 1 + kx as i32;
                        if iw >= 0 && iw < wi {
                            acc += x[xr + iw as usize] * w[wb + ky * 3usize + kx];
                        }
                    }
                }
            }
            if apply_silu != 0u32 {
                out[idx] = acc / (1.0f32 + (-acc).exp());
            } else {
                out[idx] = acc;
            }
        }
    }
}

/// Shared-memory tiled 1×1 pointwise Conv2d over `[C_in, spatial]` + bias + mask + SiLU.
/// Eliminates the 23.8 KB strided global reads of the naive kernel!
/// Launch: `CubeCount::Static(spatial.div_ceil(32), c_out.div_ceil(32), 1)`, `CubeDim::new_1d(256)`.
#[cube(launch_unchecked)]
pub fn conv2d_pw1x1_silu_kernel(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    c_in: u32,
    c_out: u32,
    spatial: u32,
    w_out: u32,
    valid_h: u32,
) {
    // 16×16 threads computing a 32×32 tile (2×2 outputs per thread) with K-tile = 16.
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize; // 0..16 (C_out)
    let tx = tid % 16usize; // 0..16 (spatial)
    let base_c = CUBE_POS_Y as usize * 32usize;
    let base_s = CUBE_POS_X as usize * 32usize;
    let ci_u = c_in as usize;
    let co_u = c_out as usize;
    let sp_u = spatial as usize;

    let mut sm_w: Shared<[f32]> = Shared::new_slice(32usize * 17usize);
    let mut sm_x: Shared<[f32]> = Shared::new_slice(16usize * 33usize);

    let mut c00 = 0.0f32;
    let mut c01 = 0.0f32;
    let mut c10 = 0.0f32;
    let mut c11 = 0.0f32;

    let num_kt = c_in.div_ceil(16u32);
    let mut kt = 0u32;
    while kt < num_kt {
        let k0 = (kt * 16u32) as usize;
        // Load W[base_c + 0..32, k0 + 0..16] (2 rows per thread)
        let gk_w = k0 + tx;
        let gc0 = base_c + ty;
        let gc1 = base_c + ty + 16usize;
        sm_w[ty * 17usize + tx] = if gc0 < co_u && gk_w < ci_u {
            w[gc0 * ci_u + gk_w]
        } else {
            0.0f32
        };
        sm_w[(ty + 16usize) * 17usize + tx] = if gc1 < co_u && gk_w < ci_u {
            w[gc1 * ci_u + gk_w]
        } else {
            0.0f32
        };
        // Load X[k0 + 0..16, base_s + 0..32] (2 cols per thread, coalesced along spatial!)
        let gk_x = k0 + ty;
        let gs0 = base_s + tx;
        let gs1 = base_s + tx + 16usize;
        sm_x[ty * 33usize + tx] = if gk_x < ci_u && gs0 < sp_u {
            x[gk_x * sp_u + gs0]
        } else {
            0.0f32
        };
        sm_x[ty * 33usize + tx + 16usize] = if gk_x < ci_u && gs1 < sp_u {
            x[gk_x * sp_u + gs1]
        } else {
            0.0f32
        };
        sync_cube();

        #[unroll]
        for p in 0..16usize {
            let w0 = sm_w[ty * 17usize + p];
            let w1 = sm_w[(ty + 16usize) * 17usize + p];
            let x0 = sm_x[p * 33usize + tx];
            let x1 = sm_x[p * 33usize + tx + 16usize];
            c00 += w0 * x0;
            c01 += w0 * x1;
            c10 += w1 * x0;
            c11 += w1 * x1;
        }
        sync_cube();
        kt += 1u32;
    }

    let wo = w_out as usize;
    let vh = valid_h as usize;
    let gc0 = base_c + ty;
    let gc1 = base_c + ty + 16usize;
    let gs0 = base_s + tx;
    let gs1 = base_s + tx + 16usize;

    if gc0 < co_u {
        let b0 = bias[gc0];
        if gs0 < sp_u {
            let v = c00 + b0;
            out[gc0 * sp_u + gs0] = if gs0 / wo < vh {
                v / (1.0f32 + (-v).exp())
            } else {
                0.0f32
            };
        }
        if gs1 < sp_u {
            let v = c01 + b0;
            out[gc0 * sp_u + gs1] = if gs1 / wo < vh {
                v / (1.0f32 + (-v).exp())
            } else {
                0.0f32
            };
        }
    }
    if gc1 < co_u {
        let b1 = bias[gc1];
        if gs0 < sp_u {
            let v = c10 + b1;
            out[gc1 * sp_u + gs0] = if gs0 / wo < vh {
                v / (1.0f32 + (-v).exp())
            } else {
                0.0f32
            };
        }
        if gs1 < sp_u {
            let v = c11 + b1;
            out[gc1 * sp_u + gs1] = if gs1 / wo < vh {
                v / (1.0f32 + (-v).exp())
            } else {
                0.0f32
            };
        }
    }
}

/// Flattens `[C, T, F]` subsampler output to time-major `[T, C * F]` for `sub.out`.
#[cube(launch_unchecked)]
pub fn subsampler_ctf_to_tcf_kernel(
    src: &[f32],
    dst: &mut [f32],
    total: u32,
    c_dim: u32,
    t_dim: u32,
    f_dim: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx < total as usize {
        let cf = (c_dim * f_dim) as usize;
        let t = idx / cf;
        let rem = idx % cf;
        let c = rem / (f_dim as usize);
        let f = rem % (f_dim as usize);
        dst[idx] = src[(c * (t_dim as usize) + t) * (f_dim as usize) + f];
    }
}
