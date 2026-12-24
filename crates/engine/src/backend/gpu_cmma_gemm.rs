//! Cooperative Matrix (Tensor Core / WMMA / Apple SIMDgroup Matrix) GEMM kernels
//! for transposed `W^T` encoder projections (`PackedF16Wt`, `PackedQ8_0Wt`, `PackedQ4_0Wt`).
//!
//! Hardware detection via [`best_cmma_f16_f32_config`] queries CubeCL's runtime
//! `features.matmul.cmma` set so these kernels only launch when the active device
//! explicitly advertises native `F16 × F16 -> F32` cooperative matrix support:
//! - `16 × 16 × 16` on NVIDIA Tensor Cores (CUDA / Vulkan), AMD RDNA3/4 WMMA (ROCm / Vulkan),
//!   and Intel Xe XMX (Vulkan).
//! - `8 × 8 × 8` on Apple Silicon Metal (`simdgroup_matrix`).
//!
//! On SIMT-only GPUs (such as AMD Vega / RDNA1/2 or WebGPU without coopmat),
//! [`best_cmma_f16_f32_config`] returns `None` and callers seamlessly dispatch the
//! high-occupancy SIMT `W^T` GEMM kernels in `gpu_wt_kernels.rs`.

use cubecl::ir::{ElemType, FloatKind, features::MmaConfig};
use cubecl::prelude::*;
use half::f16;

use super::gpu_session::fixed_plane_size;
use super::gpu_wt_kernels::clamp_f16_vec4;

/// Verified hardware cooperative-matrix tile configuration (`F16 × F16 -> F32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CmmaTileConfig {
    /// Per-plane fragment `M` dimension (`16` or `8`).
    pub tm: u32,
    /// Per-plane fragment `N` dimension (`16` or `8`).
    pub tn: u32,
    /// Per-plane fragment `K` dimension (`16` or `8`).
    pub tk: u32,
    /// Fixed hardware plane (warp / wavefront / SIMDgroup) size (`32` or `64`).
    pub plane_size: u32,
}

impl CmmaTileConfig {
    /// Workgroup tile `M` dimension (`4 * tm`: `64` for `16×16×16`, `32` for `8×8×8`).
    #[inline]
    pub const fn block_m(self) -> usize {
        (4 * self.tm) as usize
    }

    /// Workgroup tile `N` dimension (`4 * tn`: `64` for `16×16×16`, `32` for `8×8×8`).
    #[inline]
    pub const fn block_n(self) -> usize {
        (4 * self.tn) as usize
    }

    /// Minimum shared-memory bytes required by the 4-plane CMMA tile kernel.
    #[inline]
    pub const fn required_shared_bytes(self) -> usize {
        let bm = self.block_m();
        let bn = self.block_n();
        let sm_a = bm * 40 * 2;
        let sm_b = 32 * (bn + 8) * 2;
        let sm_c = 4 * (self.tm as usize) * (self.tn as usize) * 4;
        sm_a + sm_b + sm_c
    }
}

fn cmma_disabled_by_env() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("STARLING_GPU_NO_CMMA")
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "" | "0" | "false" | "no"
                )
            })
            .unwrap_or(false)
    })
}

/// Probes `client` for the best supported `F16 × F16 -> F32` cooperative matrix
/// tile configuration, or returns `None` if unavailable or disabled via
/// `STARLING_GPU_NO_CMMA=1`.
pub fn best_cmma_f16_f32_config(client: &Client) -> Option<CmmaTileConfig> {
    if cmma_disabled_by_env() {
        return None;
    }
    if !super::gpu_fast_gemm::supports_f16(client)
        || !super::gpu_fast_gemm::supports_vec4_u32(client)
    {
        return None;
    }
    let plane_size = fixed_plane_size(client)?;
    if !matches!(plane_size, 32 | 64) {
        return None;
    }
    let props = client.properties();
    if plane_size.saturating_mul(4) > props.hardware.max_units_per_cube {
        return None;
    }
    let cmma = &props.features.matmul.cmma;
    if cmma.is_empty() {
        return None;
    }
    let max_smem = props.hardware.max_shared_memory_size as usize;
    let candidates = [(16u32, 16u32, 16u32), (8u32, 8u32, 8u32)];
    for (tm, tn, tk) in candidates {
        let want = MmaConfig {
            a_type: ElemType::Float(FloatKind::F16),
            b_type: ElemType::Float(FloatKind::F16),
            cd_type: ElemType::Float(FloatKind::F32),
            m: tm,
            n: tn,
            k: tk,
        };
        if cmma.contains(&want) {
            let cfg = CmmaTileConfig {
                tm,
                tn,
                tk,
                plane_size,
            };
            if cfg.required_shared_bytes() <= max_smem {
                return Some(cfg);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Shared CMMA tile helpers
// ---------------------------------------------------------------------------

#[cube]
fn load_x_tile_f16(
    x: &[Vector<f32, Const<4>>],
    sm_a: &mut Shared<[f16]>,
    base_m: usize,
    m_u: usize,
    k_v4: usize,
    kt_us: usize,
    tid: usize,
    #[comptime] bm: usize,
    #[comptime] total_threads: usize,
) {
    let total_v4 = comptime!(bm * 8usize);
    let mut idx = tid;
    while idx < total_v4 {
        let m_loc = idx / 8usize;
        let k4 = idx % 8usize;
        let gm = base_m + m_loc;
        let xv = if gm < m_u {
            clamp_f16_vec4(x[gm * k_v4 + kt_us * 8usize + k4])
        } else {
            Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32))
        };
        let dst = m_loc * 40usize + k4 * 4usize;
        sm_a[dst] = xv.extract(0usize);
        sm_a[dst + 1usize] = xv.extract(1usize);
        sm_a[dst + 2usize] = xv.extract(2usize);
        sm_a[dst + 3usize] = xv.extract(3usize);
        idx += total_threads;
    }
}

#[cube]
fn mma_step_32(
    sm_a: &Shared<[f16]>,
    sm_b: &Shared<[f16]>,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    plane_m: usize,
    plane_n: usize,
    #[comptime] tm: usize,
    #[comptime] tn: usize,
    #[comptime] tk: usize,
    #[comptime] sm_b_stride: usize,
) {
    let sm_a_len = sm_a.len();
    let sm_b_len = sm_b.len();
    let k_steps = comptime!(32usize / tk);
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            cmma::MatrixIdent::A,
            tm,
            tn,
            tk,
            cmma::MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            cmma::MatrixIdent::A,
            tm,
            tn,
            tk,
            cmma::MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            cmma::MatrixIdent::B,
            tm,
            tn,
            tk,
            cmma::MatrixLayout::RowMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            cmma::MatrixIdent::B,
            tm,
            tn,
            tk,
            cmma::MatrixLayout::RowMajor,
        )
    };
    #[unroll]
    for ks in 0..k_steps {
        let k_off = ks * tk;
        let a0_off = plane_m * 40usize + k_off;
        let a1_off = (plane_m + tm) * 40usize + k_off;
        let b0_off = k_off * sm_b_stride + plane_n;
        let b1_off = b0_off + tn;

        cmma::load(&mut a0, &sm_a.inner_ref()[a0_off..sm_a_len], 40u32);
        cmma::load(&mut a1, &sm_a.inner_ref()[a1_off..sm_a_len], 40u32);
        cmma::load(
            &mut b0,
            &sm_b.inner_ref()[b0_off..sm_b_len],
            sm_b_stride as u32,
        );
        cmma::load(
            &mut b1,
            &sm_b.inner_ref()[b1_off..sm_b_len],
            sm_b_stride as u32,
        );

        cmma::execute(&a0, &b0, c00, c00);
        cmma::execute(&a0, &b1, c01, c01);
        cmma::execute(&a1, &b0, c10, c10);
        cmma::execute(&a1, &b1, c11, c11);
    }
}

#[cube]
fn store_cmma_subtile(
    sm_c: &mut Shared<[f32]>,
    acc: &cmma::Matrix<f32>,
    bias: &[f32],
    out: &mut [f32],
    base_m: usize,
    base_n: usize,
    tile_m_off: usize,
    tile_n_off: usize,
    m_u: usize,
    n_u: usize,
    has_bias: u32,
    add_residual: u32,
    res_scale: f32,
    plane_id: usize,
    lane: usize,
    #[comptime] tm: usize,
    #[comptime] tn: usize,
    #[comptime] plane_size: usize,
) {
    let tile_elems = comptime!(tm * tn);
    let p_off = plane_id * tile_elems;
    cmma::store(
        &mut sm_c.inner_mut()[p_off..(p_off + tile_elems)],
        acc,
        tn as u32,
        cmma::MatrixLayout::RowMajor,
    );
    sync_cube();
    let mut i = lane;
    while i < tile_elems {
        let r_loc = i / tn;
        let c_loc = i % tn;
        let gr = base_m + tile_m_off + r_loc;
        let gc = base_n + tile_n_off + c_loc;
        if gr < m_u && gc < n_u {
            let mut val = sm_c[p_off + i];
            if has_bias != 0u32 {
                val += bias[gc];
            }
            let oidx = gr * n_u + gc;
            if add_residual != 0u32 {
                out[oidx] = out[oidx] + val * res_scale;
            } else {
                out[oidx] = val;
            }
        }
        i += plane_size;
    }
    sync_cube();
}

// ---------------------------------------------------------------------------
// 1. Packed F16 W^T CMMA GEMM (`w: [K, N/4]` vec4<f16>)
// ---------------------------------------------------------------------------

/// Cooperative-matrix `F16` `W^T` GEMM (`F16 × F16 -> F32`, 4 planes per cube).
/// Requires `k_dim % 32 == 0` and `n_dim % 4 == 0`.
#[cube(launch_unchecked)]
pub fn gemm_f16_wt_cmma_kernel(
    x: &[Vector<f32, Const<4>>],
    w: &[Vector<f16, Const<4>>],
    bias: &[f32],
    out: &mut [f32],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    res_scale: f32,
    #[comptime] tm: usize,
    #[comptime] tn: usize,
    #[comptime] tk: usize,
    #[comptime] plane_size: usize,
) {
    let bm = comptime!(4usize * tm);
    let bn = comptime!(4usize * tn);
    let bn_v4 = comptime!(bn / 4usize);
    let sm_b_stride = comptime!(bn + 8usize);
    let total_threads = comptime!(4usize * plane_size);

    let lane = UNIT_POS_X as usize;
    let plane_id = UNIT_POS_Y as usize;
    let tid = plane_id * plane_size + lane;

    let base_m = CUBE_POS_X as usize * bm;
    let base_n = CUBE_POS_Y as usize * bn;
    let base_nv = base_n / 4usize;
    let m_u = rows as usize;
    let k_v4 = (k_dim as usize) / 4usize;
    let n_u = n_dim as usize;
    let n_v4 = n_u / 4usize;

    let mut sm_a: Shared<[f16]> = Shared::new_aligned_slice(comptime!(bm * 40usize), 16usize);
    let mut sm_b: Shared<[f16]> =
        Shared::new_aligned_slice(comptime!(32usize * sm_b_stride), 16usize);
    let mut sm_c: Shared<[f32]> = Shared::new_aligned_slice(comptime!(4usize * tm * tn), 16usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        tm,
        tn,
        tk,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        tm,
        tn,
        tk,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        tm,
        tn,
        tk,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        tm,
        tn,
        tk,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );

    let plane_m = (plane_id / 2usize) * (2usize * tm);
    let plane_n = (plane_id % 2usize) * (2usize * tn);
    let z16 = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
    let total_w_v4 = comptime!(32usize * bn_v4);

    let num_kt = k_dim / 32u32;
    let mut kt = 0u32;
    while kt < num_kt {
        let kt_us = kt as usize;
        load_x_tile_f16(
            x,
            &mut sm_a,
            base_m,
            m_u,
            k_v4,
            kt_us,
            tid,
            bm,
            total_threads,
        );

        let mut w_idx = tid;
        while w_idx < total_w_v4 {
            let k_loc = w_idx / bn_v4;
            let nv_loc = w_idx % bn_v4;
            let gnv = base_nv + nv_loc;
            let wv = if gnv < n_v4 {
                w[(kt_us * 32usize + k_loc) * n_v4 + gnv]
            } else {
                z16
            };
            let dst = k_loc * sm_b_stride + nv_loc * 4usize;
            sm_b[dst] = wv.extract(0usize);
            sm_b[dst + 1usize] = wv.extract(1usize);
            sm_b[dst + 2usize] = wv.extract(2usize);
            sm_b[dst + 3usize] = wv.extract(3usize);
            w_idx += total_threads;
        }
        sync_cube();

        mma_step_32(
            &sm_a,
            &sm_b,
            &c00,
            &c01,
            &c10,
            &c11,
            plane_m,
            plane_n,
            tm,
            tn,
            tk,
            sm_b_stride,
        );
        sync_cube();
        kt += 1u32;
    }

    store_cmma_subtile(
        &mut sm_c,
        &c00,
        bias,
        out,
        base_m,
        base_n,
        plane_m,
        plane_n,
        m_u,
        n_u,
        has_bias,
        add_residual,
        res_scale,
        plane_id,
        lane,
        tm,
        tn,
        plane_size,
    );
    store_cmma_subtile(
        &mut sm_c,
        &c01,
        bias,
        out,
        base_m,
        base_n,
        plane_m,
        plane_n + tn,
        m_u,
        n_u,
        has_bias,
        add_residual,
        res_scale,
        plane_id,
        lane,
        tm,
        tn,
        plane_size,
    );
    store_cmma_subtile(
        &mut sm_c,
        &c10,
        bias,
        out,
        base_m,
        base_n,
        plane_m + tm,
        plane_n,
        m_u,
        n_u,
        has_bias,
        add_residual,
        res_scale,
        plane_id,
        lane,
        tm,
        tn,
        plane_size,
    );
    store_cmma_subtile(
        &mut sm_c,
        &c11,
        bias,
        out,
        base_m,
        base_n,
        plane_m + tm,
        plane_n + tn,
        m_u,
        n_u,
        has_bias,
        add_residual,
        res_scale,
        plane_id,
        lane,
        tm,
        tn,
        plane_size,
    );
}

// ---------------------------------------------------------------------------
// 2. Packed Q8_0 W^T CMMA GEMM (`scales_f16: [K/32, N/4]`, `qs_u32: [K/4, N/4]`)
// ---------------------------------------------------------------------------

/// Cooperative-matrix `Q8_0` `W^T` GEMM (dequantizes `Q8_0` into `f16` LDS, runs Tensor Cores).
#[cube(launch_unchecked)]
pub fn gemm_q8_0_wt_cmma_kernel(
    x: &[Vector<f32, Const<4>>],
    w_scales: &[Vector<f16, Const<4>>],
    w_qs: &[Vector<u32, Const<4>>],
    bias: &[f32],
    out: &mut [f32],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    res_scale: f32,
    #[comptime] tm: usize,
    #[comptime] tn: usize,
    #[comptime] tk: usize,
    #[comptime] plane_size: usize,
) {
    let bm = comptime!(4usize * tm);
    let bn = comptime!(4usize * tn);
    let bn_v4 = comptime!(bn / 4usize);
    let sm_b_stride = comptime!(bn + 8usize);
    let total_threads = comptime!(4usize * plane_size);

    let lane = UNIT_POS_X as usize;
    let plane_id = UNIT_POS_Y as usize;
    let tid = plane_id * plane_size + lane;

    let base_m = CUBE_POS_X as usize * bm;
    let base_n = CUBE_POS_Y as usize * bn;
    let base_nv = base_n / 4usize;
    let m_u = rows as usize;
    let k_v4 = (k_dim as usize) / 4usize;
    let n_u = n_dim as usize;
    let n_v4 = n_u / 4usize;

    let mut sm_a: Shared<[f16]> = Shared::new_aligned_slice(comptime!(bm * 40usize), 16usize);
    let mut sm_b: Shared<[f16]> =
        Shared::new_aligned_slice(comptime!(32usize * sm_b_stride), 16usize);
    let mut sm_c: Shared<[f32]> = Shared::new_aligned_slice(comptime!(4usize * tm * tn), 16usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        tm,
        tn,
        tk,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        tm,
        tn,
        tk,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        tm,
        tn,
        tk,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        tm,
        tn,
        tk,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );

    let plane_m = (plane_id / 2usize) * (2usize * tm);
    let plane_n = (plane_id % 2usize) * (2usize * tn);
    let total_q_items = comptime!(8usize * bn_v4);

    let num_kt = k_dim / 32u32;
    let mut kt = 0u32;
    while kt < num_kt {
        let kt_us = kt as usize;
        load_x_tile_f16(
            x,
            &mut sm_a,
            base_m,
            m_u,
            k_v4,
            kt_us,
            tid,
            bm,
            total_threads,
        );

        if tid < total_q_items {
            let k4 = tid / bn_v4;
            let nv_loc = tid % bn_v4;
            let gnv = base_nv + nv_loc;
            let col_base = nv_loc * 4usize;
            if gnv < n_v4 {
                let sc = w_scales[kt_us * n_v4 + gnv];
                let qs = w_qs[(kt_us * 8usize + k4) * n_v4 + gnv];
                let q0 = qs.extract(0usize);
                let q1 = qs.extract(1usize);
                let q2 = qs.extract(2usize);
                let q3 = qs.extract(3usize);
                let s0 = sc.extract(0usize);
                let s1 = sc.extract(1usize);
                let s2 = sc.extract(2usize);
                let s3 = sc.extract(3usize);

                let r0 = (k4 * 4usize) * sm_b_stride + col_base;
                sm_b[r0] = f16::cast_from((((q0 << 24u32) as i32) >> 24i32) as f32) * s0;
                sm_b[r0 + 1usize] = f16::cast_from((((q1 << 24u32) as i32) >> 24i32) as f32) * s1;
                sm_b[r0 + 2usize] = f16::cast_from((((q2 << 24u32) as i32) >> 24i32) as f32) * s2;
                sm_b[r0 + 3usize] = f16::cast_from((((q3 << 24u32) as i32) >> 24i32) as f32) * s3;

                let r1 = (k4 * 4usize + 1usize) * sm_b_stride + col_base;
                sm_b[r1] = f16::cast_from((((q0 << 16u32) as i32) >> 24i32) as f32) * s0;
                sm_b[r1 + 1usize] = f16::cast_from((((q1 << 16u32) as i32) >> 24i32) as f32) * s1;
                sm_b[r1 + 2usize] = f16::cast_from((((q2 << 16u32) as i32) >> 24i32) as f32) * s2;
                sm_b[r1 + 3usize] = f16::cast_from((((q3 << 16u32) as i32) >> 24i32) as f32) * s3;

                let r2 = (k4 * 4usize + 2usize) * sm_b_stride + col_base;
                sm_b[r2] = f16::cast_from((((q0 << 8u32) as i32) >> 24i32) as f32) * s0;
                sm_b[r2 + 1usize] = f16::cast_from((((q1 << 8u32) as i32) >> 24i32) as f32) * s1;
                sm_b[r2 + 2usize] = f16::cast_from((((q2 << 8u32) as i32) >> 24i32) as f32) * s2;
                sm_b[r2 + 3usize] = f16::cast_from((((q3 << 8u32) as i32) >> 24i32) as f32) * s3;

                let r3 = (k4 * 4usize + 3usize) * sm_b_stride + col_base;
                sm_b[r3] = f16::cast_from(((q0 as i32) >> 24i32) as f32) * s0;
                sm_b[r3 + 1usize] = f16::cast_from(((q1 as i32) >> 24i32) as f32) * s1;
                sm_b[r3 + 2usize] = f16::cast_from(((q2 as i32) >> 24i32) as f32) * s2;
                sm_b[r3 + 3usize] = f16::cast_from(((q3 as i32) >> 24i32) as f32) * s3;
            } else {
                let z = f16::cast_from(0.0f32);
                #[unroll]
                for sub in 0..4usize {
                    let rb = (k4 * 4usize + sub) * sm_b_stride + col_base;
                    sm_b[rb] = z;
                    sm_b[rb + 1usize] = z;
                    sm_b[rb + 2usize] = z;
                    sm_b[rb + 3usize] = z;
                }
            }
        }
        sync_cube();

        mma_step_32(
            &sm_a,
            &sm_b,
            &c00,
            &c01,
            &c10,
            &c11,
            plane_m,
            plane_n,
            tm,
            tn,
            tk,
            sm_b_stride,
        );
        sync_cube();
        kt += 1u32;
    }

    store_cmma_subtile(
        &mut sm_c,
        &c00,
        bias,
        out,
        base_m,
        base_n,
        plane_m,
        plane_n,
        m_u,
        n_u,
        has_bias,
        add_residual,
        res_scale,
        plane_id,
        lane,
        tm,
        tn,
        plane_size,
    );
    store_cmma_subtile(
        &mut sm_c,
        &c01,
        bias,
        out,
        base_m,
        base_n,
        plane_m,
        plane_n + tn,
        m_u,
        n_u,
        has_bias,
        add_residual,
        res_scale,
        plane_id,
        lane,
        tm,
        tn,
        plane_size,
    );
    store_cmma_subtile(
        &mut sm_c,
        &c10,
        bias,
        out,
        base_m,
        base_n,
        plane_m + tm,
        plane_n,
        m_u,
        n_u,
        has_bias,
        add_residual,
        res_scale,
        plane_id,
        lane,
        tm,
        tn,
        plane_size,
    );
    store_cmma_subtile(
        &mut sm_c,
        &c11,
        bias,
        out,
        base_m,
        base_n,
        plane_m + tm,
        plane_n + tn,
        m_u,
        n_u,
        has_bias,
        add_residual,
        res_scale,
        plane_id,
        lane,
        tm,
        tn,
        plane_size,
    );
}

// ---------------------------------------------------------------------------
// 3. Packed Q4_0 W^T CMMA GEMM (`scales_f16: [K/32, N/4]`, `qs_u32: [K/8, N/4]`)
// ---------------------------------------------------------------------------

/// Cooperative-matrix `Q4_0` `W^T` GEMM (dequantizes 4-bit weights into `f16` LDS, runs Tensor Cores).
#[cube(launch_unchecked)]
pub fn gemm_q4_0_wt_cmma_kernel(
    x: &[Vector<f32, Const<4>>],
    w_scales: &[Vector<f16, Const<4>>],
    w_qs: &[Vector<u32, Const<4>>],
    bias: &[f32],
    out: &mut [f32],
    rows: u32,
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
    res_scale: f32,
    #[comptime] tm: usize,
    #[comptime] tn: usize,
    #[comptime] tk: usize,
    #[comptime] plane_size: usize,
) {
    let bm = comptime!(4usize * tm);
    let bn = comptime!(4usize * tn);
    let bn_v4 = comptime!(bn / 4usize);
    let sm_b_stride = comptime!(bn + 8usize);
    let total_threads = comptime!(4usize * plane_size);

    let lane = UNIT_POS_X as usize;
    let plane_id = UNIT_POS_Y as usize;
    let tid = plane_id * plane_size + lane;

    let base_m = CUBE_POS_X as usize * bm;
    let base_n = CUBE_POS_Y as usize * bn;
    let base_nv = base_n / 4usize;
    let m_u = rows as usize;
    let k_v4 = (k_dim as usize) / 4usize;
    let n_u = n_dim as usize;
    let n_v4 = n_u / 4usize;

    let mut sm_a: Shared<[f16]> = Shared::new_aligned_slice(comptime!(bm * 40usize), 16usize);
    let mut sm_b: Shared<[f16]> =
        Shared::new_aligned_slice(comptime!(32usize * sm_b_stride), 16usize);
    let mut sm_c: Shared<[f32]> = Shared::new_aligned_slice(comptime!(4usize * tm * tn), 16usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        tm,
        tn,
        tk,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        tm,
        tn,
        tk,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        tm,
        tn,
        tk,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        tm,
        tn,
        tk,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );

    let plane_m = (plane_id / 2usize) * (2usize * tm);
    let plane_n = (plane_id % 2usize) * (2usize * tn);
    let total_q_items = comptime!(4usize * bn_v4);

    let num_kt = k_dim / 32u32;
    let mut kt = 0u32;
    while kt < num_kt {
        let kt_us = kt as usize;
        load_x_tile_f16(
            x,
            &mut sm_a,
            base_m,
            m_u,
            k_v4,
            kt_us,
            tid,
            bm,
            total_threads,
        );

        if tid < total_q_items {
            let k8 = tid / bn_v4;
            let nv_loc = tid % bn_v4;
            let gnv = base_nv + nv_loc;
            let col_base = nv_loc * 4usize;
            if gnv < n_v4 {
                let sc = w_scales[kt_us * n_v4 + gnv];
                let qs = w_qs[(kt_us * 4usize + k8) * n_v4 + gnv];
                let q0 = qs.extract(0usize);
                let q1 = qs.extract(1usize);
                let q2 = qs.extract(2usize);
                let q3 = qs.extract(3usize);
                let s0 = sc.extract(0usize);
                let s1 = sc.extract(1usize);
                let s2 = sc.extract(2usize);
                let s3 = sc.extract(3usize);

                #[unroll]
                for sub in 0..8usize {
                    let sh = (sub as u32) * 4u32;
                    let rb = (k8 * 8usize + sub) * sm_b_stride + col_base;
                    sm_b[rb] = f16::cast_from((((q0 >> sh) & 0x0Fu32) as i32 - 8i32) as f32) * s0;
                    sm_b[rb + 1usize] =
                        f16::cast_from((((q1 >> sh) & 0x0Fu32) as i32 - 8i32) as f32) * s1;
                    sm_b[rb + 2usize] =
                        f16::cast_from((((q2 >> sh) & 0x0Fu32) as i32 - 8i32) as f32) * s2;
                    sm_b[rb + 3usize] =
                        f16::cast_from((((q3 >> sh) & 0x0Fu32) as i32 - 8i32) as f32) * s3;
                }
            } else {
                let z = f16::cast_from(0.0f32);
                #[unroll]
                for sub in 0..8usize {
                    let rb = (k8 * 8usize + sub) * sm_b_stride + col_base;
                    sm_b[rb] = z;
                    sm_b[rb + 1usize] = z;
                    sm_b[rb + 2usize] = z;
                    sm_b[rb + 3usize] = z;
                }
            }
        }
        sync_cube();

        mma_step_32(
            &sm_a,
            &sm_b,
            &c00,
            &c01,
            &c10,
            &c11,
            plane_m,
            plane_n,
            tm,
            tn,
            tk,
            sm_b_stride,
        );
        sync_cube();
        kt += 1u32;
    }

    store_cmma_subtile(
        &mut sm_c,
        &c00,
        bias,
        out,
        base_m,
        base_n,
        plane_m,
        plane_n,
        m_u,
        n_u,
        has_bias,
        add_residual,
        res_scale,
        plane_id,
        lane,
        tm,
        tn,
        plane_size,
    );
    store_cmma_subtile(
        &mut sm_c,
        &c01,
        bias,
        out,
        base_m,
        base_n,
        plane_m,
        plane_n + tn,
        m_u,
        n_u,
        has_bias,
        add_residual,
        res_scale,
        plane_id,
        lane,
        tm,
        tn,
        plane_size,
    );
    store_cmma_subtile(
        &mut sm_c,
        &c10,
        bias,
        out,
        base_m,
        base_n,
        plane_m + tm,
        plane_n,
        m_u,
        n_u,
        has_bias,
        add_residual,
        res_scale,
        plane_id,
        lane,
        tm,
        tn,
        plane_size,
    );
    store_cmma_subtile(
        &mut sm_c,
        &c11,
        bias,
        out,
        base_m,
        base_n,
        plane_m + tm,
        plane_n + tn,
        m_u,
        n_u,
        has_bias,
        add_residual,
        res_scale,
        plane_id,
        lane,
        tm,
        tn,
        plane_size,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::gpu_cmma_gemm::gemm_f16_wt_cmma_kernel::GemmF16WtCmmaKernel;
    use crate::backend::gpu_cmma_gemm::gemm_q4_0_wt_cmma_kernel::GemmQ40WtCmmaKernel;
    use crate::backend::gpu_cmma_gemm::gemm_q8_0_wt_cmma_kernel::GemmQ80WtCmmaKernel;
    use cubecl::ir::TargetProperties;
    use cubecl::{CubeKernel, ExecutionMode};
    use std::sync::Arc;

    #[test]
    fn cmma_tile_config_geometry_and_lds_budget() {
        let cfg16 = CmmaTileConfig {
            tm: 16,
            tn: 16,
            tk: 16,
            plane_size: 32,
        };
        assert_eq!((cfg16.block_m(), cfg16.block_n()), (64, 64));
        assert!(cfg16.required_shared_bytes() <= 16_384);

        let cfg8 = CmmaTileConfig {
            tm: 8,
            tn: 8,
            tk: 8,
            plane_size: 32,
        };
        assert_eq!((cfg8.block_m(), cfg8.block_n()), (32, 32));
        assert!(cfg8.required_shared_bytes() <= 8_192);
    }

    #[test]
    fn cmma_kernels_expand_cleanly_for_16x16x16_and_8x8x8() {
        let Some(gpu) = crate::backend::try_default_gpu() else {
            return;
        };
        let base_props = gpu
            .cubecl_client()
            .expect("cubecl client")
            .properties()
            .clone();

        for (tm, tn, tk, ps) in [
            (16usize, 16usize, 16usize, 32usize),
            (16, 16, 16, 64),
            (8, 8, 8, 32),
        ] {
            let mut props = base_props.clone();
            props.hardware.plane_size_min = ps as u32;
            props.hardware.plane_size_max = ps as u32;
            props.hardware.max_units_per_cube =
                props.hardware.max_units_per_cube.max(4 * ps as u32);
            props.hardware.max_shared_memory_size =
                props.hardware.max_shared_memory_size.max(32_768);
            props.features.matmul.cmma.insert(MmaConfig {
                a_type: ElemType::Float(FloatKind::F16),
                b_type: ElemType::Float(FloatKind::F16),
                cd_type: ElemType::Float(FloatKind::F32),
                m: tm as u32,
                n: tn as u32,
                k: tk as u32,
            });
            let props = Arc::new(props);
            let target = Arc::new(TargetProperties::default());
            let settings = KernelSettings::new(
                *CubeDim::new_2d(ps as u32, 4),
                ExecutionMode::Unchecked,
                AddressType::U32,
            );

            let k_f16 = GemmF16WtCmmaKernel::new(
                settings.clone(),
                props.clone(),
                target.clone(),
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                (),
                (),
                (),
                (),
                (),
                (),
                tm,
                tn,
                tk,
                ps,
            );
            let def_f16 = k_f16.define();
            assert!(
                def_f16.body.state().errors.is_empty(),
                "F16 CMMA IR errors: {:?}",
                def_f16.body.state().errors
            );

            let k_q8 = GemmQ80WtCmmaKernel::new(
                settings.clone(),
                props.clone(),
                target.clone(),
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                (),
                (),
                (),
                (),
                (),
                (),
                tm,
                tn,
                tk,
                ps,
            );
            let def_q8 = k_q8.define();
            assert!(
                def_q8.body.state().errors.is_empty(),
                "Q8_0 CMMA IR errors: {:?}",
                def_q8.body.state().errors
            );

            let k_q4 = GemmQ40WtCmmaKernel::new(
                settings,
                props,
                target,
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                (),
                (),
                (),
                (),
                (),
                (),
                tm,
                tn,
                tk,
                ps,
            );
            let def_q4 = k_q4.define();
            assert!(
                def_q4.body.state().errors.is_empty(),
                "Q4_0 CMMA IR errors: {:?}",
                def_q4.body.state().errors
            );
        }
    }
}
