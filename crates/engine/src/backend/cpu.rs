//! Pure-Rust SIMD CPU fallback backend using `pulp` (runtime arch dispatch:
//! AVX-512 / AVX2 / FMA / NEON / SSE / scalar) and `faer` for panel GEMMs.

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

/// CPU backend dispatching SIMD kernels at runtime via `pulp`.
pub struct CpuSimdBackend {
    arch: Arch,
    device_name: String,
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
        Self {
            arch,
            device_name: name,
        }
    }

    #[inline]
    fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32 {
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
                let mut i = 0;
                while i + 1 < a_head.len() {
                    acc0 = simd.mul_add_f32s(a_head[i], b_head[i], acc0);
                    acc1 = simd.mul_add_f32s(a_head[i + 1], b_head[i + 1], acc1);
                    i += 2;
                }
                if i < a_head.len() {
                    acc0 = simd.mul_add_f32s(a_head[i], b_head[i], acc0);
                }
                let mut sum = simd.reduce_sum_f32s(simd.add_f32s(acc0, acc1));
                for (&x, &y) in a_tail.iter().zip(b_tail.iter()) {
                    sum += x * y;
                }
                sum
            }
        }
        self.arch.dispatch(Dot { a, b })
    }

    #[inline]
    fn dot_f32_bf16(&self, a: &[f32], b_bf16: &[u16]) -> f32 {
        struct DotBf16<'a> {
            a: &'a [f32],
            b: &'a [u16],
        }
        impl WithSimd for DotBf16<'_> {
            type Output = f32;
            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> f32 {
                let n = self.a.len();
                let mut acc0 = simd.splat_f32s(0.0);
                let mut acc1 = simd.splat_f32s(0.0);
                let lane_count = core::mem::size_of::<S::f32s>() / core::mem::size_of::<f32>();
                let mut tmp = [0.0f32; 16];
                let lanes = lane_count.min(16);
                let mut i = 0usize;
                let mut toggle = false;
                while i + lanes <= n {
                    for l in 0..lanes {
                        tmp[l] = bf16_to_f32(self.b[i + l]);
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
                    sum += self.a[i] * bf16_to_f32(self.b[i]);
                    i += 1;
                }
                sum
            }
        }
        self.arch.dispatch(DotBf16 { a, b: b_bf16 })
    }

    #[inline]
    fn dot_f32_f16(&self, a: &[f32], b_f16: &[u16]) -> f32 {
        struct DotF16<'a> {
            a: &'a [f32],
            b: &'a [u16],
        }
        impl WithSimd for DotF16<'_> {
            type Output = f32;
            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> f32 {
                let n = self.a.len();
                let mut acc = simd.splat_f32s(0.0);
                let lanes = (core::mem::size_of::<S::f32s>() / core::mem::size_of::<f32>()).min(16);
                let mut tmp = [0.0f32; 16];
                let mut i = 0usize;
                while i + lanes <= n {
                    for l in 0..lanes {
                        tmp[l] = f16::from_bits(self.b[i + l]).to_f32();
                    }
                    let (bv, _) = S::as_simd_f32s(&tmp[..lanes]);
                    let (av, _) = S::as_simd_f32s(&self.a[i..i + lanes]);
                    acc = simd.mul_add_f32s(av[0], bv[0], acc);
                    i += lanes;
                }
                let mut sum = simd.reduce_sum_f32s(acc);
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
        struct DotQ8<'a> {
            x: &'a [f32],
            scales: &'a [f32],
            qs: &'a [i8],
        }
        impl WithSimd for DotQ8<'_> {
            type Output = f32;
            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> f32 {
                let mut total = 0.0f32;
                let mut buf = [0.0f32; 32];
                for (bi, (&scale, qb)) in
                    self.scales.iter().zip(self.qs.chunks_exact(32)).enumerate()
                {
                    for j in 0..32 {
                        buf[j] = qb[j] as f32;
                    }
                    let (xh, _) = S::as_simd_f32s(&self.x[bi * 32..(bi + 1) * 32]);
                    let (bh, _) = S::as_simd_f32s(&buf);
                    let mut acc0 = simd.splat_f32s(0.0);
                    let mut acc1 = simd.splat_f32s(0.0);
                    let mut i = 0;
                    while i + 1 < xh.len() {
                        acc0 = simd.mul_add_f32s(xh[i], bh[i], acc0);
                        acc1 = simd.mul_add_f32s(xh[i + 1], bh[i + 1], acc1);
                        i += 2;
                    }
                    if i < xh.len() {
                        acc0 = simd.mul_add_f32s(xh[i], bh[i], acc0);
                    }
                    total += scale * simd.reduce_sum_f32s(simd.add_f32s(acc0, acc1));
                }
                total
            }
        }
        self.arch.dispatch(DotQ8 { x, scales, qs })
    }

    #[inline]
    fn dot_f32_q4_0(&self, x: &[f32], scales: &[f32], qs: &[u8]) -> f32 {
        struct DotQ4<'a> {
            x: &'a [f32],
            scales: &'a [f32],
            qs: &'a [u8],
        }
        impl WithSimd for DotQ4<'_> {
            type Output = f32;
            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> f32 {
                let mut total = 0.0f32;
                let mut buf = [0.0f32; 32];
                for (bi, (&scale, qb)) in
                    self.scales.iter().zip(self.qs.chunks_exact(16)).enumerate()
                {
                    for j in 0..16 {
                        let byte = qb[j];
                        buf[j] = ((byte & 0x0F) as i32 - 8) as f32;
                        buf[j + 16] = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                    }
                    let (xh, _) = S::as_simd_f32s(&self.x[bi * 32..(bi + 1) * 32]);
                    let (bh, _) = S::as_simd_f32s(&buf);
                    let mut acc0 = simd.splat_f32s(0.0);
                    let mut acc1 = simd.splat_f32s(0.0);
                    let mut i = 0;
                    while i + 1 < xh.len() {
                        acc0 = simd.mul_add_f32s(xh[i], bh[i], acc0);
                        acc1 = simd.mul_add_f32s(xh[i + 1], bh[i + 1], acc1);
                        i += 2;
                    }
                    if i < xh.len() {
                        acc0 = simd.mul_add_f32s(xh[i], bh[i], acc0);
                    }
                    total += scale * simd.reduce_sum_f32s(simd.add_f32s(acc0, acc1));
                }
                total
            }
        }
        self.arch.dispatch(DotQ4 { x, scales, qs })
    }

    #[inline]
    fn sum_sq_f32(&self, x: &[f32]) -> f32 {
        struct SumSq<'a>(&'a [f32]);
        impl WithSimd for SumSq<'_> {
            type Output = f32;
            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> f32 {
                let (head, tail) = S::as_simd_f32s(self.0);
                let mut acc = simd.splat_f32s(0.0);
                for &v in head {
                    acc = simd.mul_add_f32s(v, v, acc);
                }
                let mut sum = simd.reduce_sum_f32s(acc);
                for &v in tail {
                    sum += v * v;
                }
                sum
            }
        }
        self.arch.dispatch(SumSq(x))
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
    /// L2-sized F32 tile and dispatches `faer` GEMM — eliminating repeated per-row dequantization.
    fn linear_panel_faer(
        &self,
        x: &[f32],
        rows: usize,
        w: &LinearWeight,
        out: &mut [f32],
        mut fill_panel: impl FnMut(usize, usize, &mut [f32]),
    ) {
        let k = w.in_features();
        let n = w.out_features();
        let panel_n = 256usize.min(n);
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

        // Fast path: panel-dequantized or direct F32 faer GEMM for multi-row prefill.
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
                        for (o, &bits) in dst.iter_mut().zip(src.iter()) {
                            *o = bf16_to_f32(bits);
                        }
                    });
                    return Ok(());
                }
                PackedWeightData::F16(wh) if k * n >= 32 * 1024 => {
                    self.linear_panel_faer(x, rows, w, out, |n0, cur_n, dst| {
                        let src = &wh[n0 * k..(n0 + cur_n) * k];
                        for (o, &bits) in dst.iter_mut().zip(src.iter()) {
                            *o = f16::from_bits(bits).to_f32();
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
                        for r in 0..cur_n {
                            let row_idx = n0 + r;
                            for b in 0..bpr {
                                let bi = row_idx * bpr + b;
                                let d = scales[bi];
                                let q_slice = &qs[bi * 32..(bi + 1) * 32];
                                let o_slice = &mut dst[r * k + b * 32..r * k + (b + 1) * 32];
                                for i in 0..32 {
                                    o_slice[i] = q_slice[i] as f32 * d;
                                }
                            }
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
                    self.linear_panel_faer(x, rows, w, out, |n0, cur_n, dst| {
                        for r in 0..cur_n {
                            let row_idx = n0 + r;
                            for b in 0..bpr {
                                let bi = row_idx * bpr + b;
                                let d = scales[bi];
                                let q_slice = &qs[bi * 16..(bi + 1) * 16];
                                let o_slice = &mut dst[r * k + b * 32..r * k + (b + 1) * 32];
                                for i in 0..16 {
                                    let byte = q_slice[i];
                                    o_slice[i] = ((byte & 0x0F) as i32 - 8) as f32 * d;
                                    o_slice[i + 16] = (((byte >> 4) & 0x0F) as i32 - 8) as f32 * d;
                                }
                            }
                        }
                    });
                    return Ok(());
                }
                _ => {}
            }
        }

        // Parallelize across output columns for single-token decode or small matrices.
        let use_par = rows.saturating_mul(n).saturating_mul(k) >= 256 * 1024;
        if rows == 1 {
            let xv = &x[..k];
            let compute_col = |col: usize| -> f32 {
                let mut acc = match w.data() {
                    PackedWeightData::F32(wf) => self.dot_f32(xv, &wf[col * k..(col + 1) * k]),
                    PackedWeightData::Bf16(wb) => {
                        self.dot_f32_bf16(xv, &wb[col * k..(col + 1) * k])
                    }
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
            };
            if use_par {
                out.par_iter_mut()
                    .enumerate()
                    .for_each(|(col, slot)| *slot = compute_col(col));
            } else {
                for (col, slot) in out.iter_mut().enumerate() {
                    *slot = compute_col(col);
                }
            }
            return Ok(());
        }

        let compute_row = |(r, out_row): (usize, &mut [f32])| {
            let xr = &x[r * k..(r + 1) * k];
            for (col, slot) in out_row.iter_mut().enumerate() {
                let mut acc = match w.data() {
                    PackedWeightData::F32(wf) => self.dot_f32(xr, &wf[col * k..(col + 1) * k]),
                    PackedWeightData::Bf16(wb) => {
                        self.dot_f32_bf16(xr, &wb[col * k..(col + 1) * k])
                    }
                    PackedWeightData::F16(wh) => self.dot_f32_f16(xr, &wh[col * k..(col + 1) * k]),
                    PackedWeightData::Q8_0 {
                        scales,
                        qs,
                        blocks_per_row,
                    } => self.dot_f32_q8_0(
                        xr,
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
                            xr,
                            &scales[col * blocks_per_row..(col + 1) * blocks_per_row],
                            &qs[col * qb..(col + 1) * qb],
                        )
                    }
                };
                if let Some(b) = w.bias() {
                    acc += b[col];
                }
                *slot = acc;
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
            for i in 0..dim {
                or[i] = xr[i] * scale * weight[i];
            }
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

        // Online-softmax attention: single exp() per key + -inf NaN guard.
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
                    let kh = &k[(ki * n_kv_heads + kvh) * head_dim
                        ..(ki * n_kv_heads + kvh + 1) * head_dim];
                    let vh = &v[(ki * n_kv_heads + kvh) * head_dim
                        ..(ki * n_kv_heads + kvh + 1) * head_dim];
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
                        for d in 0..head_dim {
                            oh[d] = oh[d] * alpha + vh[d];
                        }
                        m = score;
                    } else {
                        let p = (score - m).exp();
                        l += p;
                        for d in 0..head_dim {
                            oh[d] += p * vh[d];
                        }
                    }
                }
                if l > 0.0 {
                    let inv_l = 1.0 / l;
                    for d in 0..head_dim {
                        oh[d] *= inv_l;
                    }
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
