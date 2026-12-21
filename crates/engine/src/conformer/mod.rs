//! Reusable FastConformer building blocks used by [`crate::cohere2::Cohere2Model`]
//! (450M-nano & 2B) and ready to share low-level primitives with future
//! `Phonon-2.5` / Parakeet TDT transducers ([`crate::parakeet_seam`]).
//!
//! Note: Cohere Transcribe 2 uses the **RoPE + QK-RMSNorm + SwiGLU + SiLU-subsampler**
//! variant of FastConformer. NeMo/Parakeet TDT uses LayerNorm + relative positional
//! attention + ReLU-subsampler + 2-matrix SiLU FFN; those models should reuse
//! [`conv2d_chw`], [`ConvSubsampler`], and [`ConformerConvModule`] alongside their
//! own attention/FFN blocks.

use crate::backend::ComputeBackend;
use crate::tensor::LinearWeight;
use crate::{CancelToken, Result};
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use rayon::prelude::*;

/// Hyperparameters for a FastConformer encoder stack.
#[derive(Debug, Clone)]
pub struct FastConformerConfig {
    pub n_mels: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub conv_kernel_size: usize,
    pub subsampling_factor: usize,
    pub subsampling_conv_channels: usize,
    pub subsampling_conv_kernel_size: usize,
    pub subsampling_conv_stride: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub ffn_residual_scale: f32,
}

impl Default for FastConformerConfig {
    fn default() -> Self {
        Self {
            n_mels: 128,
            hidden_size: 768,
            num_layers: 24,
            num_heads: 8,
            head_dim: 96,
            intermediate_size: 2304,
            conv_kernel_size: 9,
            subsampling_factor: 8,
            subsampling_conv_channels: 256,
            subsampling_conv_kernel_size: 3,
            subsampling_conv_stride: 2,
            rms_norm_eps: 2.441_406_3e-10, // 2^-32
            rope_theta: 10_000.0,
            ffn_residual_scale: 0.5,
        }
    }
}

/// Output length of a single stride-2 Conv2d subsampling stage with `k=3, s=2, p=1`.
#[inline]
pub fn subsampling_step_len(len: usize, kernel: usize, stride: usize, padding: usize) -> usize {
    if len + 2 * padding < kernel {
        return 0;
    }
    (len + 2 * padding - kernel) / stride + 1
}

/// Branch-free interior fast-path for a single 2D channel with `k=3, stride=2, pad=1`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn conv2d_plane_3x3_s2_p1(
    xc: &[f32],
    h_in: usize,
    w_in: usize,
    wc: &[f32],
    bias: f32,
    h_out: usize,
    w_out: usize,
    oc: &mut [f32],
) {
    let (w0, w1, w2) = (wc[0], wc[1], wc[2]);
    let (w3, w4, w5) = (wc[3], wc[4], wc[5]);
    let (w6, w7, w8) = (wc[6], wc[7], wc[8]);
    let max_int_w = (w_in.saturating_sub(2) / 2).min(w_out - 1);
    for oh in 0..h_out {
        let ih0 = (oh * 2) as isize - 1;
        let out_row = &mut oc[oh * w_out..(oh + 1) * w_out];
        if ih0 >= 0 && (ih0 as usize + 2) < h_in {
            let r0 = &xc[ih0 as usize * w_in..];
            let r1 = &xc[(ih0 as usize + 1) * w_in..];
            let r2 = &xc[(ih0 as usize + 2) * w_in..];
            out_row[0] =
                bias + r0[0] * w1 + r0[1] * w2 + r1[0] * w4 + r1[1] * w5 + r2[0] * w7 + r2[1] * w8;
            let mut ow = 1usize;
            while ow <= max_int_w {
                let iw = ow * 2 - 1;
                out_row[ow] = bias
                    + (r0[iw] * w0 + r0[iw + 1] * w1 + r0[iw + 2] * w2)
                    + (r1[iw] * w3 + r1[iw + 1] * w4 + r1[iw + 2] * w5)
                    + (r2[iw] * w6 + r2[iw + 1] * w7 + r2[iw + 2] * w8);
                ow += 1;
            }
            while ow < w_out {
                let iw0 = (ow * 2) as isize - 1;
                let mut acc = bias;
                for kx in 0..3isize {
                    let iw = iw0 + kx;
                    if iw >= 0 && (iw as usize) < w_in {
                        let iu = iw as usize;
                        acc += r0[iu] * wc[kx as usize]
                            + r1[iu] * wc[3 + kx as usize]
                            + r2[iu] * wc[6 + kx as usize];
                    }
                }
                out_row[ow] = acc;
                ow += 1;
            }
        } else {
            for (ow, out_val) in out_row.iter_mut().enumerate() {
                let iw0 = (ow * 2) as isize - 1;
                let mut acc = bias;
                for ky in 0..3isize {
                    let ih = ih0 + ky;
                    if ih < 0 || ih as usize >= h_in {
                        continue;
                    }
                    let xrow = &xc[ih as usize * w_in..];
                    let wrow = &wc[ky as usize * 3..];
                    for kx in 0..3isize {
                        let iw = iw0 + kx;
                        if iw >= 0 && (iw as usize) < w_in {
                            acc += xrow[iw as usize] * wrow[kx as usize];
                        }
                    }
                }
                *out_val = acc;
            }
        }
    }
}

/// 2D convolution (full, depthwise, or 1×1 pointwise via `faer` GEMM) over
/// `[C_in, H_in, W_in]` row-major `f32`. Weight layout: `[C_out, C_in / groups, kH, kW]`.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_chw(
    x: &[f32],
    c_in: usize,
    h_in: usize,
    w_in: usize,
    weight: &[f32],
    bias: &[f32],
    c_out: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    padding: usize,
    groups: usize,
    out: &mut [f32],
) {
    let h_out = subsampling_step_len(h_in, kh, stride, padding);
    let w_out = subsampling_step_len(w_in, kw, stride, padding);
    debug_assert_eq!(x.len(), c_in * h_in * w_in);
    debug_assert_eq!(out.len(), c_out * h_out * w_out);

    let c_in_per_g = c_in / groups;
    let c_out_per_g = c_out / groups;
    let out_plane = h_out * w_out;
    if c_out == 0 || out_plane == 0 {
        return;
    }

    if groups == c_in && groups == c_out {
        let in_plane = h_in * w_in;
        let k_plane = kh * kw;
        let fast_3x3_s2_p1 =
            kh == 3 && kw == 3 && stride == 2 && padding == 1 && h_out >= 2 && w_out >= 2;
        let run_ch = |c: usize, oc: &mut [f32]| {
            let wc = &weight[c * k_plane..(c + 1) * k_plane];
            let xc = &x[c * in_plane..(c + 1) * in_plane];
            if fast_3x3_s2_p1 {
                conv2d_plane_3x3_s2_p1(xc, h_in, w_in, wc, bias[c], h_out, w_out, oc);
                return;
            }
            let b = bias[c];
            for oh in 0..h_out {
                let ih0 = (oh * stride) as isize - padding as isize;
                for ow in 0..w_out {
                    let iw0 = (ow * stride) as isize - padding as isize;
                    let mut acc = b;
                    for ky in 0..kh {
                        let ih = ih0 + ky as isize;
                        if ih < 0 || ih as usize >= h_in {
                            continue;
                        }
                        let xrow = &xc[ih as usize * w_in..];
                        let wrow = &wc[ky * kw..];
                        for kx in 0..kw {
                            let iw = iw0 + kx as isize;
                            if iw >= 0 && (iw as usize) < w_in {
                                acc += xrow[iw as usize] * wrow[kx];
                            }
                        }
                    }
                    oc[oh * w_out + ow] = acc;
                }
            }
        };
        if c_out * out_plane * k_plane >= 256 * 1024 {
            out.par_chunks_mut(out_plane)
                .enumerate()
                .for_each(|(c, oc)| run_ch(c, oc));
        } else {
            out.chunks_mut(out_plane)
                .enumerate()
                .for_each(|(c, oc)| run_ch(c, oc));
        }
        return;
    }

    if kh == 1 && kw == 1 && stride == 1 && padding == 0 && groups == 1 {
        // Fast path: 1×1 pointwise Conv2d directly as a faer GEMM over [C, spatial].
        // Row-major W[c_out, c_in] = col-major W^T[c_in, c_out].
        // Row-major X[c_in, spatial] = col-major X^T[spatial, c_in].
        // Row-major OUT[c_out, spatial] = col-major OUT^T[spatial, c_out] = X^T * W^T.
        let spatial = h_in * w_in;
        let wt = MatRef::from_column_major_slice(weight, c_in, c_out);
        let xt = MatRef::from_column_major_slice(x, spatial, c_in);
        let mut ot = MatMut::from_column_major_slice_mut(out, spatial, c_out);
        let par = if c_out * c_in * spatial >= 128 * 1024 {
            Par::rayon(0)
        } else {
            Par::Seq
        };
        matmul(ot.as_mut(), Accum::Replace, xt, wt, 1.0f32, par);
        for oc in 0..c_out {
            let b = bias[oc];
            if b != 0.0 {
                for v in &mut out[oc * spatial..(oc + 1) * spatial] {
                    *v += b;
                }
            }
        }
        return;
    }

    if c_in == 1
        && groups == 1
        && kh == 3
        && kw == 3
        && stride == 2
        && padding == 1
        && h_out >= 2
        && w_out >= 2
    {
        out.par_chunks_mut(out_plane)
            .enumerate()
            .for_each(|(oc, oslice)| {
                conv2d_plane_3x3_s2_p1(
                    x,
                    h_in,
                    w_in,
                    &weight[oc * 9..(oc + 1) * 9],
                    bias[oc],
                    h_out,
                    w_out,
                    oslice,
                );
            });
        return;
    }

    out.par_chunks_mut(out_plane)
        .enumerate()
        .for_each(|(oc, oslice)| {
            let g = oc / c_out_per_g;
            let ic_start = g * c_in_per_g;
            let b = bias[oc];
            for oh in 0..h_out {
                let ih0 = (oh * stride) as isize - padding as isize;
                for ow in 0..w_out {
                    let iw0 = (ow * stride) as isize - padding as isize;
                    let mut acc = b;
                    for ic_local in 0..c_in_per_g {
                        let ic = ic_start + ic_local;
                        let xc = &x[ic * h_in * w_in..];
                        let wc = &weight[(oc * c_in_per_g + ic_local) * kh * kw..];
                        for ky in 0..kh {
                            let ih = ih0 + ky as isize;
                            if ih < 0 || ih as usize >= h_in {
                                continue;
                            }
                            for kx in 0..kw {
                                let iw = iw0 + kx as isize;
                                if iw >= 0 && (iw as usize) < w_in {
                                    acc += xc[ih as usize * w_in + iw as usize] * wc[ky * kw + kx];
                                }
                            }
                        }
                    }
                    oslice[oh * w_out + ow] = acc;
                }
            }
        });
}

/// Depthwise-separable 3-stage Conv2d subsampler (`1 -> C -> C -> C`, 8× downsampling).
pub struct ConvSubsampler {
    pub channels: usize,
    pub kernel: usize,
    pub stride: usize,
    pub conv0_w: Vec<f32>,
    pub conv0_b: Vec<f32>,
    pub conv2_w: Vec<f32>,
    pub conv2_b: Vec<f32>,
    pub conv3_w: Vec<f32>,
    pub conv3_b: Vec<f32>,
    pub conv5_w: Vec<f32>,
    pub conv5_b: Vec<f32>,
    pub conv6_w: Vec<f32>,
    pub conv6_b: Vec<f32>,
    pub out: LinearWeight,
}

impl ConvSubsampler {
    /// Runs subsampling on time-major mel `[t_in, f_in]`, zeroing frames `>= valid_in`
    /// at every stage, and returns `[t3, H_enc]` plus `(t3, valid_t3)`.
    pub fn forward(
        &self,
        backend: &dyn ComputeBackend,
        mel: &[f32],
        t_in: usize,
        f_in: usize,
        valid_in: usize,
        cancel: &CancelToken,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let c = self.channels;
        let k = self.kernel;
        let s = self.stride;
        let p = (k - 1) / 2;

        cancel.check()?;
        let mut x0 = vec![0.0f32; t_in * f_in];
        let v0 = valid_in.min(t_in);
        x0[..v0 * f_in].copy_from_slice(&mel[..v0 * f_in]);

        let mask_time = |buf: &mut [f32], ch: usize, t: usize, f: usize, valid: usize| {
            if valid >= t {
                return;
            }
            for ci in 0..ch {
                let base = ci * t * f;
                buf[base + valid * f..base + t * f].fill(0.0);
            }
        };

        // Stage 0: full Conv2d(1 -> C, k, s, p) + mask + SiLU
        let t1 = subsampling_step_len(t_in, k, s, p);
        let f1 = subsampling_step_len(f_in, k, s, p);
        let v1 = subsampling_step_len(v0, k, s, p);
        let mut h1 = vec![0.0f32; c * t1 * f1];
        conv2d_chw(
            &x0,
            1,
            t_in,
            f_in,
            &self.conv0_w,
            &self.conv0_b,
            c,
            k,
            k,
            s,
            p,
            1,
            &mut h1,
        );
        mask_time(&mut h1, c, t1, f1, v1);
        backend.silu_inplace(&mut h1)?;

        // Stage 1: depthwise (conv2) + mask + pointwise (conv3) + mask + SiLU
        cancel.check()?;
        let t2 = subsampling_step_len(t1, k, s, p);
        let f2 = subsampling_step_len(f1, k, s, p);
        let v2 = subsampling_step_len(v1, k, s, p);
        let mut h2_dw = vec![0.0f32; c * t2 * f2];
        conv2d_chw(
            &h1,
            c,
            t1,
            f1,
            &self.conv2_w,
            &self.conv2_b,
            c,
            k,
            k,
            s,
            p,
            c,
            &mut h2_dw,
        );
        mask_time(&mut h2_dw, c, t2, f2, v2);
        let mut h2 = vec![0.0f32; c * t2 * f2];
        conv2d_chw(
            &h2_dw,
            c,
            t2,
            f2,
            &self.conv3_w,
            &self.conv3_b,
            c,
            1,
            1,
            1,
            0,
            1,
            &mut h2,
        );
        mask_time(&mut h2, c, t2, f2, v2);
        backend.silu_inplace(&mut h2)?;

        // Stage 2: depthwise (conv5) + mask + pointwise (conv6) + mask + SiLU
        cancel.check()?;
        let t3 = subsampling_step_len(t2, k, s, p);
        let f3 = subsampling_step_len(f2, k, s, p);
        let v3 = subsampling_step_len(v2, k, s, p);
        let mut h3_dw = vec![0.0f32; c * t3 * f3];
        conv2d_chw(
            &h2,
            c,
            t2,
            f2,
            &self.conv5_w,
            &self.conv5_b,
            c,
            k,
            k,
            s,
            p,
            c,
            &mut h3_dw,
        );
        mask_time(&mut h3_dw, c, t3, f3, v3);
        let mut h3 = vec![0.0f32; c * t3 * f3];
        conv2d_chw(
            &h3_dw,
            c,
            t3,
            f3,
            &self.conv6_w,
            &self.conv6_b,
            c,
            1,
            1,
            1,
            0,
            1,
            &mut h3,
        );
        mask_time(&mut h3, c, t3, f3, v3);
        backend.silu_inplace(&mut h3)?;

        // Flatten [C, t3, f3] -> [t3, C * f3].
        let flat_dim = c * f3;
        let mut flat = vec![0.0f32; t3 * flat_dim];
        for t in 0..t3 {
            let dst = &mut flat[t * flat_dim..(t + 1) * flat_dim];
            for ch in 0..c {
                let src = &h3[(ch * t3 + t) * f3..(ch * t3 + t + 1) * f3];
                dst[ch * f3..(ch + 1) * f3].copy_from_slice(src);
            }
        }

        let mut proj = vec![0.0f32; t3 * self.out.out_features()];
        backend.linear(&flat, t3, &self.out, &mut proj)?;
        Ok((proj, t3, v3))
    }
}

/// Request-local reusable workspace eliminating per-layer allocations across all Conformer layers.
struct EncoderScratch {
    u: Vec<f32>,
    g: Vec<f32>,
    v_ff: Vec<f32>,
    act: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    attn: Vec<f32>,
    pw1: Vec<f32>,
    glu: Vec<f32>,
    dw: Vec<f32>,
    out: Vec<f32>,
}

impl EncoderScratch {
    fn new(seq_len: usize, hidden: usize, inter: usize) -> Self {
        Self {
            u: vec![0.0; seq_len * hidden],
            g: vec![0.0; seq_len * inter],
            v_ff: vec![0.0; seq_len * inter],
            act: vec![0.0; seq_len * inter],
            q: vec![0.0; seq_len * hidden],
            k: vec![0.0; seq_len * hidden],
            v: vec![0.0; seq_len * hidden],
            qn: vec![0.0; seq_len * hidden],
            kn: vec![0.0; seq_len * hidden],
            attn: vec![0.0; seq_len * hidden],
            pw1: vec![0.0; seq_len * 2 * hidden],
            glu: vec![0.0; seq_len * hidden],
            dw: vec![0.0; seq_len * hidden],
            out: vec![0.0; seq_len * hidden],
        }
    }
}

/// Half-step Macaron SwiGLU feed-forward module.
pub struct MacaronFfn {
    pub norm: Vec<f32>,
    pub gate: LinearWeight,
    pub up: LinearWeight,
    pub down: LinearWeight,
}

impl MacaronFfn {
    fn forward_add_scratch(
        &self,
        backend: &dyn ComputeBackend,
        h: &mut [f32],
        seq_len: usize,
        hidden: usize,
        eps: f32,
        residual_scale: f32,
        sc: &mut EncoderScratch,
    ) -> Result<()> {
        backend.rms_norm(h, seq_len, hidden, &self.norm, eps, &mut sc.u)?;
        backend.linear(&sc.u, seq_len, &self.gate, &mut sc.g)?;
        backend.linear(&sc.u, seq_len, &self.up, &mut sc.v_ff)?;
        backend.swiglu(&sc.g, &sc.v_ff, &mut sc.act)?;
        backend.linear(&sc.act, seq_len, &self.down, &mut sc.out)?;
        for (dst, &src) in h.iter_mut().zip(sc.out.iter()) {
            *dst += residual_scale * src;
        }
        Ok(())
    }
}

/// Bidirectional self-attention with per-head QK RMSNorm and NeoX RoPE.
pub struct QkNormSelfAttention {
    pub norm: Vec<f32>,
    pub q: LinearWeight,
    pub k: LinearWeight,
    pub v: LinearWeight,
    pub o: LinearWeight,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

impl QkNormSelfAttention {
    #[allow(clippy::too_many_arguments)]
    fn forward_add_scratch(
        &self,
        backend: &dyn ComputeBackend,
        h: &mut [f32],
        seq_len: usize,
        valid_len: usize,
        hidden: usize,
        n_heads: usize,
        head_dim: usize,
        eps: f32,
        rope_theta: f32,
        sc: &mut EncoderScratch,
    ) -> Result<()> {
        backend.rms_norm(h, seq_len, hidden, &self.norm, eps, &mut sc.u)?;
        backend.linear(&sc.u, seq_len, &self.q, &mut sc.q)?;
        backend.linear(&sc.u, seq_len, &self.k, &mut sc.k)?;
        backend.linear(&sc.u, seq_len, &self.v, &mut sc.v)?;

        backend.rms_norm(
            &sc.q,
            seq_len * n_heads,
            head_dim,
            &self.q_norm,
            eps,
            &mut sc.qn,
        )?;
        backend.rms_norm(
            &sc.k,
            seq_len * n_heads,
            head_dim,
            &self.k_norm,
            eps,
            &mut sc.kn,
        )?;

        backend.rope_neox(&mut sc.qn, seq_len, n_heads, head_dim, 0, rope_theta)?;
        backend.rope_neox(&mut sc.kn, seq_len, n_heads, head_dim, 0, rope_theta)?;

        backend.attention_gqa(
            &sc.qn,
            &sc.kn,
            &sc.v,
            seq_len,
            seq_len,
            n_heads,
            n_heads,
            head_dim,
            false,
            0,
            Some(valid_len),
            &mut sc.attn,
        )?;
        backend.linear(&sc.attn, seq_len, &self.o, &mut sc.out)?;
        for (dst, &src) in h.iter_mut().zip(sc.out.iter()) {
            *dst += src;
        }
        Ok(())
    }
}

/// Conformer convolution module with BatchNorm1d folded into depthwise Conv1d at load time.
pub struct ConformerConvModule {
    pub norm: Vec<f32>,
    pub pw1: LinearWeight,
    pub dw_weight: Vec<f32>,
    pub dw_bias: Vec<f32>,
    pub kernel_size: usize,
    pub pw2: LinearWeight,
}

impl ConformerConvModule {
    /// Folds BatchNorm1d `(weight, bias, mean, var)` into depthwise Conv1d `(dw_w, dw_b)`:
    /// `scale = g / sqrt(var + 1e-5)`, `shift = b - mean * scale`,
    /// `w' = dw_w * scale`, `b' = dw_b * scale + shift`.
    #[allow(clippy::too_many_arguments)]
    pub fn fold_batch_norm(
        dw_w: &[f32],
        dw_b: &[f32],
        bn_w: &[f32],
        bn_b: &[f32],
        bn_mean: &[f32],
        bn_var: &[f32],
        channels: usize,
        kernel_size: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        assert_eq!(dw_w.len(), channels * kernel_size);
        assert_eq!(dw_b.len(), channels);
        assert_eq!(bn_w.len(), channels);
        assert_eq!(bn_b.len(), channels);
        assert_eq!(bn_mean.len(), channels);
        assert_eq!(bn_var.len(), channels);
        let mut folded_w = vec![0.0f32; channels * kernel_size];
        let mut folded_b = vec![0.0f32; channels];
        for c in 0..channels {
            let scale = bn_w[c] / (bn_var[c] + 1e-5).sqrt();
            let shift = bn_b[c] - bn_mean[c] * scale;
            folded_b[c] = dw_b[c] * scale + shift;
            for k in 0..kernel_size {
                folded_w[c * kernel_size + k] = dw_w[c * kernel_size + k] * scale;
            }
        }
        (folded_w, folded_b)
    }

    fn forward_add_scratch(
        &self,
        backend: &dyn ComputeBackend,
        h: &mut [f32],
        seq_len: usize,
        valid_len: usize,
        hidden: usize,
        eps: f32,
        sc: &mut EncoderScratch,
    ) -> Result<()> {
        backend.rms_norm(h, seq_len, hidden, &self.norm, eps, &mut sc.u)?;
        backend.linear(&sc.u, seq_len, &self.pw1, &mut sc.pw1)?;
        backend.glu_sigmoid(&sc.pw1, seq_len, hidden, &mut sc.glu)?;
        if valid_len < seq_len {
            sc.glu[valid_len * hidden..].fill(0.0);
        }
        backend.depthwise_conv1d_time_major(
            &sc.glu,
            seq_len,
            hidden,
            &self.dw_weight,
            &self.dw_bias,
            self.kernel_size,
            (self.kernel_size - 1) / 2,
            true,
            &mut sc.dw,
        )?;
        backend.linear(&sc.dw, seq_len, &self.pw2, &mut sc.out)?;
        for (dst, &src) in h.iter_mut().zip(sc.out.iter()) {
            *dst += src;
        }
        Ok(())
    }
}

/// One full Macaron FastConformer encoder layer.
pub struct FastConformerLayer {
    pub ffn1: MacaronFfn,
    pub attn: QkNormSelfAttention,
    pub conv: ConformerConvModule,
    pub ffn2: MacaronFfn,
}

/// Complete Cohere2-variant FastConformer encoder stack with optional intermediate layer taps.
pub struct FastConformerEncoder {
    pub config: FastConformerConfig,
    pub subsampler: ConvSubsampler,
    pub layers: Vec<FastConformerLayer>,
    pub final_norm: Vec<f32>,
}

/// Output of running [`FastConformerEncoder`].
pub struct FastConformerOutput {
    /// Final normalized encoder states `[n_frames, hidden_size]`.
    pub hidden: Vec<f32>,
    pub n_frames: usize,
    pub valid_frames: usize,
    /// Optional raw hidden states captured after requested layer indices.
    pub tapped: Vec<(usize, Vec<f32>)>,
}

impl FastConformerEncoder {
    pub fn forward(
        &self,
        backend: &dyn ComputeBackend,
        mel: &[f32],
        t_in: usize,
        valid_in: usize,
        tap_layers: &[usize],
        cancel: &CancelToken,
    ) -> Result<FastConformerOutput> {
        let cfg = &self.config;
        cancel.check()?;
        let (mut h, n_frames, valid_frames) = self
            .subsampler
            .forward(backend, mel, t_in, cfg.n_mels, valid_in, cancel)?;

        let mut sc = EncoderScratch::new(n_frames, cfg.hidden_size, cfg.intermediate_size);
        let mut tapped = Vec::with_capacity(tap_layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            cancel.check()?;
            layer.ffn1.forward_add_scratch(
                backend,
                &mut h,
                n_frames,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                cfg.ffn_residual_scale,
                &mut sc,
            )?;
            layer.attn.forward_add_scratch(
                backend,
                &mut h,
                n_frames,
                valid_frames,
                cfg.hidden_size,
                cfg.num_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
                cfg.rope_theta,
                &mut sc,
            )?;
            layer.conv.forward_add_scratch(
                backend,
                &mut h,
                n_frames,
                valid_frames,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                &mut sc,
            )?;
            layer.ffn2.forward_add_scratch(
                backend,
                &mut h,
                n_frames,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                cfg.ffn_residual_scale,
                &mut sc,
            )?;
            if tap_layers.contains(&i) {
                tapped.push((i, h.clone()));
            }
        }

        let mut normed = vec![0.0f32; n_frames * cfg.hidden_size];
        backend.rms_norm(
            &h,
            n_frames,
            cfg.hidden_size,
            &self.final_norm,
            cfg.rms_norm_eps,
            &mut normed,
        )?;
        Ok(FastConformerOutput {
            hidden: normed,
            n_frames,
            valid_frames,
            tapped,
        })
    }
}
