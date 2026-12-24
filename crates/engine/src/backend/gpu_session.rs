//! Device-resident CubeCL GPU execution engine for Starling.
//!
//! Solves the per-call H2D/D2H bottleneck by keeping all model weights, intermediate
//! activations, cross-KV/self-KV caches, and argmax reductions **resident on the GPU**:
//! - Weights are uploaded once at load time (packed `BF16` -> `u32` pairs for 2× less
//!   VRAM bandwidth, or packed `Q8_0` -> `u32` quads for 4× less VRAM bandwidth).
//! - Multi-row projections use **64×64 register-tiled GEMMs** (4×4 outputs per thread,
//!   16×16=256 threads/cube) with **fused bias + optional scaled residual add**.
//! - Single-token decode projections use **wave-cooperative GEMV kernels** and
//!   on-device `argmax` returning only **4 bytes (`u32`)** per generated token.
//! - All encoder layers (24/48) and decoder layers (4/8) dispatch asynchronously
//!   into one GPU stream with zero host round-trips between layers.

use crate::backend::GpuQuantPolicy;
use crate::cohere2::decoder::Cohere2Decoder;
use crate::conformer::FastConformerEncoder;
use crate::tensor::{LinearWeight, PackedWeightData};
use crate::{CancelToken, EngineError, Result};
use cubecl::calculate_cube_count_elemwise;
use cubecl::prelude::*;
use cubecl::server::Handle;

const ELEMWISE_BLOCK: usize = 256;
const REG_TILE_M: usize = 64;
const REG_TILE_M_SMALL: usize = 32;
const REG_TILE_N: usize = 64;
const GEMV_BLOCK: usize = 64; // Fallback shared-memory block size.
const GEMV_ROWS_PER_CUBE: usize = 4;

/// Returns the fixed hardware subgroup (plane) size (32, 64, or 128) when subgroup ops
/// are guaranteed available and uniform across the device.
pub fn fixed_plane_size(client: &Client) -> Option<u32> {
    let props = client.properties();
    let has_ops = props.features.plane.contains(cubecl::features::Plane::Ops);
    let min_p = props.hardware.plane_size_min;
    let max_p = props.hardware.plane_size_max;
    if has_ops && min_p == max_p && matches!(min_p, 32 | 64 | 128) {
        Some(min_p)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Device-resident GPU weight representations
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub enum GpuWeightKind {
    F32(Handle),
    /// Two `f16` weights packed per `u32` (row-major `[N, K]` for decoder GEMV / embed).
    PackedF16(Handle),
    /// Two `bf16` weights packed per `u32` (lo 16 bits = even k, hi 16 bits = odd k).
    /// Requires `in_features % 2 == 0`.
    PackedBf16(Handle),
    /// Four `i8` values packed per `u32` + pre-decoded `f32` block scales (32 elems/block).
    /// Row-major `[N, K]` for decoder GEMV / embed; requires `in_features % 32 == 0`.
    PackedQ8_0 {
        scales: Handle,
        qs_u32: Handle,
    },
    /// Eight `u4` nibbles (biased by +8) packed consecutively per `u32` + `f32` block scales
    /// (32 elems/block). Row-major `[N, K]` for decoder GEMV / small-M GEMM / embed;
    /// requires `in_features % 32 == 0`.
    PackedQ4_0 {
        scales: Handle,
        qs_u32: Handle,
    },
    /// Transposed `[K, N]` native IEEE `f16` for coalesced `vec4<f16>` encoder GEMM.
    /// Requires `in_features % 16 == 0` and `out_features % 4 == 0`.
    PackedF16Wt(Handle),
    /// Transposed `Q8_0`: `scales_f16` `[K/32, N]` (f16) + `qs_u32` `[K/4, N]` (4×i8/u32).
    /// Requires `in_features % 32 == 0` and `out_features % 4 == 0`.
    PackedQ8_0Wt {
        scales_f16: Handle,
        qs_u32: Handle,
    },
    /// Transposed `Q4_0`: `scales_f16` `[K/32, N]` (f16) + `qs_u32` `[K/8, N]` (8×u4/u32).
    /// Requires `in_features % 32 == 0` and `out_features % 4 == 0`.
    PackedQ4_0Wt {
        scales_f16: Handle,
        qs_u32: Handle,
    },
}

/// A linear weight matrix uploaded once to GPU VRAM with optional bias.
#[derive(Clone)]
pub struct GpuWeight {
    pub out_features: usize,
    pub in_features: usize,
    pub kind: GpuWeightKind,
    pub bias: Option<Handle>,
}

impl GpuWeight {
    /// Uploads a [`LinearWeight`] to GPU VRAM once using the default [`GpuQuantPolicy`]
    /// for encoder/general projections.
    pub fn upload(client: &Client, w: &LinearWeight) -> Result<Self> {
        Self::upload_with_policy(client, w, GpuQuantPolicy::default(), false)
    }

    /// Uploads a [`LinearWeight`] using an explicit [`GpuQuantPolicy`] and role
    /// (`is_decoder` enables `Q8_0` quantization under [`GpuQuantPolicy::HybridF16EncQ8Dec`]).
    pub fn upload_with_policy(
        client: &Client,
        w: &LinearWeight,
        policy: GpuQuantPolicy,
        is_decoder: bool,
    ) -> Result<Self> {
        Self::upload_with_cache(client, w, policy, is_decoder, None)
    }

    /// Uploads a [`LinearWeight`], optionally recording the repacked payload into
    /// a [`super::weight_cache::WeightCacheBuilder`] for fast mmap'd warm reloads.
    pub fn upload_with_cache(
        client: &Client,
        w: &LinearWeight,
        policy: GpuQuantPolicy,
        is_decoder: bool,
        cache_builder: Option<&mut super::weight_cache::WeightCacheBuilder>,
    ) -> Result<Self> {
        let out_features = w.out_features();
        let in_features = w.in_features();
        let allow_q8 = matches!(policy, GpuQuantPolicy::AllQ8_0)
            || (is_decoder && matches!(policy, GpuQuantPolicy::HybridF16EncQ8Dec));
        let allow_q4_dec = is_decoder && matches!(policy, GpuQuantPolicy::HybridF16EncQ4Dec);
        let has_f16_vec4 = super::gpu_fast_gemm::supports_f16(client)
            && super::gpu_fast_gemm::supports_vec4_u32(client);
        let use_f16 =
            policy != GpuQuantPolicy::Bf16 && has_f16_vec4 && in_features.is_multiple_of(8);
        let use_wt_f16 = !is_decoder
            && policy != GpuQuantPolicy::Bf16
            && has_f16_vec4
            && in_features.is_multiple_of(16)
            && out_features.is_multiple_of(4);
        let use_wt_q = !is_decoder
            && has_f16_vec4
            && in_features.is_multiple_of(32)
            && out_features.is_multiple_of(4);

        let pack_bf16_as_f16 = |v: &[u16]| -> Option<Vec<u32>> {
            use rayon::prelude::*;
            let pairs_len = v.len() / 2;
            let mut packed = vec![0u32; pairs_len];
            let ok = std::sync::atomic::AtomicBool::new(true);
            packed
                .par_chunks_mut(16_384)
                .enumerate()
                .for_each(|(ci, dst)| {
                    if !ok.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let start = ci * 16_384 * 2;
                    for (j, out_word) in dst.iter_mut().enumerate() {
                        let a = half::bf16::from_bits(v[start + j * 2]).to_f32();
                        let b = half::bf16::from_bits(v[start + j * 2 + 1]).to_f32();
                        if !a.is_finite()
                            || !b.is_finite()
                            || a.abs() > 65000.0
                            || b.abs() > 65000.0
                        {
                            ok.store(false, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                        let h0 = half::f16::from_f32(a).to_bits() as u32;
                        let h1 = half::f16::from_f32(b).to_bits() as u32;
                        *out_word = h0 | (h1 << 16);
                    }
                });
            ok.load(std::sync::atomic::Ordering::Relaxed)
                .then_some(packed)
        };

        let pack_bf16_as_f16_wt = |v: &[u16]| -> Option<Vec<u16>> {
            use rayon::prelude::*;
            let mut wt = vec![0u16; in_features * out_features];
            let ok = std::sync::atomic::AtomicBool::new(true);
            wt.par_chunks_exact_mut(out_features)
                .enumerate()
                .for_each(|(k, dst_row)| {
                    if !ok.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    for (n, dst) in dst_row.iter_mut().enumerate() {
                        let a = half::bf16::from_bits(v[n * in_features + k]).to_f32();
                        if !a.is_finite() || a.abs() > 65000.0 {
                            ok.store(false, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                        *dst = half::f16::from_f32(a).to_bits();
                    }
                });
            ok.load(std::sync::atomic::Ordering::Relaxed).then_some(wt)
        };

        let pack_f16_wt = |v: &[u16]| -> Vec<u16> {
            use rayon::prelude::*;
            let mut wt = vec![0u16; in_features * out_features];
            wt.par_chunks_exact_mut(out_features)
                .enumerate()
                .for_each(|(k, dst_row)| {
                    for (n, dst) in dst_row.iter_mut().enumerate() {
                        *dst = v[n * in_features + k];
                    }
                });
            wt
        };

        let pack_q8_wt = |scales: &[f32], qs: &[i8], bpr: usize| -> (Vec<u16>, Vec<u32>) {
            use rayon::prelude::*;
            let mut scales_f16 = vec![0u16; bpr * out_features];
            scales_f16
                .par_chunks_exact_mut(out_features)
                .enumerate()
                .for_each(|(blk, dst_row)| {
                    for (n, dst) in dst_row.iter_mut().enumerate() {
                        *dst = half::f16::from_f32(scales[n * bpr + blk]).to_bits();
                    }
                });
            let k_quads = in_features / 4;
            let mut qs_u32 = vec![0u32; k_quads * out_features];
            qs_u32
                .par_chunks_exact_mut(out_features)
                .enumerate()
                .for_each(|(k4, dst_row)| {
                    let k0 = k4 * 4;
                    for (n, dst) in dst_row.iter_mut().enumerate() {
                        let base = n * in_features + k0;
                        *dst = (qs[base] as u8 as u32)
                            | ((qs[base + 1] as u8 as u32) << 8)
                            | ((qs[base + 2] as u8 as u32) << 16)
                            | ((qs[base + 3] as u8 as u32) << 24);
                    }
                });
            (scales_f16, qs_u32)
        };

        let pack_q4_wt = |scales: &[f32], qs: &[u8], bpr: usize| -> (Vec<u16>, Vec<u32>) {
            use rayon::prelude::*;
            let mut scales_f16 = vec![0u16; bpr * out_features];
            scales_f16
                .par_chunks_exact_mut(out_features)
                .enumerate()
                .for_each(|(blk, dst_row)| {
                    for (n, dst) in dst_row.iter_mut().enumerate() {
                        *dst = half::f16::from_f32(scales[n * bpr + blk]).to_bits();
                    }
                });
            let k_octs = in_features / 8;
            let mut qs_u32 = vec![0u32; k_octs * out_features];
            qs_u32
                .par_chunks_exact_mut(out_features)
                .enumerate()
                .for_each(|(k8, dst_row)| {
                    let blk = k8 / 4;
                    let sub = k8 % 4;
                    // GGUF Q4_0 split-half nibble order:
                    // sub 0 -> lo nibbles of bytes 0..8, sub 1 -> lo nibbles of bytes 8..16,
                    // sub 2 -> hi nibbles of bytes 0..8, sub 3 -> hi nibbles of bytes 8..16.
                    let byte_off = (sub & 1) * 8;
                    let nib_shift = (sub >> 1) * 4;
                    for (n, dst) in dst_row.iter_mut().enumerate() {
                        let blk_base = (n * bpr + blk) * 16 + byte_off;
                        let mut word = 0u32;
                        for j in 0..8usize {
                            let nib = ((qs[blk_base + j] >> nib_shift) & 0x0F) as u32;
                            word |= nib << (j * 4);
                        }
                        *dst = word;
                    }
                });
            (scales_f16, qs_u32)
        };

        let pack_q4_row_major = |qs: &[u8], bpr: usize| -> Vec<u32> {
            use rayon::prelude::*;
            let k_octs = in_features / 8;
            let mut packed = vec![0u32; out_features * k_octs];
            packed
                .par_chunks_exact_mut(k_octs)
                .enumerate()
                .for_each(|(n, dst_row)| {
                    for blk in 0..bpr {
                        let base = (n * bpr + blk) * 16;
                        let mut w0 = 0u32;
                        let mut w1 = 0u32;
                        let mut w2 = 0u32;
                        let mut w3 = 0u32;
                        for j in 0..8usize {
                            let b_lo = qs[base + j];
                            let b_hi = qs[base + 8 + j];
                            let sh = (j as u32) * 4;
                            w0 |= ((b_lo & 0x0F) as u32) << sh;
                            w1 |= ((b_hi & 0x0F) as u32) << sh;
                            w2 |= (((b_lo >> 4) & 0x0F) as u32) << sh;
                            w3 |= (((b_hi >> 4) & 0x0F) as u32) << sh;
                        }
                        dst_row[blk * 4] = w0;
                        dst_row[blk * 4 + 1] = w1;
                        dst_row[blk * 4 + 2] = w2;
                        dst_row[blk * 4 + 3] = w3;
                    }
                });
            packed
        };

        let mut cache_builder = cache_builder;
        let mut record = |ckind: super::weight_cache::CachedWeightKind,
                          primary: &[u8],
                          secondary: Option<&[u8]>,
                          bias: Option<&[f32]>| {
            if let Some(builder) = cache_builder.as_deref_mut() {
                if let Err(err) = builder.push_slice(
                    ckind,
                    out_features,
                    in_features,
                    primary,
                    secondary,
                    bias.map(f32::as_bytes),
                ) {
                    eprintln!("starling-engine: disabling GPU weight cache write ({err})");
                    cache_builder = None;
                }
            }
        };

        let kind = match w.data() {
            PackedWeightData::Q4_0 {
                scales,
                qs,
                blocks_per_row,
            } if use_wt_q => {
                let (scales_f16, qs_u32) = pack_q4_wt(scales, qs, *blocks_per_row);
                let qs_bytes = u32::as_bytes(&qs_u32);
                let sc_bytes = u16::as_bytes(&scales_f16);
                record(
                    super::weight_cache::CachedWeightKind::PackedQ4_0Wt,
                    qs_bytes,
                    Some(sc_bytes),
                    w.bias(),
                );
                GpuWeightKind::PackedQ4_0Wt {
                    scales_f16: client.create_from_slice(sc_bytes),
                    qs_u32: client.create_from_slice(qs_bytes),
                }
            }
            PackedWeightData::Q4_0 {
                scales,
                qs,
                blocks_per_row,
            } if in_features.is_multiple_of(32) => {
                let packed = pack_q4_row_major(qs, *blocks_per_row);
                let qs_bytes = u32::as_bytes(&packed);
                let scale_bytes = f32::as_bytes(scales);
                record(
                    super::weight_cache::CachedWeightKind::PackedQ4_0,
                    qs_bytes,
                    Some(scale_bytes),
                    w.bias(),
                );
                GpuWeightKind::PackedQ4_0 {
                    scales: client.create_from_slice(scale_bytes),
                    qs_u32: client.create_from_slice(qs_bytes),
                }
            }
            _ if allow_q4_dec && in_features.is_multiple_of(32) => {
                let q = w.quantize_q4_0()?;
                let PackedWeightData::Q4_0 {
                    scales,
                    qs,
                    blocks_per_row,
                } = q.data()
                else {
                    unreachable!()
                };
                let packed = pack_q4_row_major(qs, *blocks_per_row);
                let qs_bytes = u32::as_bytes(&packed);
                let scale_bytes = f32::as_bytes(scales);
                record(
                    super::weight_cache::CachedWeightKind::PackedQ4_0,
                    qs_bytes,
                    Some(scale_bytes),
                    w.bias(),
                );
                GpuWeightKind::PackedQ4_0 {
                    scales: client.create_from_slice(scale_bytes),
                    qs_u32: client.create_from_slice(qs_bytes),
                }
            }
            PackedWeightData::Q8_0 {
                scales,
                qs,
                blocks_per_row,
            } if use_wt_q => {
                let (scales_f16, qs_u32) = pack_q8_wt(scales, qs, *blocks_per_row);
                let qs_bytes = u32::as_bytes(&qs_u32);
                let sc_bytes = u16::as_bytes(&scales_f16);
                record(
                    super::weight_cache::CachedWeightKind::PackedQ8_0Wt,
                    qs_bytes,
                    Some(sc_bytes),
                    w.bias(),
                );
                GpuWeightKind::PackedQ8_0Wt {
                    scales_f16: client.create_from_slice(sc_bytes),
                    qs_u32: client.create_from_slice(qs_bytes),
                }
            }
            PackedWeightData::Bf16(_) if allow_q8 && in_features.is_multiple_of(32) => {
                let q = w.quantize_q8_0()?;
                let PackedWeightData::Q8_0 {
                    scales,
                    qs,
                    blocks_per_row,
                } = q.data()
                else {
                    unreachable!()
                };
                if use_wt_q {
                    let (scales_f16, qs_u32) = pack_q8_wt(scales, qs, *blocks_per_row);
                    let qs_bytes = u32::as_bytes(&qs_u32);
                    let sc_bytes = u16::as_bytes(&scales_f16);
                    record(
                        super::weight_cache::CachedWeightKind::PackedQ8_0Wt,
                        qs_bytes,
                        Some(sc_bytes),
                        w.bias(),
                    );
                    GpuWeightKind::PackedQ8_0Wt {
                        scales_f16: client.create_from_slice(sc_bytes),
                        qs_u32: client.create_from_slice(qs_bytes),
                    }
                } else {
                    let mut packed = Vec::with_capacity(qs.len() / 4);
                    for quad in qs.chunks_exact(4) {
                        packed.push(
                            (quad[0] as u8 as u32)
                                | ((quad[1] as u8 as u32) << 8)
                                | ((quad[2] as u8 as u32) << 16)
                                | ((quad[3] as u8 as u32) << 24),
                        );
                    }
                    let qs_bytes = u32::as_bytes(&packed);
                    let scale_bytes = f32::as_bytes(scales);
                    record(
                        super::weight_cache::CachedWeightKind::PackedQ8_0,
                        qs_bytes,
                        Some(scale_bytes),
                        w.bias(),
                    );
                    GpuWeightKind::PackedQ8_0 {
                        scales: client.create_from_slice(scale_bytes),
                        qs_u32: client.create_from_slice(qs_bytes),
                    }
                }
            }
            PackedWeightData::Bf16(v) if use_wt_f16 => {
                if let Some(wt) = pack_bf16_as_f16_wt(v) {
                    let bytes = u16::as_bytes(&wt);
                    record(
                        super::weight_cache::CachedWeightKind::PackedF16Wt,
                        bytes,
                        None,
                        w.bias(),
                    );
                    GpuWeightKind::PackedF16Wt(client.create_from_slice(bytes))
                } else {
                    let mut packed = Vec::with_capacity(v.len() / 2);
                    for pair in v.chunks_exact(2) {
                        packed.push((pair[0] as u32) | ((pair[1] as u32) << 16));
                    }
                    let bytes = u32::as_bytes(&packed);
                    record(
                        super::weight_cache::CachedWeightKind::PackedBf16,
                        bytes,
                        None,
                        w.bias(),
                    );
                    GpuWeightKind::PackedBf16(client.create_from_slice(bytes))
                }
            }
            PackedWeightData::F16(v) if use_wt_f16 => {
                let wt = pack_f16_wt(v);
                let bytes = u16::as_bytes(&wt);
                record(
                    super::weight_cache::CachedWeightKind::PackedF16Wt,
                    bytes,
                    None,
                    w.bias(),
                );
                GpuWeightKind::PackedF16Wt(client.create_from_slice(bytes))
            }
            PackedWeightData::Bf16(v) if use_f16 => {
                if let Some(packed) = pack_bf16_as_f16(v) {
                    let bytes = u32::as_bytes(&packed);
                    record(
                        super::weight_cache::CachedWeightKind::PackedF16,
                        bytes,
                        None,
                        w.bias(),
                    );
                    GpuWeightKind::PackedF16(client.create_from_slice(bytes))
                } else {
                    let mut packed = Vec::with_capacity(v.len() / 2);
                    for pair in v.chunks_exact(2) {
                        packed.push((pair[0] as u32) | ((pair[1] as u32) << 16));
                    }
                    let bytes = u32::as_bytes(&packed);
                    record(
                        super::weight_cache::CachedWeightKind::PackedBf16,
                        bytes,
                        None,
                        w.bias(),
                    );
                    GpuWeightKind::PackedBf16(client.create_from_slice(bytes))
                }
            }
            PackedWeightData::F16(v) if use_f16 => {
                let mut packed = Vec::with_capacity(v.len() / 2);
                for pair in v.chunks_exact(2) {
                    packed.push((pair[0] as u32) | ((pair[1] as u32) << 16));
                }
                let bytes = u32::as_bytes(&packed);
                record(
                    super::weight_cache::CachedWeightKind::PackedF16,
                    bytes,
                    None,
                    w.bias(),
                );
                GpuWeightKind::PackedF16(client.create_from_slice(bytes))
            }
            PackedWeightData::F32(v) => {
                let bytes = f32::as_bytes(v);
                record(
                    super::weight_cache::CachedWeightKind::F32,
                    bytes,
                    None,
                    w.bias(),
                );
                GpuWeightKind::F32(client.create_from_slice(bytes))
            }
            PackedWeightData::Bf16(v) if in_features.is_multiple_of(2) => {
                let mut packed = Vec::with_capacity(v.len() / 2);
                for pair in v.chunks_exact(2) {
                    packed.push((pair[0] as u32) | ((pair[1] as u32) << 16));
                }
                let bytes = u32::as_bytes(&packed);
                record(
                    super::weight_cache::CachedWeightKind::PackedBf16,
                    bytes,
                    None,
                    w.bias(),
                );
                GpuWeightKind::PackedBf16(client.create_from_slice(bytes))
            }
            PackedWeightData::Q8_0 { scales, qs, .. } if in_features.is_multiple_of(32) => {
                let mut packed = Vec::with_capacity(qs.len() / 4);
                for quad in qs.chunks_exact(4) {
                    let word = (quad[0] as u8 as u32)
                        | ((quad[1] as u8 as u32) << 8)
                        | ((quad[2] as u8 as u32) << 16)
                        | ((quad[3] as u8 as u32) << 24);
                    packed.push(word);
                }
                let qs_bytes = u32::as_bytes(&packed);
                let scale_bytes = f32::as_bytes(scales);
                record(
                    super::weight_cache::CachedWeightKind::PackedQ8_0,
                    qs_bytes,
                    Some(scale_bytes),
                    w.bias(),
                );
                GpuWeightKind::PackedQ8_0 {
                    scales: client.create_from_slice(scale_bytes),
                    qs_u32: client.create_from_slice(qs_bytes),
                }
            }
            _ => {
                // Odd inner/outer dims or GPUs without native f16 fall back to dense F32.
                let f = w.to_f32_row_major()?;
                let bytes = f32::as_bytes(&f);
                record(
                    super::weight_cache::CachedWeightKind::F32,
                    bytes,
                    None,
                    w.bias(),
                );
                GpuWeightKind::F32(client.create_from_slice(bytes))
            }
        };
        let bias = w.bias().map(|b| client.create_from_slice(f32::as_bytes(b)));
        Ok(Self {
            out_features,
            in_features,
            kind,
            bias,
        })
    }

    /// Uploads a [`LinearWeight`] directly from a validated mmap'd cache entry.
    pub fn upload_from_cache_entry(
        client: &Client,
        entry: &super::weight_cache::WeightCacheEntry,
        primary: &[u8],
        secondary: Option<&[u8]>,
        bias: Option<&[u8]>,
    ) -> Option<Self> {
        let kind = match entry.kind {
            super::weight_cache::CachedWeightKind::F32 => {
                GpuWeightKind::F32(client.create_from_slice(primary))
            }
            super::weight_cache::CachedWeightKind::PackedF16 => {
                GpuWeightKind::PackedF16(client.create_from_slice(primary))
            }
            super::weight_cache::CachedWeightKind::PackedBf16 => {
                GpuWeightKind::PackedBf16(client.create_from_slice(primary))
            }
            super::weight_cache::CachedWeightKind::PackedQ8_0 => GpuWeightKind::PackedQ8_0 {
                scales: client.create_from_slice(secondary?),
                qs_u32: client.create_from_slice(primary),
            },
            super::weight_cache::CachedWeightKind::PackedQ4_0 => GpuWeightKind::PackedQ4_0 {
                scales: client.create_from_slice(secondary?),
                qs_u32: client.create_from_slice(primary),
            },
            super::weight_cache::CachedWeightKind::PackedF16Wt => {
                GpuWeightKind::PackedF16Wt(client.create_from_slice(primary))
            }
            super::weight_cache::CachedWeightKind::PackedQ8_0Wt => GpuWeightKind::PackedQ8_0Wt {
                scales_f16: client.create_from_slice(secondary?),
                qs_u32: client.create_from_slice(primary),
            },
            super::weight_cache::CachedWeightKind::PackedQ4_0Wt => GpuWeightKind::PackedQ4_0Wt {
                scales_f16: client.create_from_slice(secondary?),
                qs_u32: client.create_from_slice(primary),
            },
        };
        let bias_handle = bias.map(|b| client.create_from_slice(b));
        Some(Self {
            out_features: entry.out_features as usize,
            in_features: entry.in_features as usize,
            kind,
            bias: bias_handle,
        })
    }

    /// Approximate VRAM bytes held by this weight matrix.
    pub fn vram_bytes(&self) -> usize {
        let elems = self.out_features * self.in_features;
        let w_bytes = match self.kind {
            GpuWeightKind::F32(_) => elems * 4,
            GpuWeightKind::PackedF16(_)
            | GpuWeightKind::PackedBf16(_)
            | GpuWeightKind::PackedF16Wt(_) => elems * 2,
            GpuWeightKind::PackedQ8_0 { .. } => elems + (elems / 32) * 4,
            GpuWeightKind::PackedQ4_0 { .. } => elems / 2 + (elems / 32) * 4,
            GpuWeightKind::PackedQ8_0Wt { .. } => elems + (elems / 32) * 2,
            GpuWeightKind::PackedQ4_0Wt { .. } => elems / 2 + (elems / 32) * 2,
        };
        let b_bytes = self.bias.as_ref().map_or(0, |_| self.out_features * 4);
        w_bytes + b_bytes
    }
}

// ---------------------------------------------------------------------------
// Register-tiled 64x64 GEMM kernels (4x4 outputs per thread, 256 threads/cube)
// ---------------------------------------------------------------------------

/// High-throughput F32 GEMM: `out = x @ W^T + bias` (or `out += res_scale * (x @ W^T + bias)`).
#[cube(launch_unchecked)]
pub fn gemm_f32_reg64_kernel(
    x: &[f32],
    w: &[f32],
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
    let ty = tid / 16usize; // 0..16
    let tx = tid % 16usize; // 0..16
    let base_m = CUBE_POS_Y as usize * 64usize;
    let base_n = CUBE_POS_X as usize * 64usize;
    let m_u = rows as usize;
    let k_u = k_dim as usize;
    let n_u = n_dim as usize;

    // Shared tiles stored transposed along K for bank-conflict-free 4-wide reads:
    // sm_x: [BK=16, BM=64+1], sm_w: [BK=16, BN=64+1]
    let mut sm_x: Shared<[f32]> = Shared::new_slice(16usize * 65usize);
    let mut sm_w: Shared<[f32]> = Shared::new_slice(16usize * 65usize);

    // 4x4 register accumulator tile.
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

    let num_kt = k_dim.div_ceil(16u32);
    let mut kt = 0u32;
    while kt < num_kt {
        let k0 = (kt * 16u32) as usize;
        // Each of the 256 threads cooperatively loads 4 floats of x and 4 floats of w.
        // Coalesced mapping: 16 threads along K, 16 rows per pass x 4 passes = 64 rows.
        let mut pass = 0u32;
        while pass < 4u32 {
            let local_r = (pass * 16u32) as usize + ty;
            let gx_r = base_m + local_r;
            let gk = k0 + tx;
            let xv = if gx_r < m_u && gk < k_u {
                x[gx_r * k_u + gk]
            } else {
                0.0f32
            };
            sm_x[tx * 65usize + local_r] = xv;

            let gw_r = base_n + local_r;
            let wv = if gw_r < n_u && gk < k_u {
                w[gw_r * k_u + gk]
            } else {
                0.0f32
            };
            sm_w[tx * 65usize + local_r] = wv;
            pass += 1u32;
        }
        sync_cube();

        let mr = ty * 4usize;
        let nr = tx * 4usize;
        let mut p = 0u32;
        while p < 16u32 {
            let pus = p as usize;
            let xbase = pus * 65usize + mr;
            let wbase = pus * 65usize + nr;
            let a0 = sm_x[xbase];
            let a1 = sm_x[xbase + 1usize];
            let a2 = sm_x[xbase + 2usize];
            let a3 = sm_x[xbase + 3usize];
            let b0 = sm_w[wbase];
            let b1 = sm_w[wbase + 1usize];
            let b2 = sm_w[wbase + 2usize];
            let b3 = sm_w[wbase + 3usize];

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
            p += 1u32;
        }
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nr = base_n + tx * 4usize;
    let mut b0 = 0.0f32;
    let mut b1 = 0.0f32;
    let mut b2 = 0.0f32;
    let mut b3 = 0.0f32;
    if has_bias != 0u32 {
        if nr < n_u {
            b0 = bias[nr];
        }
        if nr + 1usize < n_u {
            b1 = bias[nr + 1usize];
        }
        if nr + 2usize < n_u {
            b2 = bias[nr + 2usize];
        }
        if nr + 3usize < n_u {
            b3 = bias[nr + 3usize];
        }
    }

    let mut row_i = 0u32;
    while row_i < 4u32 {
        let r = mr + row_i as usize;
        if r < m_u {
            let v0 = if row_i == 0u32 {
                c00
            } else if row_i == 1u32 {
                c10
            } else if row_i == 2u32 {
                c20
            } else {
                c30
            } + b0;
            let v1 = if row_i == 0u32 {
                c01
            } else if row_i == 1u32 {
                c11
            } else if row_i == 2u32 {
                c21
            } else {
                c31
            } + b1;
            let v2 = if row_i == 0u32 {
                c02
            } else if row_i == 1u32 {
                c12
            } else if row_i == 2u32 {
                c22
            } else {
                c32
            } + b2;
            let v3 = if row_i == 0u32 {
                c03
            } else if row_i == 1u32 {
                c13
            } else if row_i == 2u32 {
                c23
            } else {
                c33
            } + b3;
            let ob = r * n_u + nr;
            if add_residual != 0u32 {
                if nr < n_u {
                    out[ob] = out[ob] + res_scale * v0;
                }
                if nr + 1usize < n_u {
                    out[ob + 1usize] = out[ob + 1usize] + res_scale * v1;
                }
                if nr + 2usize < n_u {
                    out[ob + 2usize] = out[ob + 2usize] + res_scale * v2;
                }
                if nr + 3usize < n_u {
                    out[ob + 3usize] = out[ob + 3usize] + res_scale * v3;
                }
            } else {
                if nr < n_u {
                    out[ob] = v0;
                }
                if nr + 1usize < n_u {
                    out[ob + 1usize] = v1;
                }
                if nr + 2usize < n_u {
                    out[ob + 2usize] = v2;
                }
                if nr + 3usize < n_u {
                    out[ob + 3usize] = v3;
                }
            }
        }
        row_i += 1u32;
    }
}

/// High-throughput packed-BF16 GEMM (2× less VRAM traffic than F32!).
/// `w_bf16` packs two BF16 values per `u32` (low half = even `k`, high half = odd `k`).
#[cube(launch_unchecked)]
pub fn gemm_bf16_reg64_kernel(
    x: &[f32],
    w_bf16: &[u32],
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
    let base_m = CUBE_POS_Y as usize * 64usize;
    let base_n = CUBE_POS_X as usize * 64usize;
    let m_u = rows as usize;
    let k_u = k_dim as usize;
    let k_pairs = k_u / 2usize;
    let n_u = n_dim as usize;

    let mut sm_x: Shared<[f32]> = Shared::new_slice(16usize * 65usize);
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

    let num_kt = k_dim.div_ceil(16u32);
    let mut kt = 0u32;
    while kt < num_kt {
        let k0 = (kt * 16u32) as usize;
        let k0_pair = k0 / 2usize;
        let mut pass = 0u32;
        while pass < 4u32 {
            let local_r = (pass * 16u32) as usize + ty;
            let gx_r = base_m + local_r;
            let gk = k0 + tx;
            sm_x[tx * 65usize + local_r] = if gx_r < m_u && gk < k_u {
                x[gx_r * k_u + gk]
            } else {
                0.0f32
            };
            // Each of tx in 0..8 loads one packed u32 = 2 BF16 weights -> 2x fewer loads!
            pass += 1u32;
        }
        // Load w: 64 rows x 8 u32 pairs = 512 u32 loads across 256 threads = 2 loads/thread!
        let wt_pair = tid % 8usize;
        let wt_r0 = tid / 8usize; // 0..32
        let gw0 = base_n + wt_r0;
        let gp = k0_pair + wt_pair;
        let pair0 = if gw0 < n_u && gp < k_pairs {
            w_bf16[gw0 * k_pairs + gp]
        } else {
            0u32
        };
        let lo0 = f32::from_bits(pair0 << 16u32);
        let hi0 = f32::from_bits(pair0 & 0xFFFF_0000u32);
        sm_w[(wt_pair * 2usize) * 65usize + wt_r0] = lo0;
        sm_w[(wt_pair * 2usize + 1usize) * 65usize + wt_r0] = hi0;

        let wt_r1 = wt_r0 + 32usize; // 32..64
        let gw1 = base_n + wt_r1;
        let pair1 = if gw1 < n_u && gp < k_pairs {
            w_bf16[gw1 * k_pairs + gp]
        } else {
            0u32
        };
        let lo1 = f32::from_bits(pair1 << 16u32);
        let hi1 = f32::from_bits(pair1 & 0xFFFF_0000u32);
        sm_w[(wt_pair * 2usize) * 65usize + wt_r1] = lo1;
        sm_w[(wt_pair * 2usize + 1usize) * 65usize + wt_r1] = hi1;

        sync_cube();

        let mr = ty * 4usize;
        let nr = tx * 4usize;
        let mut p = 0u32;
        while p < 16u32 {
            let pus = p as usize;
            let xbase = pus * 65usize + mr;
            let wbase = pus * 65usize + nr;
            let a0 = sm_x[xbase];
            let a1 = sm_x[xbase + 1usize];
            let a2 = sm_x[xbase + 2usize];
            let a3 = sm_x[xbase + 3usize];
            let b0 = sm_w[wbase];
            let b1 = sm_w[wbase + 1usize];
            let b2 = sm_w[wbase + 2usize];
            let b3 = sm_w[wbase + 3usize];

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
            p += 1u32;
        }
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nr = base_n + tx * 4usize;
    let mut b0 = 0.0f32;
    let mut b1 = 0.0f32;
    let mut b2 = 0.0f32;
    let mut b3 = 0.0f32;
    if has_bias != 0u32 {
        if nr < n_u {
            b0 = bias[nr];
        }
        if nr + 1usize < n_u {
            b1 = bias[nr + 1usize];
        }
        if nr + 2usize < n_u {
            b2 = bias[nr + 2usize];
        }
        if nr + 3usize < n_u {
            b3 = bias[nr + 3usize];
        }
    }

    let mut row_i = 0u32;
    while row_i < 4u32 {
        let r = mr + row_i as usize;
        if r < m_u {
            let v0 = if row_i == 0u32 {
                c00
            } else if row_i == 1u32 {
                c10
            } else if row_i == 2u32 {
                c20
            } else {
                c30
            } + b0;
            let v1 = if row_i == 0u32 {
                c01
            } else if row_i == 1u32 {
                c11
            } else if row_i == 2u32 {
                c21
            } else {
                c31
            } + b1;
            let v2 = if row_i == 0u32 {
                c02
            } else if row_i == 1u32 {
                c12
            } else if row_i == 2u32 {
                c22
            } else {
                c32
            } + b2;
            let v3 = if row_i == 0u32 {
                c03
            } else if row_i == 1u32 {
                c13
            } else if row_i == 2u32 {
                c23
            } else {
                c33
            } + b3;
            let ob = r * n_u + nr;
            if add_residual != 0u32 {
                if nr < n_u {
                    out[ob] = out[ob] + res_scale * v0;
                }
                if nr + 1usize < n_u {
                    out[ob + 1usize] = out[ob + 1usize] + res_scale * v1;
                }
                if nr + 2usize < n_u {
                    out[ob + 2usize] = out[ob + 2usize] + res_scale * v2;
                }
                if nr + 3usize < n_u {
                    out[ob + 3usize] = out[ob + 3usize] + res_scale * v3;
                }
            } else {
                if nr < n_u {
                    out[ob] = v0;
                }
                if nr + 1usize < n_u {
                    out[ob + 1usize] = v1;
                }
                if nr + 2usize < n_u {
                    out[ob + 2usize] = v2;
                }
                if nr + 3usize < n_u {
                    out[ob + 3usize] = v3;
                }
            }
        }
        row_i += 1u32;
    }
}

/// High-throughput packed-Q8_0 GEMM (4× less VRAM traffic than F32!).
/// Each `u32` packs 4 signed `i8` weights; scales are pre-decoded `f32` per 32-elem block.
#[cube(launch_unchecked)]
pub fn gemm_q8_0_reg64_kernel(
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
    let ty = tid / 16usize;
    let tx = tid % 16usize;
    let base_m = CUBE_POS_Y as usize * 64usize;
    let base_n = CUBE_POS_X as usize * 64usize;
    let m_u = rows as usize;
    let k_u = k_dim as usize;
    let k_quads = k_u / 4usize;
    let bpr = k_u / 32usize;
    let n_u = n_dim as usize;

    let mut sm_x: Shared<[f32]> = Shared::new_slice(16usize * 65usize);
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

    let num_kt = k_dim.div_ceil(16u32);
    let mut kt = 0u32;
    while kt < num_kt {
        let k0 = (kt * 16u32) as usize;
        let blk_idx = k0 / 32usize;
        let q0 = k0 / 4usize;
        let mut pass = 0u32;
        while pass < 4u32 {
            let local_r = (pass * 16u32) as usize + ty;
            let gx_r = base_m + local_r;
            let gk = k0 + tx;
            sm_x[tx * 65usize + local_r] = if gx_r < m_u && gk < k_u {
                x[gx_r * k_u + gk]
            } else {
                0.0f32
            };
            pass += 1u32;
        }
        // Load w: 64 rows x 4 u32 quads = 256 u32 loads (EXACTLY 1 load per thread!).
        let wt_q = tid % 4usize;
        let wt_r = tid / 4usize; // 0..64
        let gw = base_n + wt_r;
        let gq = q0 + wt_q;
        let (word, scale) = if gw < n_u && gq < k_quads {
            (w_qs[gw * k_quads + gq], w_scales[gw * bpr + blk_idx])
        } else {
            (0u32, 0.0f32)
        };
        // Unpack 4 signed bytes via arithmetic shift sign-extension: ((w << s) as i32 >> 24) as f32
        let b_0 = (((word << 24u32) as i32) >> 24i32) as f32 * scale;
        let b_1 = (((word << 16u32) as i32) >> 24i32) as f32 * scale;
        let b_2 = (((word << 8u32) as i32) >> 24i32) as f32 * scale;
        let b_3 = ((word as i32) >> 24i32) as f32 * scale;
        sm_w[(wt_q * 4usize) * 65usize + wt_r] = b_0;
        sm_w[(wt_q * 4usize + 1usize) * 65usize + wt_r] = b_1;
        sm_w[(wt_q * 4usize + 2usize) * 65usize + wt_r] = b_2;
        sm_w[(wt_q * 4usize + 3usize) * 65usize + wt_r] = b_3;
        sync_cube();

        let mr = ty * 4usize;
        let nr = tx * 4usize;
        let mut p = 0u32;
        while p < 16u32 {
            let pus = p as usize;
            let xbase = pus * 65usize + mr;
            let wbase = pus * 65usize + nr;
            let a0 = sm_x[xbase];
            let a1 = sm_x[xbase + 1usize];
            let a2 = sm_x[xbase + 2usize];
            let a3 = sm_x[xbase + 3usize];
            let wb0 = sm_w[wbase];
            let wb1 = sm_w[wbase + 1usize];
            let wb2 = sm_w[wbase + 2usize];
            let wb3 = sm_w[wbase + 3usize];

            c00 += a0 * wb0;
            c01 += a0 * wb1;
            c02 += a0 * wb2;
            c03 += a0 * wb3;
            c10 += a1 * wb0;
            c11 += a1 * wb1;
            c12 += a1 * wb2;
            c13 += a1 * wb3;
            c20 += a2 * wb0;
            c21 += a2 * wb1;
            c22 += a2 * wb2;
            c23 += a2 * wb3;
            c30 += a3 * wb0;
            c31 += a3 * wb1;
            c32 += a3 * wb2;
            c33 += a3 * wb3;
            p += 1u32;
        }
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nr = base_n + tx * 4usize;
    let mut b0 = 0.0f32;
    let mut b1 = 0.0f32;
    let mut b2 = 0.0f32;
    let mut b3 = 0.0f32;
    if has_bias != 0u32 {
        if nr < n_u {
            b0 = bias[nr];
        }
        if nr + 1usize < n_u {
            b1 = bias[nr + 1usize];
        }
        if nr + 2usize < n_u {
            b2 = bias[nr + 2usize];
        }
        if nr + 3usize < n_u {
            b3 = bias[nr + 3usize];
        }
    }

    let mut row_i = 0u32;
    while row_i < 4u32 {
        let r = mr + row_i as usize;
        if r < m_u {
            let v0 = if row_i == 0u32 {
                c00
            } else if row_i == 1u32 {
                c10
            } else if row_i == 2u32 {
                c20
            } else {
                c30
            } + b0;
            let v1 = if row_i == 0u32 {
                c01
            } else if row_i == 1u32 {
                c11
            } else if row_i == 2u32 {
                c21
            } else {
                c31
            } + b1;
            let v2 = if row_i == 0u32 {
                c02
            } else if row_i == 1u32 {
                c12
            } else if row_i == 2u32 {
                c22
            } else {
                c32
            } + b2;
            let v3 = if row_i == 0u32 {
                c03
            } else if row_i == 1u32 {
                c13
            } else if row_i == 2u32 {
                c23
            } else {
                c33
            } + b3;
            let ob = r * n_u + nr;
            if add_residual != 0u32 {
                if nr < n_u {
                    out[ob] = out[ob] + res_scale * v0;
                }
                if nr + 1usize < n_u {
                    out[ob + 1usize] = out[ob + 1usize] + res_scale * v1;
                }
                if nr + 2usize < n_u {
                    out[ob + 2usize] = out[ob + 2usize] + res_scale * v2;
                }
                if nr + 3usize < n_u {
                    out[ob + 3usize] = out[ob + 3usize] + res_scale * v3;
                }
            } else {
                if nr < n_u {
                    out[ob] = v0;
                }
                if nr + 1usize < n_u {
                    out[ob + 1usize] = v1;
                }
                if nr + 2usize < n_u {
                    out[ob + 2usize] = v2;
                }
                if nr + 3usize < n_u {
                    out[ob + 3usize] = v3;
                }
            }
        }
        row_i += 1u32;
    }
}

// ---------------------------------------------------------------------------
// Wave-cooperative single-token GEMV kernels (4 output rows / 256-thread cube)
// ---------------------------------------------------------------------------

/// Single-token F32 GEMV: 64 threads per output row (wave64-aligned), 4 rows per cube.
#[cube(launch_unchecked)]
pub fn gemv_f32_kernel(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    k_dim: u32,
    n_dim: u32,
    has_bias: u32,
    add_residual: u32,
) {
    let local_row = UNIT_POS_Y as usize; // 0..4
    let lane = UNIT_POS_X; // 0..64
    let lane_us = lane as usize;
    let col = CUBE_POS_X as usize * 4usize + local_row;

    let mut sm: Shared<[f32]> = Shared::new_slice(4usize * 64usize);
    let mut acc = 0.0f32;
    if col < n_dim as usize {
        let wb = col * (k_dim as usize);
        let mut k = lane;
        while k < k_dim {
            let kus = k as usize;
            acc += x[kus] * w[wb + kus];
            k += 64u32;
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

/// Single-token packed-BF16 GEMV (2× less VRAM traffic than F32!).
#[cube(launch_unchecked)]
pub fn gemv_bf16_kernel(
    x: &[f32],
    w_bf16: &[u32],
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
    let k_pairs = k_dim / 2u32;

    let mut sm: Shared<[f32]> = Shared::new_slice(4usize * 64usize);
    let mut acc = 0.0f32;
    if col < n_dim as usize {
        let wb = col * (k_pairs as usize);
        let mut kp = lane;
        while kp < k_pairs {
            let pair = w_bf16[wb + kp as usize];
            let w0 = f32::from_bits(pair << 16u32);
            let w1 = f32::from_bits(pair & 0xFFFF_0000u32);
            let k0 = (kp * 2u32) as usize;
            acc += x[k0] * w0 + x[k0 + 1usize] * w1;
            kp += 64u32;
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

/// Single-token packed-Q8_0 GEMV (~3.8× less VRAM traffic than F32!).
#[cube(launch_unchecked)]
pub fn gemv_q8_0_kernel(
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
    let lane_us = lane as usize;
    let col = CUBE_POS_X as usize * 4usize + local_row;
    let k_quads = k_dim / 4u32;
    let bpr = (k_dim / 32u32) as usize;

    let mut sm: Shared<[f32]> = Shared::new_slice(4usize * 64usize);
    let mut acc = 0.0f32;
    if col < n_dim as usize {
        let qb = col * (k_quads as usize);
        let sb = col * bpr;
        let mut kq = lane;
        while kq < k_quads {
            let kq_us = kq as usize;
            let word = w_qs[qb + kq_us];
            let scale = w_scales[sb + kq_us / 8usize];
            let k0 = kq_us * 4usize;
            let w0 = (((word << 24u32) as i32) >> 24i32) as f32;
            let w1 = (((word << 16u32) as i32) >> 24i32) as f32;
            let w2 = (((word << 8u32) as i32) >> 24i32) as f32;
            let w3 = ((word as i32) >> 24i32) as f32;
            acc += scale
                * (x[k0] * w0 + x[k0 + 1usize] * w1 + x[k0 + 2usize] * w2 + x[k0 + 3usize] * w3);
            kq += 64u32;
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
// Device-resident Conformer / Transformer kernels (zero host round-trips)
// ---------------------------------------------------------------------------

/// Fused QK RMSNorm + NeoX RoPE in-place on device `[seq_len, n_heads, head_dim]`.
#[cube(launch_unchecked)]
pub fn rmsnorm_rope_neox_dev_kernel(
    x: &mut [f32],
    norm_w: &[f32],
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    eps: f32,
    theta: f32,
    half_block: u32,
    #[comptime] block_size: usize,
) {
    // One cube per (t, h) head vector.
    let head_idx = CUBE_POS_X as usize;
    let total_heads = (seq_len * n_heads) as usize;
    if head_idx < total_heads {
        let hd = head_dim as usize;
        let half = hd / 2usize;
        let tid = UNIT_POS_X;
        let tid_us = tid as usize;
        let base = head_idx * hd;

        let mut partial = 0.0f32;
        let mut i = tid;
        while i < head_dim {
            let v = x[base + i as usize];
            partial += v * v;
            i += block_size as u32;
        }
        let mut sm: Shared<[f32]> = Shared::new_slice(block_size);
        sm[tid_us] = partial;
        sync_cube();
        let mut stride = half_block;
        while stride > 0u32 {
            if tid < stride {
                let a = sm[tid_us];
                let b = sm[tid_us + stride as usize];
                sm[tid_us] = a + b;
            }
            sync_cube();
            stride = stride / 2u32;
        }
        let scale = 1.0f32 / (sm[0usize] / (head_dim as f32) + eps).sqrt();
        let t = (head_idx / (n_heads as usize)) + (pos_offset as usize);

        let half_u = head_dim / 2u32;
        let mut p = tid;
        while p < half_u {
            let pus = p as usize;
            let x0 = x[base + pus] * scale * norm_w[pus];
            let x1 = x[base + half + pus] * scale * norm_w[half + pus];
            let exp_val = (2usize * pus) as f32 / (head_dim as f32);
            let angle = (t as f32) / theta.powf(exp_val);
            let c = angle.cos();
            let s = angle.sin();
            x[base + pus] = x0 * c - x1 * s;
            x[base + half + pus] = x1 * c + x0 * s;
            p += block_size as u32;
        }
    }
}

/// Device-resident online-softmax GQA attention (zero score matrix in VRAM!).
/// One cube per `(qi, hi)` query head; threads cooperate on `head_dim`.
#[cube(launch_unchecked)]
pub fn flash_attention_gqa_dev_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    q_len: u32,
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    causal: u32,
    pos_offset: u32,
    valid_kv: u32,
    scale: f32,
    half_block: u32,
    #[comptime] block_size: usize,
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
        let tid = UNIT_POS_X;
        let tid_us = tid as usize;

        let mut k_end = valid_kv;
        if kv_len < k_end {
            k_end = kv_len;
        }
        if causal != 0u32 {
            let c_lim = pos_offset + (qi as u32) + 1u32;
            if c_lim < k_end {
                k_end = c_lim;
            }
        }

        let q_base = (qi * nh + hi) * hd;
        let mut sm_q: Shared<[f32]> = Shared::new_slice(256usize);
        let mut sm_o: Shared<[f32]> = Shared::new_slice(256usize);
        let mut sm_red: Shared<[f32]> = Shared::new_slice(block_size);

        let mut d = tid;
        while d < head_dim {
            let dus = d as usize;
            sm_q[dus] = q[q_base + dus];
            sm_o[dus] = 0.0f32;
            d += block_size as u32;
        }
        sync_cube();

        let mut m = scale * 0.0f32 - 3.4028235e38f32; // -f32::MAX (avoids -inf - (-inf) NaN)
        let mut l = 0.0f32;
        let mut ki = 0u32;
        while ki < k_end {
            let kv_base = (ki as usize * nkv + kvh) * hd;
            let mut dot_p = 0.0f32;
            let mut di = tid;
            while di < head_dim {
                let dus = di as usize;
                dot_p += sm_q[dus] * k[kv_base + dus];
                di += block_size as u32;
            }
            sm_red[tid_us] = dot_p;
            sync_cube();
            let mut stride = half_block;
            while stride > 0u32 {
                if tid < stride {
                    let a = sm_red[tid_us];
                    let b = sm_red[tid_us + stride as usize];
                    sm_red[tid_us] = a + b;
                }
                sync_cube();
                stride = stride / 2u32;
            }
            let score = sm_red[0usize] * scale;
            let alpha = if score > m { (m - score).exp() } else { 1.0f32 };
            let p_w = if score > m { 1.0f32 } else { (score - m).exp() };
            if score > m {
                l = l * alpha + 1.0f32;
                m = score;
            } else {
                l += p_w;
            }
            let mut do_i = tid;
            while do_i < head_dim {
                let dus = do_i as usize;
                let prev = sm_o[dus];
                sm_o[dus] = prev * alpha + p_w * v[kv_base + dus];
                do_i += block_size as u32;
            }
            sync_cube();
            ki += 1u32;
        }

        let inv_l = if l > 0.0f32 { 1.0f32 / l } else { 0.0f32 };
        let mut dw = tid;
        while dw < head_dim {
            let dus = dw as usize;
            out[q_base + dus] = sm_o[dus] * inv_l;
            dw += block_size as u32;
        }
    }
}

/// Appends `[l, kv_dim]` new K/V rows into persistent device KV cache at `pos_offset`.
#[cube(launch_unchecked)]
pub fn kv_append_dev_kernel(cache: &mut [f32], new_vals: &[f32], offset: u32, count: u32) {
    let idx = ABSOLUTE_POS;
    if idx < count as usize {
        cache[offset as usize + idx] = new_vals[idx];
    }
}

/// Gated Linear Unit with sigmoid gate and optional time mask (`t >= valid_len` -> 0).
#[cube(launch_unchecked)]
pub fn glu_mask_dev_kernel(x: &[f32], out: &mut [f32], total: u32, dim: u32, valid_len: u32) {
    let idx = ABSOLUTE_POS;
    if idx < total as usize {
        let d = dim as usize;
        let r = idx / d;
        if r >= valid_len as usize {
            out[idx] = 0.0f32;
        } else {
            let c = idx % d;
            let a = x[r * 2usize * d + c];
            let b = x[r * 2usize * d + d + c];
            out[idx] = a / (1.0f32 + (-b).exp());
        }
    }
}

/// Looks up token embeddings directly from device-resident packed-Q8_0 embed table.
#[cube(launch_unchecked)]
pub fn embed_lookup_q8_0_dev_kernel(
    scales: &[f32],
    qs_u32: &[u32],
    token_ids: &[u32],
    out: &mut [f32],
    total: u32,
    hidden_size: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx < total as usize {
        let h = hidden_size as usize;
        let t = idx / h;
        let d = idx % h;
        let tok = token_ids[t] as usize;
        let bpr = h / 32usize;
        let qpr = h / 4usize;
        let word = qs_u32[tok * qpr + d / 4usize];
        let shift = ((d % 4usize) * 8usize) as u32;
        let q_i8 = (((word >> shift) << 24u32) as i32) >> 24i32;
        let scale = scales[tok * bpr + d / 32usize];
        out[idx] = (q_i8 as f32) * scale;
    }
}

/// Looks up one or more token embeddings directly from device-resident packed-F16 embed table.
#[cube(launch_unchecked)]
pub fn embed_lookup_f16_dev_kernel(
    embed_f16: &[half::f16],
    token_ids: &[u32],
    out: &mut [f32],
    total: u32,
    hidden_size: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx < total as usize {
        let h = hidden_size as usize;
        let t = idx / h;
        let d = idx % h;
        let tok = token_ids[t] as usize;
        out[idx] = f32::cast_from(embed_f16[tok * h + d]);
    }
}

/// Looks up one or more token embeddings directly from device-resident packed-BF16 embed table.
#[cube(launch_unchecked)]
pub fn embed_lookup_bf16_dev_kernel(
    embed_bf16: &[u32],
    token_ids: &[u32],
    out: &mut [f32],
    total: u32,
    hidden_size: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx < total as usize {
        let h = hidden_size as usize;
        let t = idx / h;
        let d = idx % h;
        let tok = token_ids[t] as usize;
        let hp = h / 2usize;
        let pair = embed_bf16[tok * hp + d / 2usize];
        let val = if d % 2usize == 0usize {
            f32::from_bits(pair << 16u32)
        } else {
            f32::from_bits(pair & 0xFFFF_0000u32)
        };
        out[idx] = val;
    }
}

/// Looks up one or more token embeddings directly from device-resident F32 embed table.
#[cube(launch_unchecked)]
pub fn embed_lookup_f32_dev_kernel(
    embed_f32: &[f32],
    token_ids: &[u32],
    out: &mut [f32],
    total: u32,
    hidden_size: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx < total as usize {
        let h = hidden_size as usize;
        let t = idx / h;
        let d = idx % h;
        let tok = token_ids[t] as usize;
        out[idx] = embed_f32[tok * h + d];
    }
}

/// Single-cube parallel argmax over `vocab_size`, writing `(best_id, best_val)` (8 bytes).
///
/// NaN-safe (starts from caller-supplied `init_neg_inf`, not `logits[0]`) and matches CPU
/// lowest-index tie breaking via `v1 > v0 || (v1 == v0 && i1 < i0)`.
#[cube(launch_unchecked)]
pub fn argmax_dev_kernel(
    logits: &[f32],
    out_id: &mut [u32],
    out_val: &mut [f32],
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
        out_id[0usize] = sm_i[0usize];
        out_val[0usize] = sm_v[0usize];
    }
}

// ---------------------------------------------------------------------------
// Optimized subgroup-native (plane_sum, zero-barrier) & reg32x64 GEMM kernels
// ---------------------------------------------------------------------------

/// High-occupancy 32×64 register-tiled F32 GEMM (128 threads, 4×4 outputs/thread, 4 KB LDS).
#[cube(launch_unchecked)]
pub fn gemm_f32_reg32x64_kernel(
    x: &[f32],
    w: &[f32],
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

    let num_kt = k_dim.div_ceil(16u32);
    let mut kt = 0u32;
    while kt < num_kt {
        let k0 = (kt * 16u32) as usize;
        let gk = k0 + tx;
        #[unroll]
        for px in 0..4usize {
            let local_r = px * 8usize + ty;
            let gx_r = base_m + local_r;
            sm_x[tx * 33usize + local_r] = if gx_r < m_u && gk < k_u {
                x[gx_r * k_u + gk]
            } else {
                0.0f32
            };
        }
        #[unroll]
        for pw in 0..8usize {
            let local_r = pw * 8usize + ty;
            let gw_r = base_n + local_r;
            sm_w[tx * 65usize + local_r] = if gw_r < n_u && gk < k_u {
                w[gw_r * k_u + gk]
            } else {
                0.0f32
            };
        }
        sync_cube();

        let mr = ty * 4usize;
        let nr = tx * 4usize;
        #[unroll]
        for p in 0..16usize {
            let xbase = p * 33usize + mr;
            let wbase = p * 65usize + nr;
            let a0 = sm_x[xbase];
            let a1 = sm_x[xbase + 1usize];
            let a2 = sm_x[xbase + 2usize];
            let a3 = sm_x[xbase + 3usize];
            let b0 = sm_w[wbase];
            let b1 = sm_w[wbase + 1usize];
            let b2 = sm_w[wbase + 2usize];
            let b3 = sm_w[wbase + 3usize];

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
    let nr = base_n + tx * 4usize;
    let mut b0 = 0.0f32;
    let mut b1 = 0.0f32;
    let mut b2 = 0.0f32;
    let mut b3 = 0.0f32;
    if has_bias != 0u32 {
        if nr < n_u {
            b0 = bias[nr];
        }
        if nr + 1usize < n_u {
            b1 = bias[nr + 1usize];
        }
        if nr + 2usize < n_u {
            b2 = bias[nr + 2usize];
        }
        if nr + 3usize < n_u {
            b3 = bias[nr + 3usize];
        }
    }

    let mut row_i = 0u32;
    while row_i < 4u32 {
        let r = mr + row_i as usize;
        if r < m_u {
            let v0 = if row_i == 0u32 {
                c00
            } else if row_i == 1u32 {
                c10
            } else if row_i == 2u32 {
                c20
            } else {
                c30
            } + b0;
            let v1 = if row_i == 0u32 {
                c01
            } else if row_i == 1u32 {
                c11
            } else if row_i == 2u32 {
                c21
            } else {
                c31
            } + b1;
            let v2 = if row_i == 0u32 {
                c02
            } else if row_i == 1u32 {
                c12
            } else if row_i == 2u32 {
                c22
            } else {
                c32
            } + b2;
            let v3 = if row_i == 0u32 {
                c03
            } else if row_i == 1u32 {
                c13
            } else if row_i == 2u32 {
                c23
            } else {
                c33
            } + b3;
            let ob = r * n_u + nr;
            if add_residual != 0u32 {
                if nr < n_u {
                    out[ob] = out[ob] + res_scale * v0;
                }
                if nr + 1usize < n_u {
                    out[ob + 1usize] = out[ob + 1usize] + res_scale * v1;
                }
                if nr + 2usize < n_u {
                    out[ob + 2usize] = out[ob + 2usize] + res_scale * v2;
                }
                if nr + 3usize < n_u {
                    out[ob + 3usize] = out[ob + 3usize] + res_scale * v3;
                }
            } else {
                if nr < n_u {
                    out[ob] = v0;
                }
                if nr + 1usize < n_u {
                    out[ob + 1usize] = v1;
                }
                if nr + 2usize < n_u {
                    out[ob + 2usize] = v2;
                }
                if nr + 3usize < n_u {
                    out[ob + 3usize] = v3;
                }
            }
        }
        row_i += 1u32;
    }
}

/// High-occupancy 32×64 register-tiled packed-BF16 GEMM (128 threads, unrolled inner K).
#[cube(launch_unchecked)]
pub fn gemm_bf16_reg32x64_kernel(
    x: &[f32],
    w_bf16: &[u32],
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
    let k_pairs = k_u / 2usize;
    let n_u = n_dim as usize;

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

    let wt_pair = tid % 8usize;
    let wt_r_base = tid / 8usize; // 0..16

    let num_kt = k_dim.div_ceil(16u32);
    let mut kt = 0u32;
    while kt < num_kt {
        let k0 = (kt * 16u32) as usize;
        let k0_pair = k0 / 2usize;
        let gk = k0 + tx;
        #[unroll]
        for px in 0..4usize {
            let local_r = px * 8usize + ty;
            let gx_r = base_m + local_r;
            sm_x[tx * 33usize + local_r] = if gx_r < m_u && gk < k_u {
                x[gx_r * k_u + gk]
            } else {
                0.0f32
            };
        }
        let gp = k0_pair + wt_pair;
        #[unroll]
        for pw in 0..4usize {
            let wt_r = pw * 16usize + wt_r_base;
            let gw = base_n + wt_r;
            let pair = if gw < n_u && gp < k_pairs {
                w_bf16[gw * k_pairs + gp]
            } else {
                0u32
            };
            sm_w[(wt_pair * 2usize) * 65usize + wt_r] = f32::from_bits(pair << 16u32);
            sm_w[(wt_pair * 2usize + 1usize) * 65usize + wt_r] =
                f32::from_bits(pair & 0xFFFF_0000u32);
        }
        sync_cube();

        let mr = ty * 4usize;
        let nr = tx * 4usize;
        #[unroll]
        for p in 0..16usize {
            let xbase = p * 33usize + mr;
            let wbase = p * 65usize + nr;
            let a0 = sm_x[xbase];
            let a1 = sm_x[xbase + 1usize];
            let a2 = sm_x[xbase + 2usize];
            let a3 = sm_x[xbase + 3usize];
            let b0 = sm_w[wbase];
            let b1 = sm_w[wbase + 1usize];
            let b2 = sm_w[wbase + 2usize];
            let b3 = sm_w[wbase + 3usize];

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
    let nr = base_n + tx * 4usize;
    let mut b0 = 0.0f32;
    let mut b1 = 0.0f32;
    let mut b2 = 0.0f32;
    let mut b3 = 0.0f32;
    if has_bias != 0u32 {
        if nr < n_u {
            b0 = bias[nr];
        }
        if nr + 1usize < n_u {
            b1 = bias[nr + 1usize];
        }
        if nr + 2usize < n_u {
            b2 = bias[nr + 2usize];
        }
        if nr + 3usize < n_u {
            b3 = bias[nr + 3usize];
        }
    }

    let mut row_i = 0u32;
    while row_i < 4u32 {
        let r = mr + row_i as usize;
        if r < m_u {
            let v0 = if row_i == 0u32 {
                c00
            } else if row_i == 1u32 {
                c10
            } else if row_i == 2u32 {
                c20
            } else {
                c30
            } + b0;
            let v1 = if row_i == 0u32 {
                c01
            } else if row_i == 1u32 {
                c11
            } else if row_i == 2u32 {
                c21
            } else {
                c31
            } + b1;
            let v2 = if row_i == 0u32 {
                c02
            } else if row_i == 1u32 {
                c12
            } else if row_i == 2u32 {
                c22
            } else {
                c32
            } + b2;
            let v3 = if row_i == 0u32 {
                c03
            } else if row_i == 1u32 {
                c13
            } else if row_i == 2u32 {
                c23
            } else {
                c33
            } + b3;
            let ob = r * n_u + nr;
            if add_residual != 0u32 {
                if nr < n_u {
                    out[ob] = out[ob] + res_scale * v0;
                }
                if nr + 1usize < n_u {
                    out[ob + 1usize] = out[ob + 1usize] + res_scale * v1;
                }
                if nr + 2usize < n_u {
                    out[ob + 2usize] = out[ob + 2usize] + res_scale * v2;
                }
                if nr + 3usize < n_u {
                    out[ob + 3usize] = out[ob + 3usize] + res_scale * v3;
                }
            } else {
                if nr < n_u {
                    out[ob] = v0;
                }
                if nr + 1usize < n_u {
                    out[ob + 1usize] = v1;
                }
                if nr + 2usize < n_u {
                    out[ob + 2usize] = v2;
                }
                if nr + 3usize < n_u {
                    out[ob + 3usize] = v3;
                }
            }
        }
        row_i += 1u32;
    }
}

/// High-occupancy 32×64 register-tiled packed-Q8_0 GEMM (128 threads, unrolled inner K).
#[cube(launch_unchecked)]
pub fn gemm_q8_0_reg32x64_kernel(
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
    let ty = tid / 16usize;
    let tx = tid % 16usize;
    let base_m = CUBE_POS_Y as usize * 32usize;
    let base_n = CUBE_POS_X as usize * 64usize;
    let m_u = rows as usize;
    let k_u = k_dim as usize;
    let k_quads = k_u / 4usize;
    let bpr = k_u / 32usize;
    let n_u = n_dim as usize;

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

    let wt_q = tid % 4usize;
    let wt_r_base = tid / 4usize; // 0..32

    let num_kt = k_dim.div_ceil(16u32);
    let mut kt = 0u32;
    while kt < num_kt {
        let k0 = (kt * 16u32) as usize;
        let blk_idx = k0 / 32usize;
        let q0 = k0 / 4usize;
        let gk = k0 + tx;
        #[unroll]
        for px in 0..4usize {
            let local_r = px * 8usize + ty;
            let gx_r = base_m + local_r;
            sm_x[tx * 33usize + local_r] = if gx_r < m_u && gk < k_u {
                x[gx_r * k_u + gk]
            } else {
                0.0f32
            };
        }
        let gq = q0 + wt_q;
        #[unroll]
        for pw in 0..2usize {
            let wt_r = pw * 32usize + wt_r_base;
            let gw = base_n + wt_r;
            let (word, scale) = if gw < n_u && gq < k_quads {
                (w_qs[gw * k_quads + gq], w_scales[gw * bpr + blk_idx])
            } else {
                (0u32, 0.0f32)
            };
            sm_w[(wt_q * 4usize) * 65usize + wt_r] =
                (((word << 24u32) as i32) >> 24i32) as f32 * scale;
            sm_w[(wt_q * 4usize + 1usize) * 65usize + wt_r] =
                (((word << 16u32) as i32) >> 24i32) as f32 * scale;
            sm_w[(wt_q * 4usize + 2usize) * 65usize + wt_r] =
                (((word << 8u32) as i32) >> 24i32) as f32 * scale;
            sm_w[(wt_q * 4usize + 3usize) * 65usize + wt_r] =
                ((word as i32) >> 24i32) as f32 * scale;
        }
        sync_cube();

        let mr = ty * 4usize;
        let nr = tx * 4usize;
        #[unroll]
        for p in 0..16usize {
            let xbase = p * 33usize + mr;
            let wbase = p * 65usize + nr;
            let a0 = sm_x[xbase];
            let a1 = sm_x[xbase + 1usize];
            let a2 = sm_x[xbase + 2usize];
            let a3 = sm_x[xbase + 3usize];
            let wb0 = sm_w[wbase];
            let wb1 = sm_w[wbase + 1usize];
            let wb2 = sm_w[wbase + 2usize];
            let wb3 = sm_w[wbase + 3usize];

            c00 += a0 * wb0;
            c01 += a0 * wb1;
            c02 += a0 * wb2;
            c03 += a0 * wb3;
            c10 += a1 * wb0;
            c11 += a1 * wb1;
            c12 += a1 * wb2;
            c13 += a1 * wb3;
            c20 += a2 * wb0;
            c21 += a2 * wb1;
            c22 += a2 * wb2;
            c23 += a2 * wb3;
            c30 += a3 * wb0;
            c31 += a3 * wb1;
            c32 += a3 * wb2;
            c33 += a3 * wb3;
        }
        sync_cube();
        kt += 1u32;
    }

    let mr = base_m + ty * 4usize;
    let nr = base_n + tx * 4usize;
    let mut b0 = 0.0f32;
    let mut b1 = 0.0f32;
    let mut b2 = 0.0f32;
    let mut b3 = 0.0f32;
    if has_bias != 0u32 {
        if nr < n_u {
            b0 = bias[nr];
        }
        if nr + 1usize < n_u {
            b1 = bias[nr + 1usize];
        }
        if nr + 2usize < n_u {
            b2 = bias[nr + 2usize];
        }
        if nr + 3usize < n_u {
            b3 = bias[nr + 3usize];
        }
    }

    let mut row_i = 0u32;
    while row_i < 4u32 {
        let r = mr + row_i as usize;
        if r < m_u {
            let v0 = if row_i == 0u32 {
                c00
            } else if row_i == 1u32 {
                c10
            } else if row_i == 2u32 {
                c20
            } else {
                c30
            } + b0;
            let v1 = if row_i == 0u32 {
                c01
            } else if row_i == 1u32 {
                c11
            } else if row_i == 2u32 {
                c21
            } else {
                c31
            } + b1;
            let v2 = if row_i == 0u32 {
                c02
            } else if row_i == 1u32 {
                c12
            } else if row_i == 2u32 {
                c22
            } else {
                c32
            } + b2;
            let v3 = if row_i == 0u32 {
                c03
            } else if row_i == 1u32 {
                c13
            } else if row_i == 2u32 {
                c23
            } else {
                c33
            } + b3;
            let ob = r * n_u + nr;
            if add_residual != 0u32 {
                if nr < n_u {
                    out[ob] = out[ob] + res_scale * v0;
                }
                if nr + 1usize < n_u {
                    out[ob + 1usize] = out[ob + 1usize] + res_scale * v1;
                }
                if nr + 2usize < n_u {
                    out[ob + 2usize] = out[ob + 2usize] + res_scale * v2;
                }
                if nr + 3usize < n_u {
                    out[ob + 3usize] = out[ob + 3usize] + res_scale * v3;
                }
            } else {
                if nr < n_u {
                    out[ob] = v0;
                }
                if nr + 1usize < n_u {
                    out[ob + 1usize] = v1;
                }
                if nr + 2usize < n_u {
                    out[ob + 2usize] = v2;
                }
                if nr + 3usize < n_u {
                    out[ob + 3usize] = v3;
                }
            }
        }
        row_i += 1u32;
    }
}

/// Zero-barrier, zero-LDS plane-cooperative F32 GEMV (`plane_sum` outside guard for WGSL uniformity).
#[cube(launch_unchecked)]
pub fn gemv_f32_plane_kernel(
    x: &[f32],
    w: &[f32],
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
    let mut acc = 0.0f32;
    if col < n_dim as usize {
        let wb = col * (k_dim as usize);
        let mut k = lane;
        while k < k_dim {
            let kus = k as usize;
            acc += x[kus] * w[wb + kus];
            k += plane_size;
        }
    }
    let sum = plane_sum(acc);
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

/// Zero-barrier, zero-LDS plane-cooperative packed-BF16 GEMV (`plane_sum` outside guard for WGSL uniformity).
#[cube(launch_unchecked)]
pub fn gemv_bf16_plane_kernel(
    x: &[f32],
    w_bf16: &[u32],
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
    let mut acc = 0.0f32;
    if col < n_dim as usize {
        let k_pairs = k_dim / 2u32;
        let wb = col * (k_pairs as usize);
        let mut kp = lane;
        while kp < k_pairs {
            let pair = w_bf16[wb + kp as usize];
            let w0 = f32::from_bits(pair << 16u32);
            let w1 = f32::from_bits(pair & 0xFFFF_0000u32);
            let k0 = (kp * 2u32) as usize;
            acc += x[k0] * w0 + x[k0 + 1usize] * w1;
            kp += plane_size;
        }
    }
    let sum = plane_sum(acc);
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

/// Zero-barrier, zero-LDS plane-cooperative packed-Q8_0 GEMV (`plane_sum` outside guard for WGSL uniformity).
#[cube(launch_unchecked)]
pub fn gemv_q8_0_plane_kernel(
    x: &[f32],
    w_scales: &[f32],
    w_qs: &[u32],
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
    let mut acc = 0.0f32;
    if col < n_dim as usize {
        let k_quads = k_dim / 4u32;
        let bpr = (k_dim / 32u32) as usize;
        let qb = col * (k_quads as usize);
        let sb = col * bpr;
        let mut kq = lane;
        while kq < k_quads {
            let kq_us = kq as usize;
            let word = w_qs[qb + kq_us];
            let scale = w_scales[sb + kq_us / 8usize];
            let k0 = kq_us * 4usize;
            let w0 = (((word << 24u32) as i32) >> 24i32) as f32;
            let w1 = (((word << 16u32) as i32) >> 24i32) as f32;
            let w2 = (((word << 8u32) as i32) >> 24i32) as f32;
            let w3 = ((word as i32) >> 24i32) as f32;
            acc += scale
                * (x[k0] * w0 + x[k0 + 1usize] * w1 + x[k0 + 2usize] * w2 + x[k0 + 3usize] * w3);
            kq += plane_size;
        }
    }
    let sum = plane_sum(acc);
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

/// Zero-barrier, zero-LDS, register-resident online-softmax GQA FlashAttention.
///
/// One hardware plane (`plane_size` = 32 or 64) handles one `(qi, hi)` query head.
/// Every thread holds up to `max_regs` (2 or 4) elements of `q` and `o` in registers
/// and reduces `dot(q, k[ki])` in a single hardware `plane_sum` instruction.
/// Supports `head_dim <= max_regs * plane_size` (up to 128 on warp32, 256 on wave64).
#[cube(launch_unchecked)]
pub fn flash_attention_gqa_plane_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    q_len: u32,
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    causal: u32,
    pos_offset: u32,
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

        let mut k_end = valid_kv;
        if kv_len < k_end {
            k_end = kv_len;
        }
        if causal != 0u32 {
            let c_lim = pos_offset + (qi as u32) + 1u32;
            if c_lim < k_end {
                k_end = c_lim;
            }
        }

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

        // 4-key tiled online softmax: 4× fewer output rescales, 4× K/V MLP, branchless inner loop.
        let stride_kv = nkv * hd;
        let mut ki = 0u32;
        while ki + 4u32 <= k_end {
            let kb0 = (ki as usize * nkv + kvh) * hd;
            let kb1 = kb0 + stride_kv;
            let kb2 = kb1 + stride_kv;
            let kb3 = kb2 + stride_kv;

            let mut d_a0 = 0.0f32;
            let mut d_a1 = 0.0f32;
            let mut d_b0 = 0.0f32;
            let mut d_b1 = 0.0f32;
            let mut d_c0 = 0.0f32;
            let mut d_c1 = 0.0f32;
            let mut d_d0 = 0.0f32;
            let mut d_d1 = 0.0f32;

            if d0 < head_dim {
                let du = d0 as usize;
                d_a0 += q0 * k[kb0 + du];
                d_b0 += q0 * k[kb1 + du];
                d_c0 += q0 * k[kb2 + du];
                d_d0 += q0 * k[kb3 + du];
            }
            if d1 < head_dim {
                let du = d1 as usize;
                d_a1 += q1 * k[kb0 + du];
                d_b1 += q1 * k[kb1 + du];
                d_c1 += q1 * k[kb2 + du];
                d_d1 += q1 * k[kb3 + du];
            }
            if use_four_regs {
                if d2 < head_dim {
                    let du = d2 as usize;
                    d_a0 += q2 * k[kb0 + du];
                    d_b0 += q2 * k[kb1 + du];
                    d_c0 += q2 * k[kb2 + du];
                    d_d0 += q2 * k[kb3 + du];
                }
                if d3 < head_dim {
                    let du = d3 as usize;
                    d_a1 += q3 * k[kb0 + du];
                    d_b1 += q3 * k[kb1 + du];
                    d_c1 += q3 * k[kb2 + du];
                    d_d1 += q3 * k[kb3 + du];
                }
            }

            let s0 = plane_sum(d_a0 + d_a1) * scale;
            let s1 = plane_sum(d_b0 + d_b1) * scale;
            let s2 = plane_sum(d_c0 + d_c1) * scale;
            let s3 = plane_sum(d_d0 + d_d1) * scale;

            let m01 = if s0 > s1 { s0 } else { s1 };
            let m23 = if s2 > s3 { s2 } else { s3 };
            let m_tile = if m01 > m23 { m01 } else { m23 };
            let m_new = if m_tile > m { m_tile } else { m };
            let alpha = if m_new > m { (m - m_new).exp() } else { 1.0f32 };
            let p0 = if s0 == m_new {
                1.0f32
            } else {
                (s0 - m_new).exp()
            };
            let p1 = if s1 == m_new {
                1.0f32
            } else {
                (s1 - m_new).exp()
            };
            let p2 = if s2 == m_new {
                1.0f32
            } else {
                (s2 - m_new).exp()
            };
            let p3 = if s3 == m_new {
                1.0f32
            } else {
                (s3 - m_new).exp()
            };
            m = m_new;
            l = l * alpha + ((p0 + p1) + (p2 + p3));

            if d0 < head_dim {
                let du = d0 as usize;
                let vo =
                    (p0 * v[kb0 + du] + p1 * v[kb1 + du]) + (p2 * v[kb2 + du] + p3 * v[kb3 + du]);
                o0 = o0 * alpha + vo;
            }
            if d1 < head_dim {
                let du = d1 as usize;
                let vo =
                    (p0 * v[kb0 + du] + p1 * v[kb1 + du]) + (p2 * v[kb2 + du] + p3 * v[kb3 + du]);
                o1 = o1 * alpha + vo;
            }
            if use_four_regs {
                if d2 < head_dim {
                    let du = d2 as usize;
                    let vo = (p0 * v[kb0 + du] + p1 * v[kb1 + du])
                        + (p2 * v[kb2 + du] + p3 * v[kb3 + du]);
                    o2 = o2 * alpha + vo;
                }
                if d3 < head_dim {
                    let du = d3 as usize;
                    let vo = (p0 * v[kb0 + du] + p1 * v[kb1 + du])
                        + (p2 * v[kb2 + du] + p3 * v[kb3 + du]);
                    o3 = o3 * alpha + vo;
                }
            }
            ki += 4u32;
        }

        while ki < k_end {
            let kv_base = (ki as usize * nkv + kvh) * hd;
            let mut dot_p = 0.0f32;
            if d0 < head_dim {
                dot_p += q0 * k[kv_base + d0 as usize];
            }
            if d1 < head_dim {
                dot_p += q1 * k[kv_base + d1 as usize];
            }
            if use_four_regs {
                if d2 < head_dim {
                    dot_p += q2 * k[kv_base + d2 as usize];
                }
                if d3 < head_dim {
                    dot_p += q3 * k[kv_base + d3 as usize];
                }
            }
            let score = plane_sum(dot_p) * scale;
            let alpha = if score > m { (m - score).exp() } else { 1.0f32 };
            let p_w = if score > m { 1.0f32 } else { (score - m).exp() };
            if score > m {
                l = l * alpha + 1.0f32;
                m = score;
            } else {
                l += p_w;
            }
            if d0 < head_dim {
                o0 = o0 * alpha + p_w * v[kv_base + d0 as usize];
            }
            if d1 < head_dim {
                o1 = o1 * alpha + p_w * v[kv_base + d1 as usize];
            }
            if use_four_regs {
                if d2 < head_dim {
                    o2 = o2 * alpha + p_w * v[kv_base + d2 as usize];
                }
                if d3 < head_dim {
                    o3 = o3 * alpha + p_w * v[kv_base + d3 as usize];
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

/// Dispatches register-resident `plane_sum` FlashAttention when supported, else
/// falls back to the shared-memory workgroup kernel.
#[allow(clippy::too_many_arguments)]
pub fn launch_flash_attention_dev(
    client: &Client,
    q: &Handle,
    k: &Handle,
    v: &Handle,
    out: &Handle,
    q_len: usize,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    causal: bool,
    pos_offset: usize,
    valid_kv: usize,
    scale: f32,
) {
    if head_dim == 0 || head_dim > 256 {
        panic!("flash_attention_gqa requires 1 <= head_dim <= 256 (got {head_dim})");
    }
    let q_sz = q_len * n_heads * head_dim;
    let kv_sz = kv_len * n_kv_heads * head_dim;
    if !causal
        && q_len >= 32
        && matches!(head_dim, 64 | 96 | 128)
        && super::gpu_fast_gemm::supports_f16(client)
        && super::gpu_fast_gemm::supports_vec4_u32(client)
    {
        let d_v4 = head_dim / 4;
        let needed_lds = 2 * 32 * (d_v4 + 1) * 8 + 32 * 33 * 4 + 3 * 32 * 4 + 512;
        if client.properties().hardware.max_shared_memory_size >= needed_lds {
            unsafe {
                super::gpu_wt_kernels::flash_attention_f16_tiled_kernel::launch_unchecked(
                    client,
                    CubeCount::Static(q_len.div_ceil(32) as u32, n_heads as u32, 1),
                    CubeDim::new_1d(128),
                    BufferArg::from_raw_parts(q.clone(), q_sz / 4),
                    BufferArg::from_raw_parts(k.clone(), kv_sz / 4),
                    BufferArg::from_raw_parts(v.clone(), kv_sz / 4),
                    BufferArg::from_raw_parts(out.clone(), q_sz / 4),
                    q_len as u32,
                    kv_len as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    valid_kv as u32,
                    scale,
                    d_v4,
                );
            }
            return;
        }
    }
    if let Some(ps) = fixed_plane_size(client) {
        if head_dim <= (4 * ps) as usize {
            let use_four = head_dim > (2 * ps) as usize;
            unsafe {
                flash_attention_gqa_plane_kernel::launch_unchecked(
                    client,
                    CubeCount::Static((q_len * n_heads) as u32, 1, 1),
                    CubeDim::new_1d(ps),
                    BufferArg::from_raw_parts(q.clone(), q_sz),
                    BufferArg::from_raw_parts(k.clone(), kv_sz),
                    BufferArg::from_raw_parts(v.clone(), kv_sz),
                    BufferArg::from_raw_parts(out.clone(), q_sz),
                    q_len as u32,
                    kv_len as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    u32::from(causal),
                    pos_offset as u32,
                    valid_kv as u32,
                    scale,
                    ps,
                    use_four,
                );
            }
            return;
        }
    }
    const QK_BLOCK: usize = 64;
    unsafe {
        flash_attention_gqa_dev_kernel::launch_unchecked(
            client,
            CubeCount::Static((q_len * n_heads) as u32, 1, 1),
            CubeDim::new_1d(QK_BLOCK as u32),
            BufferArg::from_raw_parts(q.clone(), q_sz),
            BufferArg::from_raw_parts(k.clone(), kv_sz),
            BufferArg::from_raw_parts(v.clone(), kv_sz),
            BufferArg::from_raw_parts(out.clone(), q_sz),
            q_len as u32,
            kv_len as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            u32::from(causal),
            pos_offset as u32,
            valid_kv as u32,
            scale,
            (QK_BLOCK / 2) as u32,
            QK_BLOCK,
        );
    }
}

// ---------------------------------------------------------------------------
// High-level launch helpers on device Handles
// ---------------------------------------------------------------------------

pub fn launch_linear_dev(
    client: &Client,
    x: &Handle,
    rows: usize,
    w: &GpuWeight,
    out: &Handle,
    zero_bias: &Handle,
    add_residual: bool,
    res_scale: f32,
) {
    let k = w.in_features;
    let n = w.out_features;
    let (b_h, b_len, has_bias) = match &w.bias {
        Some(bh) => (bh.clone(), n, 1u32),
        None => (zero_bias.clone(), 1usize, 0u32),
    };
    let add_r = u32::from(add_residual);

    // GEMV kernels only implement unscaled residual add (res_scale == 1.0); route
    // scaled single-row residuals (e.g. 1-frame Macaron FFN res_scale = 0.5) and
    // transposed `W^T` weights directly to GEMM.
    if rows == 0 || n == 0 || k == 0 {
        return;
    }

    // Fast transposed W^T GEMM paths (Q4_0 / Q8_0 / F16) work for any rows >= 1.
    // On Tensor Core / WMMA / Apple SIMDgroup-matrix GPUs, dispatch cooperative-matrix
    // kernels when `rows >= 2 * tm` and `k % 32 == 0` for 3-10x higher matmul throughput.
    match &w.kind {
        GpuWeightKind::PackedQ4_0Wt { scales_f16, qs_u32 } => {
            if let Some(cfg) = super::gpu_cmma_gemm::best_cmma_f16_f32_config(client)
                && rows >= (2 * cfg.tm) as usize
                && k.is_multiple_of(32)
            {
                let bm = cfg.block_m();
                let bn = cfg.block_n();
                unsafe {
                    super::gpu_cmma_gemm::gemm_q4_0_wt_cmma_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(rows.div_ceil(bm) as u32, n.div_ceil(bn) as u32, 1),
                        CubeDim::new_2d(cfg.plane_size, 4),
                        BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                        BufferArg::from_raw_parts(scales_f16.clone(), (k / 32) * (n / 4)),
                        BufferArg::from_raw_parts(qs_u32.clone(), (k / 8) * (n / 4)),
                        BufferArg::from_raw_parts(b_h, b_len),
                        BufferArg::from_raw_parts(out.clone(), rows * n),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                        add_r,
                        res_scale,
                        cfg.tm as usize,
                        cfg.tn as usize,
                        cfg.tk as usize,
                        cfg.plane_size as usize,
                    );
                }
                return;
            }
            if rows >= 160 {
                unsafe {
                    super::gpu_wt_kernels::gemm_q4_0_wt_64x128_bk32_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(rows.div_ceil(64) as u32, n.div_ceil(128) as u32, 1),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                        BufferArg::from_raw_parts(scales_f16.clone(), (k / 32) * (n / 4)),
                        BufferArg::from_raw_parts(qs_u32.clone(), (k / 8) * (n / 4)),
                        BufferArg::from_raw_parts(b_h, b_len),
                        BufferArg::from_raw_parts(out.clone(), rows * n / 4),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                        add_r,
                        res_scale,
                    );
                }
            } else {
                unsafe {
                    super::gpu_wt_kernels::gemm_q4_0_wt_32x128_bk32_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(rows.div_ceil(32) as u32, n.div_ceil(128) as u32, 1),
                        CubeDim::new_1d(128),
                        BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                        BufferArg::from_raw_parts(scales_f16.clone(), (k / 32) * (n / 4)),
                        BufferArg::from_raw_parts(qs_u32.clone(), (k / 8) * (n / 4)),
                        BufferArg::from_raw_parts(b_h, b_len),
                        BufferArg::from_raw_parts(out.clone(), rows * n / 4),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                        add_r,
                        res_scale,
                    );
                }
            }
            return;
        }
        GpuWeightKind::PackedQ8_0Wt { scales_f16, qs_u32 } => {
            if let Some(cfg) = super::gpu_cmma_gemm::best_cmma_f16_f32_config(client)
                && rows >= (2 * cfg.tm) as usize
                && k.is_multiple_of(32)
            {
                let bm = cfg.block_m();
                let bn = cfg.block_n();
                unsafe {
                    super::gpu_cmma_gemm::gemm_q8_0_wt_cmma_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(rows.div_ceil(bm) as u32, n.div_ceil(bn) as u32, 1),
                        CubeDim::new_2d(cfg.plane_size, 4),
                        BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                        BufferArg::from_raw_parts(scales_f16.clone(), (k / 32) * (n / 4)),
                        BufferArg::from_raw_parts(qs_u32.clone(), (k / 4) * (n / 4)),
                        BufferArg::from_raw_parts(b_h, b_len),
                        BufferArg::from_raw_parts(out.clone(), rows * n),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                        add_r,
                        res_scale,
                        cfg.tm as usize,
                        cfg.tn as usize,
                        cfg.tk as usize,
                        cfg.plane_size as usize,
                    );
                }
                return;
            }
            if rows >= 160 {
                unsafe {
                    super::gpu_wt_kernels::gemm_q8_0_wt_64x128_bk32_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(rows.div_ceil(64) as u32, n.div_ceil(128) as u32, 1),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                        BufferArg::from_raw_parts(scales_f16.clone(), (k / 32) * (n / 4)),
                        BufferArg::from_raw_parts(qs_u32.clone(), (k / 4) * (n / 4)),
                        BufferArg::from_raw_parts(b_h, b_len),
                        BufferArg::from_raw_parts(out.clone(), rows * n / 4),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                        add_r,
                        res_scale,
                    );
                }
            } else {
                unsafe {
                    super::gpu_wt_kernels::gemm_q8_0_wt_32x128_bk32_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(rows.div_ceil(32) as u32, n.div_ceil(128) as u32, 1),
                        CubeDim::new_1d(128),
                        BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                        BufferArg::from_raw_parts(scales_f16.clone(), (k / 32) * (n / 4)),
                        BufferArg::from_raw_parts(qs_u32.clone(), (k / 4) * (n / 4)),
                        BufferArg::from_raw_parts(b_h, b_len),
                        BufferArg::from_raw_parts(out.clone(), rows * n / 4),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                        add_r,
                        res_scale,
                    );
                }
            }
            return;
        }
        GpuWeightKind::PackedF16Wt(wh) => {
            if let Some(cfg) = super::gpu_cmma_gemm::best_cmma_f16_f32_config(client)
                && rows >= (2 * cfg.tm) as usize
                && k.is_multiple_of(32)
            {
                let bm = cfg.block_m();
                let bn = cfg.block_n();
                unsafe {
                    super::gpu_cmma_gemm::gemm_f16_wt_cmma_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(rows.div_ceil(bm) as u32, n.div_ceil(bn) as u32, 1),
                        CubeDim::new_2d(cfg.plane_size, 4),
                        BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                        BufferArg::from_raw_parts(wh.clone(), k * (n / 4)),
                        BufferArg::from_raw_parts(b_h, b_len),
                        BufferArg::from_raw_parts(out.clone(), rows * n),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                        add_r,
                        res_scale,
                        cfg.tm as usize,
                        cfg.tn as usize,
                        cfg.tk as usize,
                        cfg.plane_size as usize,
                    );
                }
                return;
            }
            if rows >= 160 {
                unsafe {
                    super::gpu_wt_kernels::gemm_f16_wt_64x128_bk16_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(rows.div_ceil(64) as u32, n.div_ceil(128) as u32, 1),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                        BufferArg::from_raw_parts(wh.clone(), k * (n / 4)),
                        BufferArg::from_raw_parts(b_h, b_len),
                        BufferArg::from_raw_parts(out.clone(), rows * n / 4),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                        add_r,
                        res_scale,
                    );
                }
            } else {
                unsafe {
                    super::gpu_wt_kernels::gemm_f16_wt_32x128_bk16_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(rows.div_ceil(32) as u32, n.div_ceil(128) as u32, 1),
                        CubeDim::new_1d(128),
                        BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                        BufferArg::from_raw_parts(wh.clone(), k * (n / 4)),
                        BufferArg::from_raw_parts(b_h, b_len),
                        BufferArg::from_raw_parts(out.clone(), rows * n / 4),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                        add_r,
                        res_scale,
                    );
                }
            }
            return;
        }
        _ => {}
    }

    if rows == 1 && !(add_residual && res_scale != 1.0) {
        let cubes_x = n.div_ceil(GEMV_ROWS_PER_CUBE) as u32;
        let count = CubeCount::Static(cubes_x, 1, 1);
        let max_units = client.properties().hardware.max_units_per_cube;
        if let Some(ps) = fixed_plane_size(client) {
            if let GpuWeightKind::PackedQ4_0 { scales, qs_u32 } = &w.kind {
                if k.is_multiple_of(32) && ps <= max_units {
                    unsafe {
                        super::gpu_wt_kernels::gemv_q4_0_4row_plane_kernel::launch_unchecked(
                            client,
                            count,
                            CubeDim::new_1d(ps),
                            BufferArg::from_raw_parts(x.clone(), k / 4),
                            BufferArg::from_raw_parts(scales.clone(), n * (k / 32)),
                            BufferArg::from_raw_parts(qs_u32.clone(), n * (k / 16)),
                            BufferArg::from_raw_parts(b_h, b_len),
                            BufferArg::from_raw_parts(out.clone(), n),
                            k as u32,
                            n as u32,
                            has_bias,
                            add_r,
                            ps,
                        );
                    }
                    return;
                }
            }
            if let GpuWeightKind::PackedQ8_0 { scales, qs_u32 } = &w.kind {
                if super::gpu_fast_gemm::supports_vec4_u32(client)
                    && k.is_multiple_of(32)
                    && ps <= max_units
                {
                    unsafe {
                        super::gpu_wt_kernels::gemv_q8_0_4row_plane_kernel::launch_unchecked(
                            client,
                            count,
                            CubeDim::new_1d(ps),
                            BufferArg::from_raw_parts(x.clone(), k / 4),
                            BufferArg::from_raw_parts(scales.clone(), n * (k / 32)),
                            BufferArg::from_raw_parts(qs_u32.clone(), n * (k / 16)),
                            BufferArg::from_raw_parts(b_h, b_len),
                            BufferArg::from_raw_parts(out.clone(), n),
                            k as u32,
                            n as u32,
                            has_bias,
                            add_r,
                            ps,
                        );
                    }
                    return;
                }
            }
            if ps.saturating_mul(GEMV_ROWS_PER_CUBE as u32) <= max_units {
                let dim = CubeDim::new_2d(ps, GEMV_ROWS_PER_CUBE as u32);
                match &w.kind {
                    GpuWeightKind::F32(wh) => unsafe {
                        gemv_f32_plane_kernel::launch_unchecked(
                            client,
                            count,
                            dim,
                            BufferArg::from_raw_parts(x.clone(), k),
                            BufferArg::from_raw_parts(wh.clone(), n * k),
                            BufferArg::from_raw_parts(b_h, b_len),
                            BufferArg::from_raw_parts(out.clone(), n),
                            k as u32,
                            n as u32,
                            has_bias,
                            add_r,
                            ps,
                        );
                    },
                    GpuWeightKind::PackedF16(wh) => {
                        assert!(
                            k.is_multiple_of(4),
                            "PackedF16 GEMV requires k_dim % 4 == 0 (got {k})"
                        );
                        unsafe {
                            super::gpu_fast_gemm::gemv_f16_vec4_plane_kernel::launch_unchecked(
                                client,
                                count,
                                dim,
                                BufferArg::from_raw_parts(x.clone(), k / 4),
                                BufferArg::from_raw_parts(wh.clone(), n * k / 4),
                                BufferArg::from_raw_parts(b_h, b_len),
                                BufferArg::from_raw_parts(out.clone(), n),
                                k as u32,
                                n as u32,
                                has_bias,
                                add_r,
                                ps,
                            );
                        }
                    }
                    GpuWeightKind::PackedBf16(wh) => {
                        if super::gpu_fast_gemm::supports_vec4_u32(client) && k.is_multiple_of(8) {
                            unsafe {
                                super::gpu_fast_gemm::gemv_bf16_vec4_plane_kernel::launch_unchecked(
                                    client,
                                    count,
                                    dim,
                                    BufferArg::from_raw_parts(x.clone(), k / 4),
                                    BufferArg::from_raw_parts(wh.clone(), n * k / 8),
                                    BufferArg::from_raw_parts(b_h, b_len),
                                    BufferArg::from_raw_parts(out.clone(), n),
                                    k as u32,
                                    n as u32,
                                    has_bias,
                                    add_r,
                                    ps,
                                );
                            }
                        } else {
                            unsafe {
                                gemv_bf16_plane_kernel::launch_unchecked(
                                    client,
                                    count,
                                    dim,
                                    BufferArg::from_raw_parts(x.clone(), k),
                                    BufferArg::from_raw_parts(wh.clone(), n * k / 2),
                                    BufferArg::from_raw_parts(b_h, b_len),
                                    BufferArg::from_raw_parts(out.clone(), n),
                                    k as u32,
                                    n as u32,
                                    has_bias,
                                    add_r,
                                    ps,
                                );
                            }
                        }
                    }
                    GpuWeightKind::PackedQ8_0 { scales, qs_u32 } => unsafe {
                        gemv_q8_0_plane_kernel::launch_unchecked(
                            client,
                            count,
                            dim,
                            BufferArg::from_raw_parts(x.clone(), k),
                            BufferArg::from_raw_parts(scales.clone(), n * (k / 32)),
                            BufferArg::from_raw_parts(qs_u32.clone(), n * (k / 4)),
                            BufferArg::from_raw_parts(b_h, b_len),
                            BufferArg::from_raw_parts(out.clone(), n),
                            k as u32,
                            n as u32,
                            has_bias,
                            add_r,
                            ps,
                        );
                    },
                    GpuWeightKind::PackedQ4_0 { scales, qs_u32 } => unsafe {
                        super::gpu_wt_kernels::gemv_q4_0_smem_kernel::launch_unchecked(
                            client,
                            count,
                            CubeDim::new_2d(GEMV_BLOCK as u32, GEMV_ROWS_PER_CUBE as u32),
                            BufferArg::from_raw_parts(x.clone(), k),
                            BufferArg::from_raw_parts(scales.clone(), n * (k / 32)),
                            BufferArg::from_raw_parts(qs_u32.clone(), n * (k / 8)),
                            BufferArg::from_raw_parts(b_h, b_len),
                            BufferArg::from_raw_parts(out.clone(), n),
                            k as u32,
                            n as u32,
                            has_bias,
                            add_r,
                        );
                    },
                    GpuWeightKind::PackedF16Wt(_)
                    | GpuWeightKind::PackedQ8_0Wt { .. }
                    | GpuWeightKind::PackedQ4_0Wt { .. } => unreachable!(),
                }
                return;
            }
        }
        let dim = CubeDim::new_2d(GEMV_BLOCK as u32, GEMV_ROWS_PER_CUBE as u32);
        match &w.kind {
            GpuWeightKind::F32(wh) => unsafe {
                gemv_f32_kernel::launch_unchecked(
                    client,
                    count,
                    dim,
                    BufferArg::from_raw_parts(x.clone(), k),
                    BufferArg::from_raw_parts(wh.clone(), n * k),
                    BufferArg::from_raw_parts(b_h, b_len),
                    BufferArg::from_raw_parts(out.clone(), n),
                    k as u32,
                    n as u32,
                    has_bias,
                    add_r,
                );
            },
            GpuWeightKind::PackedF16(wh) => unsafe {
                super::gpu_wt_kernels::gemv_f16_smem_kernel::launch_unchecked(
                    client,
                    count,
                    dim,
                    BufferArg::from_raw_parts(x.clone(), k / 4),
                    BufferArg::from_raw_parts(wh.clone(), n * k / 4),
                    BufferArg::from_raw_parts(b_h, b_len),
                    BufferArg::from_raw_parts(out.clone(), n),
                    k as u32,
                    n as u32,
                    has_bias,
                    add_r,
                );
            },
            GpuWeightKind::PackedBf16(wh) => unsafe {
                gemv_bf16_kernel::launch_unchecked(
                    client,
                    count,
                    dim,
                    BufferArg::from_raw_parts(x.clone(), k),
                    BufferArg::from_raw_parts(wh.clone(), n * k / 2),
                    BufferArg::from_raw_parts(b_h, b_len),
                    BufferArg::from_raw_parts(out.clone(), n),
                    k as u32,
                    n as u32,
                    has_bias,
                    add_r,
                );
            },
            GpuWeightKind::PackedQ8_0 { scales, qs_u32 } => unsafe {
                gemv_q8_0_kernel::launch_unchecked(
                    client,
                    count,
                    dim,
                    BufferArg::from_raw_parts(x.clone(), k),
                    BufferArg::from_raw_parts(scales.clone(), n * (k / 32)),
                    BufferArg::from_raw_parts(qs_u32.clone(), n * (k / 4)),
                    BufferArg::from_raw_parts(b_h, b_len),
                    BufferArg::from_raw_parts(out.clone(), n),
                    k as u32,
                    n as u32,
                    has_bias,
                    add_r,
                );
            },
            GpuWeightKind::PackedQ4_0 { scales, qs_u32 } => unsafe {
                super::gpu_wt_kernels::gemv_q4_0_smem_kernel::launch_unchecked(
                    client,
                    count,
                    dim,
                    BufferArg::from_raw_parts(x.clone(), k),
                    BufferArg::from_raw_parts(scales.clone(), n * (k / 32)),
                    BufferArg::from_raw_parts(qs_u32.clone(), n * (k / 8)),
                    BufferArg::from_raw_parts(b_h, b_len),
                    BufferArg::from_raw_parts(out.clone(), n),
                    k as u32,
                    n as u32,
                    has_bias,
                    add_r,
                );
            },
            GpuWeightKind::PackedF16Wt(_)
            | GpuWeightKind::PackedQ8_0Wt { .. }
            | GpuWeightKind::PackedQ4_0Wt { .. } => unreachable!(),
        }
        return;
    }

    // Fast small-batch GEMM for decoder prompt prefill and speculative verification
    // (`1 <= rows <= 16`): uses coalesced 4-row × multi-plane kernels (100% coalesced
    // k-contiguous weight loads shared via 2-5 KB LDS across 1/2/4 planes, zero register
    // spills, exact f32 input + f32 accumulation parity with GEMV).
    if rows <= 16 {
        let max_units = client.properties().hardware.max_units_per_cube;
        if let Some(ps) = fixed_plane_size(client) {
            let num_planes = if rows <= 4 {
                1usize
            } else if rows <= 8 {
                2usize
            } else {
                4usize
            };
            if ps.saturating_mul(num_planes as u32) <= max_units {
                match &w.kind {
                    GpuWeightKind::PackedF16(wh) if k.is_multiple_of(4) => {
                        unsafe {
                            super::gpu_wt_kernels::gemm_f16_4row_mplane_kernel::launch_unchecked(
                                client,
                                CubeCount::Static(n.div_ceil(4) as u32, 1, 1),
                                CubeDim::new_2d(ps, num_planes as u32),
                                BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                                BufferArg::from_raw_parts(wh.clone(), n * k / 4),
                                BufferArg::from_raw_parts(b_h, b_len),
                                BufferArg::from_raw_parts(out.clone(), rows * n),
                                rows as u32,
                                k as u32,
                                n as u32,
                                has_bias,
                                add_r,
                                res_scale,
                                ps,
                                num_planes,
                            );
                        }
                        return;
                    }
                    GpuWeightKind::PackedQ4_0 { scales, qs_u32 } if k.is_multiple_of(32) => {
                        unsafe {
                            super::gpu_wt_kernels::gemm_q4_0_4row_mplane_kernel::launch_unchecked(
                                client,
                                CubeCount::Static(n.div_ceil(4) as u32, 1, 1),
                                CubeDim::new_2d(ps, num_planes as u32),
                                BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                                BufferArg::from_raw_parts(scales.clone(), n * (k / 32)),
                                BufferArg::from_raw_parts(qs_u32.clone(), n * (k / 16)),
                                BufferArg::from_raw_parts(b_h, b_len),
                                BufferArg::from_raw_parts(out.clone(), rows * n),
                                rows as u32,
                                k as u32,
                                n as u32,
                                has_bias,
                                add_r,
                                res_scale,
                                ps,
                                num_planes,
                            );
                        }
                        return;
                    }
                    GpuWeightKind::PackedQ8_0 { scales, qs_u32 }
                        if k.is_multiple_of(32)
                            && super::gpu_fast_gemm::supports_vec4_u32(client) =>
                    {
                        unsafe {
                            super::gpu_wt_kernels::gemm_q8_0_4row_mplane_kernel::launch_unchecked(
                                client,
                                CubeCount::Static(n.div_ceil(4) as u32, 1, 1),
                                CubeDim::new_2d(ps, num_planes as u32),
                                BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                                BufferArg::from_raw_parts(scales.clone(), n * (k / 32)),
                                BufferArg::from_raw_parts(qs_u32.clone(), n * (k / 16)),
                                BufferArg::from_raw_parts(b_h, b_len),
                                BufferArg::from_raw_parts(out.clone(), rows * n),
                                rows as u32,
                                k as u32,
                                n as u32,
                                has_bias,
                                add_r,
                                res_scale,
                                ps,
                                num_planes,
                            );
                        }
                        return;
                    }
                    _ => {}
                }
            }
        }
    }

    // Use high-occupancy unrolled 32×64 tile for typical ASR sequence lengths (<= 160 rows),
    // reducing padding waste and doubling active workgroups on small/integrated GPUs.
    if rows <= 160 {
        let gx = n.div_ceil(REG_TILE_N) as u32;
        let gy = rows.div_ceil(REG_TILE_M_SMALL) as u32;
        let count = CubeCount::Static(gx, gy, 1);
        let dim = CubeDim::new_1d(128);
        match &w.kind {
            GpuWeightKind::F32(wh) => unsafe {
                gemm_f32_reg32x64_kernel::launch_unchecked(
                    client,
                    count,
                    dim,
                    BufferArg::from_raw_parts(x.clone(), rows * k),
                    BufferArg::from_raw_parts(wh.clone(), n * k),
                    BufferArg::from_raw_parts(b_h, b_len),
                    BufferArg::from_raw_parts(out.clone(), rows * n),
                    rows as u32,
                    k as u32,
                    n as u32,
                    has_bias,
                    add_r,
                    res_scale,
                );
            },
            GpuWeightKind::PackedF16(wh) => {
                if rows >= 48 && n >= 128 && n.is_multiple_of(128) {
                    unsafe {
                        super::gpu_fast_gemm::gemm_f16_pre_64x128_kernel::launch_unchecked(
                            client,
                            CubeCount::Static(n.div_ceil(128) as u32, rows.div_ceil(64) as u32, 1),
                            CubeDim::new_1d(256),
                            BufferArg::from_raw_parts(x.clone(), rows * k),
                            BufferArg::from_raw_parts(wh.clone(), n * k),
                            BufferArg::from_raw_parts(b_h, b_len),
                            BufferArg::from_raw_parts(out.clone(), rows * n),
                            rows as u32,
                            k as u32,
                            n as u32,
                            has_bias,
                            add_r,
                            res_scale,
                        );
                    }
                } else {
                    unsafe {
                        super::gpu_fast_gemm::gemm_f16_pre_32x64_kernel::launch_unchecked(
                            client,
                            count,
                            dim,
                            BufferArg::from_raw_parts(x.clone(), rows * k),
                            BufferArg::from_raw_parts(wh.clone(), n * k),
                            BufferArg::from_raw_parts(b_h, b_len),
                            BufferArg::from_raw_parts(out.clone(), rows * n),
                            rows as u32,
                            k as u32,
                            n as u32,
                            has_bias,
                            add_r,
                            res_scale,
                        );
                    }
                }
            }
            GpuWeightKind::PackedBf16(wh) => unsafe {
                gemm_bf16_reg32x64_kernel::launch_unchecked(
                    client,
                    count,
                    dim,
                    BufferArg::from_raw_parts(x.clone(), rows * k),
                    BufferArg::from_raw_parts(wh.clone(), n * k / 2),
                    BufferArg::from_raw_parts(b_h, b_len),
                    BufferArg::from_raw_parts(out.clone(), rows * n),
                    rows as u32,
                    k as u32,
                    n as u32,
                    has_bias,
                    add_r,
                    res_scale,
                );
            },
            GpuWeightKind::PackedQ8_0 { scales, qs_u32 } => unsafe {
                gemm_q8_0_reg32x64_kernel::launch_unchecked(
                    client,
                    count,
                    dim,
                    BufferArg::from_raw_parts(x.clone(), rows * k),
                    BufferArg::from_raw_parts(scales.clone(), n * (k / 32)),
                    BufferArg::from_raw_parts(qs_u32.clone(), n * (k / 4)),
                    BufferArg::from_raw_parts(b_h, b_len),
                    BufferArg::from_raw_parts(out.clone(), rows * n),
                    rows as u32,
                    k as u32,
                    n as u32,
                    has_bias,
                    add_r,
                    res_scale,
                );
            },
            GpuWeightKind::PackedQ4_0 { scales, qs_u32 } => unsafe {
                super::gpu_wt_kernels::gemm_q4_0_reg32x64_kernel::launch_unchecked(
                    client,
                    count,
                    dim,
                    BufferArg::from_raw_parts(x.clone(), rows * k),
                    BufferArg::from_raw_parts(scales.clone(), n * (k / 32)),
                    BufferArg::from_raw_parts(qs_u32.clone(), n * (k / 8)),
                    BufferArg::from_raw_parts(b_h, b_len),
                    BufferArg::from_raw_parts(out.clone(), rows * n),
                    rows as u32,
                    k as u32,
                    n as u32,
                    has_bias,
                    add_r,
                    res_scale,
                );
            },
            GpuWeightKind::PackedF16Wt(_)
            | GpuWeightKind::PackedQ8_0Wt { .. }
            | GpuWeightKind::PackedQ4_0Wt { .. } => unreachable!(),
        }
        return;
    }

    let gx = n.div_ceil(REG_TILE_N) as u32;
    let gy = rows.div_ceil(REG_TILE_M) as u32;
    let count = CubeCount::Static(gx, gy, 1);
    let dim = CubeDim::new_1d(256);
    match &w.kind {
        GpuWeightKind::F32(wh) => unsafe {
            gemm_f32_reg64_kernel::launch_unchecked(
                client,
                count,
                dim,
                BufferArg::from_raw_parts(x.clone(), rows * k),
                BufferArg::from_raw_parts(wh.clone(), n * k),
                BufferArg::from_raw_parts(b_h, b_len),
                BufferArg::from_raw_parts(out.clone(), rows * n),
                rows as u32,
                k as u32,
                n as u32,
                has_bias,
                add_r,
                res_scale,
            );
        },
        GpuWeightKind::PackedF16(wh) => {
            if n >= 128 && n.is_multiple_of(128) {
                unsafe {
                    super::gpu_fast_gemm::gemm_f16_pre_64x128_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(n.div_ceil(128) as u32, rows.div_ceil(64) as u32, 1),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(x.clone(), rows * k),
                        BufferArg::from_raw_parts(wh.clone(), n * k),
                        BufferArg::from_raw_parts(b_h, b_len),
                        BufferArg::from_raw_parts(out.clone(), rows * n),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                        add_r,
                        res_scale,
                    );
                }
            } else {
                unsafe {
                    super::gpu_fast_gemm::gemm_f16_pre_32x64_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(n.div_ceil(64) as u32, rows.div_ceil(32) as u32, 1),
                        CubeDim::new_1d(128),
                        BufferArg::from_raw_parts(x.clone(), rows * k),
                        BufferArg::from_raw_parts(wh.clone(), n * k),
                        BufferArg::from_raw_parts(b_h, b_len),
                        BufferArg::from_raw_parts(out.clone(), rows * n),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                        add_r,
                        res_scale,
                    );
                }
            }
        }
        GpuWeightKind::PackedBf16(wh) => unsafe {
            gemm_bf16_reg64_kernel::launch_unchecked(
                client,
                count,
                dim,
                BufferArg::from_raw_parts(x.clone(), rows * k),
                BufferArg::from_raw_parts(wh.clone(), n * k / 2),
                BufferArg::from_raw_parts(b_h, b_len),
                BufferArg::from_raw_parts(out.clone(), rows * n),
                rows as u32,
                k as u32,
                n as u32,
                has_bias,
                add_r,
                res_scale,
            );
        },
        GpuWeightKind::PackedQ8_0 { scales, qs_u32 } => unsafe {
            gemm_q8_0_reg64_kernel::launch_unchecked(
                client,
                count,
                dim,
                BufferArg::from_raw_parts(x.clone(), rows * k),
                BufferArg::from_raw_parts(scales.clone(), n * (k / 32)),
                BufferArg::from_raw_parts(qs_u32.clone(), n * (k / 4)),
                BufferArg::from_raw_parts(b_h, b_len),
                BufferArg::from_raw_parts(out.clone(), rows * n),
                rows as u32,
                k as u32,
                n as u32,
                has_bias,
                add_r,
                res_scale,
            );
        },
        GpuWeightKind::PackedQ4_0 { scales, qs_u32 } => unsafe {
            super::gpu_wt_kernels::gemm_q4_0_reg32x64_kernel::launch_unchecked(
                client,
                CubeCount::Static(
                    n.div_ceil(REG_TILE_N) as u32,
                    rows.div_ceil(REG_TILE_M_SMALL) as u32,
                    1,
                ),
                CubeDim::new_1d(128),
                BufferArg::from_raw_parts(x.clone(), rows * k),
                BufferArg::from_raw_parts(scales.clone(), n * (k / 32)),
                BufferArg::from_raw_parts(qs_u32.clone(), n * (k / 8)),
                BufferArg::from_raw_parts(b_h, b_len),
                BufferArg::from_raw_parts(out.clone(), rows * n),
                rows as u32,
                k as u32,
                n as u32,
                has_bias,
                add_r,
                res_scale,
            );
        },
        GpuWeightKind::PackedF16Wt(_)
        | GpuWeightKind::PackedQ8_0Wt { .. }
        | GpuWeightKind::PackedQ4_0Wt { .. } => unreachable!(),
    }
}

fn launch_rmsnorm_dev(
    client: &Client,
    x: &Handle,
    w: &Handle,
    out: &Handle,
    rows: usize,
    dim: usize,
    eps: f32,
) {
    if let Some(ps) = fixed_plane_size(client) {
        if ps <= client.properties().hardware.max_units_per_cube {
            unsafe {
                super::gpu_wt_kernels::rmsnorm_plane_kernel::launch_unchecked(
                    client,
                    CubeCount::Static(rows as u32, 1, 1),
                    CubeDim::new_1d(ps),
                    BufferArg::from_raw_parts(x.clone(), rows * dim),
                    BufferArg::from_raw_parts(w.clone(), dim),
                    BufferArg::from_raw_parts(out.clone(), rows * dim),
                    dim as u32,
                    eps,
                    ps,
                );
            }
            return;
        }
    }
    const BLOCK: usize = 256;
    unsafe {
        super::cubecl_kernels::rmsnorm_kernel::launch_unchecked(
            client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(BLOCK as u32),
            BufferArg::from_raw_parts(x.clone(), rows * dim),
            BufferArg::from_raw_parts(w.clone(), dim),
            BufferArg::from_raw_parts(out.clone(), rows * dim),
            dim as u32,
            eps,
            (BLOCK / 2) as u32,
            BLOCK,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_enc_qkv_split_rope_dev(
    client: &Client,
    qkv: &Handle,
    q_norm: &Handle,
    k_norm: &Handle,
    q_out: &Handle,
    k_out: &Handle,
    v_out: &Handle,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    eps: f32,
    theta: f32,
) {
    let h_dim = n_heads * head_dim;
    let ln_theta = theta.ln();
    if let Some(ps) = fixed_plane_size(client) {
        if head_dim <= (4 * ps) as usize && ps <= client.properties().hardware.max_units_per_cube {
            let use_two = (head_dim / 2) > ps as usize;
            unsafe {
                super::gpu_wt_kernels::enc_qkv_split_rmsnorm_rope_plane_kernel::launch_unchecked(
                    client,
                    CubeCount::Static(n_heads as u32, seq_len as u32, 1),
                    CubeDim::new_1d(ps),
                    BufferArg::from_raw_parts(qkv.clone(), seq_len * 3 * h_dim),
                    BufferArg::from_raw_parts(q_norm.clone(), head_dim),
                    BufferArg::from_raw_parts(k_norm.clone(), head_dim),
                    BufferArg::from_raw_parts(q_out.clone(), seq_len * h_dim),
                    BufferArg::from_raw_parts(k_out.clone(), seq_len * h_dim),
                    BufferArg::from_raw_parts(v_out.clone(), seq_len * h_dim),
                    n_heads as u32,
                    head_dim as u32,
                    eps,
                    ln_theta,
                    ps,
                    use_two,
                );
            }
            return;
        }
    }
    const BLOCK: usize = 64;
    unsafe {
        super::gpu_wt_kernels::enc_qkv_split_rmsnorm_rope_smem_kernel::launch_unchecked(
            client,
            CubeCount::Static(n_heads as u32, seq_len as u32, 1),
            CubeDim::new_1d(BLOCK as u32),
            BufferArg::from_raw_parts(qkv.clone(), seq_len * 3 * h_dim),
            BufferArg::from_raw_parts(q_norm.clone(), head_dim),
            BufferArg::from_raw_parts(k_norm.clone(), head_dim),
            BufferArg::from_raw_parts(q_out.clone(), seq_len * h_dim),
            BufferArg::from_raw_parts(k_out.clone(), seq_len * h_dim),
            BufferArg::from_raw_parts(v_out.clone(), seq_len * h_dim),
            n_heads as u32,
            head_dim as u32,
            eps,
            ln_theta,
            (BLOCK / 2) as u32,
            BLOCK,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_dec_qkv_rope_append_dev(
    client: &Client,
    qkv: &Handle,
    q_norm: &Handle,
    k_norm: &Handle,
    q_out: &Handle,
    k_cache: &Handle,
    v_cache: &Handle,
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_len: usize,
    pos_offset: usize,
    eps: f32,
    theta: f32,
) {
    let h_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let qkv_stride = h_dim + 2 * kv_dim;
    let ln_theta = theta.ln();
    if let Some(ps) = fixed_plane_size(client) {
        if head_dim <= (4 * ps) as usize && ps <= client.properties().hardware.max_units_per_cube {
            let use_two = (head_dim / 2) > ps as usize;
            unsafe {
                super::gpu_wt_kernels::dec_qkv_rope_append_plane_kernel::launch_unchecked(
                    client,
                    CubeCount::Static(n_heads as u32, seq_len as u32, 1),
                    CubeDim::new_1d(ps),
                    BufferArg::from_raw_parts(qkv.clone(), seq_len * qkv_stride),
                    BufferArg::from_raw_parts(q_norm.clone(), head_dim),
                    BufferArg::from_raw_parts(k_norm.clone(), head_dim),
                    BufferArg::from_raw_parts(q_out.clone(), seq_len * h_dim),
                    BufferArg::from_raw_parts(k_cache.clone(), max_len * kv_dim),
                    BufferArg::from_raw_parts(v_cache.clone(), max_len * kv_dim),
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    pos_offset as u32,
                    eps,
                    ln_theta,
                    ps,
                    use_two,
                );
            }
            return;
        }
    }
    const BLOCK: usize = 64;
    unsafe {
        super::gpu_wt_kernels::dec_qkv_rope_append_smem_kernel::launch_unchecked(
            client,
            CubeCount::Static(n_heads as u32, seq_len as u32, 1),
            CubeDim::new_1d(BLOCK as u32),
            BufferArg::from_raw_parts(qkv.clone(), seq_len * qkv_stride),
            BufferArg::from_raw_parts(q_norm.clone(), head_dim),
            BufferArg::from_raw_parts(k_norm.clone(), head_dim),
            BufferArg::from_raw_parts(q_out.clone(), seq_len * h_dim),
            BufferArg::from_raw_parts(k_cache.clone(), max_len * kv_dim),
            BufferArg::from_raw_parts(v_cache.clone(), max_len * kv_dim),
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            pos_offset as u32,
            eps,
            ln_theta,
            (BLOCK / 2) as u32,
            BLOCK,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_flash_decode_or_attn_dev(
    client: &Client,
    q: &Handle,
    k: &Handle,
    v: &Handle,
    out: &Handle,
    part_o: &Handle,
    part_m: &Handle,
    part_l: &Handle,
    max_splits: usize,
    q_len: usize,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    causal: bool,
    pos_offset: usize,
    valid_kv: usize,
    scale: f32,
) {
    let eff_kv = valid_kv.min(kv_len);
    if q_len == 1 && !causal && eff_kv >= 64 {
        if let Some(ps) = fixed_plane_size(client) {
            if head_dim <= (4 * ps) as usize
                && ps <= client.properties().hardware.max_units_per_cube
            {
                let n_splits = if eff_kv >= 256 { 8usize } else { 4usize }
                    .min(max_splits)
                    .min(eff_kv / 16);
                if n_splits >= 2 {
                    let use_four = head_dim > (2 * ps) as usize;
                    let kv_sz = kv_len * n_kv_heads * head_dim;
                    unsafe {
                        super::gpu_wt_kernels::flash_decode_split_plane_kernel::launch_unchecked(
                            client,
                            CubeCount::Static(n_heads as u32, n_splits as u32, 1),
                            CubeDim::new_1d(ps),
                            BufferArg::from_raw_parts(q.clone(), n_heads * head_dim),
                            BufferArg::from_raw_parts(k.clone(), kv_sz),
                            BufferArg::from_raw_parts(v.clone(), kv_sz),
                            BufferArg::from_raw_parts(
                                part_o.clone(),
                                n_heads * n_splits * head_dim,
                            ),
                            BufferArg::from_raw_parts(part_m.clone(), n_heads * n_splits),
                            BufferArg::from_raw_parts(part_l.clone(), n_heads * n_splits),
                            n_heads as u32,
                            n_kv_heads as u32,
                            head_dim as u32,
                            eff_kv as u32,
                            n_splits as u32,
                            scale,
                            ps,
                            use_four,
                        );
                        super::gpu_wt_kernels::flash_decode_combine_kernel::launch_unchecked(
                            client,
                            CubeCount::Static(n_heads as u32, 1, 1),
                            CubeDim::new_1d(ps),
                            BufferArg::from_raw_parts(
                                part_o.clone(),
                                n_heads * n_splits * head_dim,
                            ),
                            BufferArg::from_raw_parts(part_m.clone(), n_heads * n_splits),
                            BufferArg::from_raw_parts(part_l.clone(), n_heads * n_splits),
                            BufferArg::from_raw_parts(out.clone(), n_heads * head_dim),
                            head_dim as u32,
                            n_splits as u32,
                            ps,
                            use_four,
                        );
                    }
                    return;
                }
            }
        }
    }
    launch_flash_attention_dev(
        client, q, k, v, out, q_len, kv_len, n_heads, n_kv_heads, head_dim, causal, pos_offset,
        valid_kv, scale,
    );
}

#[allow(clippy::too_many_arguments)]
fn launch_ffn_swiglu_dev(
    client: &Client,
    x: &Handle,
    rows: usize,
    gate: &GpuWeight,
    up: &GpuWeight,
    g_scratch: &Handle,
    u_scratch: &Handle,
    out_act: &Handle,
    zero_bias: &Handle,
) {
    let k = gate.in_features;
    let n = gate.out_features;
    if rows == 0 || n == 0 || k == 0 {
        return;
    }
    assert_eq!(
        (up.in_features, up.out_features),
        (k, n),
        "FFN gate/up shape mismatch"
    );
    let max_bindings = client.properties().hardware.max_bindings;
    let max_units = client.properties().hardware.max_units_per_cube;
    // On Tensor Core / WMMA / Apple SIMDgroup-matrix GPUs, prefer two CMMA GEMMs +
    // elementwise SwiGLU over SIMT fused SwiGLU so 100% of encoder FFN FLOPs use CMMA.
    let prefer_cmma = super::gpu_cmma_gemm::best_cmma_f16_f32_config(client)
        .is_some_and(|cfg| rows >= (2 * cfg.tm) as usize && k.is_multiple_of(32));
    if gate.bias.is_some() == up.bias.is_some() {
        let has_bias = u32::from(gate.bias.is_some());
        let (bg, bg_len) = match &gate.bias {
            Some(b) => (b.clone(), n),
            None => (zero_bias.clone(), 1),
        };
        let (bu, bu_len) = match &up.bias {
            Some(b) => (b.clone(), n),
            None => (zero_bias.clone(), 1),
        };
        match (&gate.kind, &up.kind) {
            (
                GpuWeightKind::PackedQ4_0Wt {
                    scales_f16: gs,
                    qs_u32: gq,
                },
                GpuWeightKind::PackedQ4_0Wt {
                    scales_f16: us,
                    qs_u32: uq,
                },
            ) if !prefer_cmma && max_bindings >= 8 => {
                unsafe {
                    super::gpu_wt_kernels::gemm_q4_0_wt_32x64_swiglu_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(rows.div_ceil(32) as u32, n.div_ceil(64) as u32, 1),
                        CubeDim::new_1d(128),
                        BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                        BufferArg::from_raw_parts(gs.clone(), (k / 32) * (n / 4)),
                        BufferArg::from_raw_parts(gq.clone(), (k / 8) * (n / 4)),
                        BufferArg::from_raw_parts(bg, bg_len),
                        BufferArg::from_raw_parts(us.clone(), (k / 32) * (n / 4)),
                        BufferArg::from_raw_parts(uq.clone(), (k / 8) * (n / 4)),
                        BufferArg::from_raw_parts(bu, bu_len),
                        BufferArg::from_raw_parts(out_act.clone(), rows * n / 4),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                    );
                }
                return;
            }
            (
                GpuWeightKind::PackedQ8_0Wt {
                    scales_f16: gs,
                    qs_u32: gq,
                },
                GpuWeightKind::PackedQ8_0Wt {
                    scales_f16: us,
                    qs_u32: uq,
                },
            ) if !prefer_cmma && max_bindings >= 8 => {
                unsafe {
                    super::gpu_wt_kernels::gemm_q8_0_wt_32x64_swiglu_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(rows.div_ceil(32) as u32, n.div_ceil(64) as u32, 1),
                        CubeDim::new_1d(128),
                        BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                        BufferArg::from_raw_parts(gs.clone(), (k / 32) * (n / 4)),
                        BufferArg::from_raw_parts(gq.clone(), (k / 4) * (n / 4)),
                        BufferArg::from_raw_parts(bg, bg_len),
                        BufferArg::from_raw_parts(us.clone(), (k / 32) * (n / 4)),
                        BufferArg::from_raw_parts(uq.clone(), (k / 4) * (n / 4)),
                        BufferArg::from_raw_parts(bu, bu_len),
                        BufferArg::from_raw_parts(out_act.clone(), rows * n / 4),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                    );
                }
                return;
            }
            (GpuWeightKind::PackedF16Wt(wg), GpuWeightKind::PackedF16Wt(wu)) if !prefer_cmma => {
                unsafe {
                    super::gpu_wt_kernels::gemm_f16_wt_32x64_swiglu_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(rows.div_ceil(32) as u32, n.div_ceil(64) as u32, 1),
                        CubeDim::new_1d(128),
                        BufferArg::from_raw_parts(x.clone(), rows * k / 4),
                        BufferArg::from_raw_parts(wg.clone(), k * (n / 4)),
                        BufferArg::from_raw_parts(bg, bg_len),
                        BufferArg::from_raw_parts(wu.clone(), k * (n / 4)),
                        BufferArg::from_raw_parts(bu, bu_len),
                        BufferArg::from_raw_parts(out_act.clone(), rows * n / 4),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                    );
                }
                return;
            }
            (
                GpuWeightKind::PackedQ4_0 {
                    scales: gs,
                    qs_u32: gq,
                },
                GpuWeightKind::PackedQ4_0 {
                    scales: us,
                    qs_u32: uq,
                },
            ) if rows == 1 && k.is_multiple_of(32) && max_bindings >= 8 => {
                if let Some(ps) = fixed_plane_size(client)
                    && ps <= max_units
                {
                    let cubes_x = n.div_ceil(2) as u32;
                    unsafe {
                        super::gpu_wt_kernels::gemv_q4_0_vec2_swiglu_plane_kernel::launch_unchecked(
                            client,
                            CubeCount::Static(cubes_x, 1, 1),
                            CubeDim::new_1d(ps),
                            BufferArg::from_raw_parts(x.clone(), k / 4),
                            BufferArg::from_raw_parts(gs.clone(), n * (k / 32)),
                            BufferArg::from_raw_parts(gq.clone(), n * (k / 16)),
                            BufferArg::from_raw_parts(bg, bg_len),
                            BufferArg::from_raw_parts(us.clone(), n * (k / 32)),
                            BufferArg::from_raw_parts(uq.clone(), n * (k / 16)),
                            BufferArg::from_raw_parts(bu, bu_len),
                            BufferArg::from_raw_parts(out_act.clone(), n),
                            k as u32,
                            n as u32,
                            has_bias,
                            ps,
                        );
                    }
                    return;
                }
            }
            (
                GpuWeightKind::PackedQ8_0 {
                    scales: gs,
                    qs_u32: gq,
                },
                GpuWeightKind::PackedQ8_0 {
                    scales: us,
                    qs_u32: uq,
                },
            ) if rows == 1
                && k.is_multiple_of(32)
                && max_bindings >= 8
                && super::gpu_fast_gemm::supports_vec4_u32(client) =>
            {
                if let Some(ps) = fixed_plane_size(client) {
                    if ps.saturating_mul(GEMV_ROWS_PER_CUBE as u32) <= max_units {
                        let cubes_x = n.div_ceil(GEMV_ROWS_PER_CUBE) as u32;
                        unsafe {
                            super::gpu_fast_gemm::gemv_q8_0_vec4_swiglu_plane_kernel::launch_unchecked(
                                client,
                                CubeCount::Static(cubes_x, 1, 1),
                                CubeDim::new_2d(ps, GEMV_ROWS_PER_CUBE as u32),
                                BufferArg::from_raw_parts(x.clone(), k / 4),
                                BufferArg::from_raw_parts(gs.clone(), n * (k / 32)),
                                BufferArg::from_raw_parts(gq.clone(), n * (k / 16)),
                                BufferArg::from_raw_parts(bg, bg_len),
                                BufferArg::from_raw_parts(us.clone(), n * (k / 32)),
                                BufferArg::from_raw_parts(uq.clone(), n * (k / 16)),
                                BufferArg::from_raw_parts(bu, bu_len),
                                BufferArg::from_raw_parts(out_act.clone(), n),
                                k as u32,
                                n as u32,
                                has_bias,
                                ps,
                            );
                        }
                        return;
                    }
                }
            }
            // Keep small-M (`rows <= 16`) `PackedF16` on the `f32`-input / `f32`-accumulating
            // `gemm_f16_4row_mplane_kernel` path below so decoder speculative verification matches
            // single-token greedy arithmetic instead of rounding activations/partial sums to `f16`.
            (GpuWeightKind::PackedF16(wg), GpuWeightKind::PackedF16(wu)) if rows > 16 => {
                unsafe {
                    super::gpu_fast_gemm::gemm_f16_pre_32x64_swiglu_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(n.div_ceil(64) as u32, rows.div_ceil(32) as u32, 1),
                        CubeDim::new_1d(128),
                        BufferArg::from_raw_parts(x.clone(), rows * k),
                        BufferArg::from_raw_parts(wg.clone(), n * k),
                        BufferArg::from_raw_parts(bg, bg_len),
                        BufferArg::from_raw_parts(wu.clone(), n * k),
                        BufferArg::from_raw_parts(bu, bu_len),
                        BufferArg::from_raw_parts(out_act.clone(), rows * n),
                        rows as u32,
                        k as u32,
                        n as u32,
                        has_bias,
                    );
                }
                return;
            }
            _ => {}
        }
    }
    launch_linear_dev(client, x, rows, gate, g_scratch, zero_bias, false, 1.0);
    launch_linear_dev(client, x, rows, up, u_scratch, zero_bias, false, 1.0);
    launch_swiglu_dev(client, g_scratch, u_scratch, out_act, rows * n);
}

fn launch_swiglu_dev(client: &Client, g: &Handle, u: &Handle, out: &Handle, n: usize) {
    let count = calculate_cube_count_elemwise(client, n, CubeDim::new_1d(ELEMWISE_BLOCK as u32));
    unsafe {
        super::cubecl_kernels::swiglu_kernel::launch_unchecked(
            client,
            count,
            CubeDim::new_1d(ELEMWISE_BLOCK as u32),
            BufferArg::from_raw_parts(g.clone(), n),
            BufferArg::from_raw_parts(u.clone(), n),
            BufferArg::from_raw_parts(out.clone(), n),
            n as u32,
        );
    }
}

// ---------------------------------------------------------------------------
// Complete GPU-Resident Cohere2 Encoder + Decoder Session
// ---------------------------------------------------------------------------

struct GpuEncLayer {
    ffn1_norm: Handle,
    ffn1_gate: GpuWeight,
    ffn1_up: GpuWeight,
    ffn1_down: GpuWeight,
    attn_norm: Handle,
    attn_qkv: GpuWeight,
    attn_o: GpuWeight,
    q_norm: Handle,
    k_norm: Handle,
    conv_norm: Handle,
    conv_pw1: GpuWeight,
    dw_w: Handle,
    dw_b: Handle,
    conv_pw2: GpuWeight,
    ffn2_norm: Handle,
    ffn2_gate: GpuWeight,
    ffn2_up: GpuWeight,
    ffn2_down: GpuWeight,
}

struct GpuDecLayer {
    self_norm: Handle,
    self_qkv: GpuWeight,
    self_o: GpuWeight,
    self_q_norm: Handle,
    self_k_norm: Handle,
    cross_norm: Handle,
    cross_q: GpuWeight,
    cross_k: GpuWeight,
    cross_v: GpuWeight,
    cross_o: GpuWeight,
    cross_q_norm: Handle,
    cross_k_norm: Handle,
    ffn_norm: Handle,
    ffn_gate: GpuWeight,
    ffn_up: GpuWeight,
    ffn_down: GpuWeight,
}

struct GpuSubsampler {
    channels: usize,
    conv0_w: Handle,
    conv0_b: Handle,
    conv2_w: Handle,
    conv2_b: Handle,
    conv3_w: Handle,
    conv3_w_f16: Option<Handle>,
    conv3_b: Handle,
    conv5_w: Handle,
    conv5_b: Handle,
    conv6_w: Handle,
    conv6_w_f16: Option<Handle>,
    conv6_b: Handle,
    out: GpuWeight,
}

/// Complete device-resident Cohere Transcribe 2 execution session.
///
/// Uploads every encoder/decoder weight matrix **once** and runs full 24/48-layer
/// encoding and 4/8-layer autoregressive decoding asynchronously on GPU with batched
/// K-step token readbacks and zero per-layer host round-trips.
pub struct GpuCohere2Session {
    client: Client,
    device_name: String,
    quant_policy: GpuQuantPolicy,
    loaded_from_cache: bool,
    subsampler: GpuSubsampler,
    enc_layers: Vec<GpuEncLayer>,
    enc_final_norm: Handle,
    projector: GpuWeight,
    dec_layers: Vec<GpuDecLayer>,
    dec_embed: GpuWeight,
    dec_final_norm: Handle,
    // Lazily uploaded padded `align.ctc` head (0 VRAM / 0 load time unless word_timestamps requested).
    align_ctc_cache: std::sync::OnceLock<Option<(GpuWeight, usize)>>,
    // Shared immutable zero bias for bias-free layers (eliminates per-launch alloc).
    zero_bias: Handle,
    enc_hidden: usize,
    enc_inter: usize,
    enc_heads: usize,
    enc_head_dim: usize,
    enc_conv_k: usize,
    enc_eps: f32,
    enc_theta: f32,
    enc_ffn_scale: f32,
    dec_hidden: usize,
    dec_inter: usize,
    dec_heads: usize,
    dec_kv_heads: usize,
    dec_head_dim: usize,
    dec_vocab: usize,
    dec_eps: f32,
    dec_theta: f32,
    dec_max_len: usize,
}

impl GpuCohere2Session {
    /// Returns the hardware packing capability mask used to validate weight caches.
    pub fn backend_caps(client: &Client) -> u32 {
        let mut caps = 0u32;
        if super::gpu_fast_gemm::supports_f16(client) {
            caps |= super::weight_cache::CAP_USE_F16;
        }
        if super::gpu_fast_gemm::supports_vec4_u32(client) {
            caps |= super::weight_cache::CAP_VEC4_U32;
        }
        if fixed_plane_size(client).is_some() {
            caps |= super::weight_cache::CAP_FIXED_PLANE;
        }
        caps
    }

    /// Uploads all encoder + projector + decoder weights once into GPU VRAM using `policy`.
    pub fn upload(
        client: Client,
        device_name: String,
        encoder: &FastConformerEncoder,
        projector: &LinearWeight,
        decoder: &Cohere2Decoder,
        policy: GpuQuantPolicy,
    ) -> Result<Self> {
        Self::upload_cached(
            client,
            device_name,
            encoder,
            projector,
            decoder,
            policy,
            None,
        )
    }

    /// Uploads all weights using an optional single-file mmap'd repacked weight cache.
    ///
    /// On cache hit, repacked `PackedF16` / `PackedBf16` / `PackedQ8_0` / `F32` blobs
    /// are streamed straight from the validated mmap without CPU conversion or
    /// quantization. On miss or validation failure, weights are repacked live and the
    /// sidecar cache is written atomically (best-effort).
    pub fn upload_cached(
        client: Client,
        device_name: String,
        encoder: &FastConformerEncoder,
        projector: &LinearWeight,
        decoder: &Cohere2Decoder,
        policy: GpuQuantPolicy,
        cache_source: Option<&std::path::Path>,
    ) -> Result<Self> {
        let ec = &encoder.config;
        let dc = &decoder.config;
        if ec.head_dim == 0 || ec.head_dim > 256 || dc.head_dim == 0 || dc.head_dim > 256 {
            return Err(EngineError::InvalidInput(format!(
                "GPU session requires 1 <= head_dim <= 256 (enc={}, dec={})",
                ec.head_dim, dc.head_dim
            )));
        }
        if dc.vocab_size == 0 || dc.max_length == 0 {
            return Err(EngineError::InvalidInput(
                "GPU session requires vocab_size > 0 and max_length > 0".into(),
            ));
        }

        // Pre-fuse Q+K+V weights once so cache slot counts/shapes and live uploads stay in lockstep.
        let mut enc_qkvs = Vec::with_capacity(encoder.layers.len());
        for l in &encoder.layers {
            enc_qkvs.push(LinearWeight::concat_rows(&[
                &l.attn.q, &l.attn.k, &l.attn.v,
            ])?);
        }
        let mut dec_qkvs = Vec::with_capacity(decoder.layers.len());
        for l in &decoder.layers {
            dec_qkvs.push(LinearWeight::concat_rows(&[
                &l.self_q, &l.self_k, &l.self_v,
            ])?);
        }

        // Enumerate the exact upload sequence once so cache count and upfront
        // validation can never drift from the actual layer uploads.
        let mut expected_slots: Vec<(&LinearWeight, bool)> =
            Vec::with_capacity(3 + encoder.layers.len() * 10 + decoder.layers.len() * 9);
        expected_slots.push((&encoder.subsampler.out, false));
        for (i, l) in encoder.layers.iter().enumerate() {
            expected_slots.extend([
                (&l.ffn1.gate, false),
                (&l.ffn1.up, false),
                (&l.ffn1.down, false),
                (&enc_qkvs[i], false),
                (&l.attn.o, false),
                (&l.conv.pw1, false),
                (&l.conv.pw2, false),
                (&l.ffn2.gate, false),
                (&l.ffn2.up, false),
                (&l.ffn2.down, false),
            ]);
        }
        for (i, l) in decoder.layers.iter().enumerate() {
            expected_slots.extend([
                (&dec_qkvs[i], true),
                (&l.self_o, true),
                (&l.cross_q, true),
                (&l.cross_k, true),
                (&l.cross_v, true),
                (&l.cross_o, true),
                (&l.ffn_gate, true),
                (&l.ffn_up, true),
                (&l.ffn_down, true),
            ]);
        }
        expected_slots.push((projector, false));
        expected_slots.push((&decoder.embed, true));

        let caps = Self::backend_caps(&client);
        let cache_target = cache_source
            .and_then(|src| super::weight_cache::WeightCacheTarget::for_source(src, policy, caps));
        let mapped_cache = cache_target
            .as_ref()
            .and_then(super::weight_cache::MappedWeightCache::open)
            .filter(|m| {
                m.entry_count() == expected_slots.len()
                    && expected_slots.iter().enumerate().all(|(idx, (w, _))| {
                        m.entry(idx).is_some_and(|e| {
                            e.out_features as usize == w.out_features()
                                && e.in_features as usize == w.in_features()
                                && e.has_bias == w.bias().is_some()
                        })
                    })
            });
        let mut cache_cursor = 0usize;
        let mut cache_builder = if mapped_cache.is_none() {
            cache_target.clone().and_then(|target| {
                match super::weight_cache::WeightCacheBuilder::create(target, expected_slots.len())
                {
                    Ok(b) => Some(b),
                    Err(err) => {
                        eprintln!("starling-engine: failed to create GPU weight cache ({err})");
                        None
                    }
                }
            })
        } else {
            None
        };
        let used_cache = mapped_cache.is_some();

        let mut upload_w = |w: &LinearWeight, is_decoder: bool| -> Result<GpuWeight> {
            let idx = cache_cursor;
            cache_cursor += 1;
            if let Some(mapped) = mapped_cache.as_ref() {
                let (entry, primary, secondary, bias) = mapped.get(idx).ok_or_else(|| {
                    EngineError::InvalidInput("validated weight cache entry missing".into())
                })?;
                return GpuWeight::upload_from_cache_entry(
                    &client, entry, primary, secondary, bias,
                )
                .ok_or_else(|| {
                    EngineError::InvalidInput("validated weight cache entry malformed".into())
                });
            }
            GpuWeight::upload_with_cache(&client, w, policy, is_decoder, cache_builder.as_mut())
        };

        let up_f32 = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
        let up_f16_opt = |v: &[f32]| -> Option<Handle> {
            if policy == GpuQuantPolicy::Bf16
                || !super::gpu_fast_gemm::supports_f16(&client)
                || !super::gpu_fast_gemm::supports_vec4_u32(&client)
            {
                return None;
            }
            if v.iter().any(|&x| !x.is_finite() || x.abs() > 65000.0) {
                return None;
            }
            let bits: Vec<u16> = v
                .iter()
                .map(|&x| half::f16::from_f32(x).to_bits())
                .collect();
            Some(client.create_from_slice(u16::as_bytes(&bits)))
        };
        let sub = &encoder.subsampler;
        let subsampler = GpuSubsampler {
            channels: sub.channels,
            conv0_w: up_f32(&sub.conv0_w),
            conv0_b: up_f32(&sub.conv0_b),
            conv2_w: up_f32(&sub.conv2_w),
            conv2_b: up_f32(&sub.conv2_b),
            conv3_w: up_f32(&sub.conv3_w),
            conv3_w_f16: up_f16_opt(&sub.conv3_w),
            conv3_b: up_f32(&sub.conv3_b),
            conv5_w: up_f32(&sub.conv5_w),
            conv5_b: up_f32(&sub.conv5_b),
            conv6_w: up_f32(&sub.conv6_w),
            conv6_w_f16: up_f16_opt(&sub.conv6_w),
            conv6_b: up_f32(&sub.conv6_b),
            out: upload_w(&sub.out, false)?,
        };
        let ec = &encoder.config;
        let dc = &decoder.config;
        let check_ffn = |name: &str,
                         gate: &LinearWeight,
                         up: &LinearWeight,
                         in_d: usize,
                         out_d: usize|
         -> Result<()> {
            if (gate.in_features(), gate.out_features()) != (in_d, out_d) {
                return Err(EngineError::ShapeMismatch {
                    name: format!("{name}.gate"),
                    expected: vec![out_d, in_d],
                    actual: vec![gate.out_features(), gate.in_features()],
                });
            }
            if (up.in_features(), up.out_features()) != (in_d, out_d) {
                return Err(EngineError::ShapeMismatch {
                    name: format!("{name}.up"),
                    expected: vec![out_d, in_d],
                    actual: vec![up.out_features(), up.in_features()],
                });
            }
            Ok(())
        };
        let mut enc_layers = Vec::with_capacity(encoder.layers.len());
        for (i, l) in encoder.layers.iter().enumerate() {
            check_ffn(
                &format!("enc.{i}.ffn1"),
                &l.ffn1.gate,
                &l.ffn1.up,
                ec.hidden_size,
                ec.intermediate_size,
            )?;
            check_ffn(
                &format!("enc.{i}.ffn2"),
                &l.ffn2.gate,
                &l.ffn2.up,
                ec.hidden_size,
                ec.intermediate_size,
            )?;
            enc_layers.push(GpuEncLayer {
                ffn1_norm: up_f32(&l.ffn1.norm),
                ffn1_gate: upload_w(&l.ffn1.gate, false)?,
                ffn1_up: upload_w(&l.ffn1.up, false)?,
                ffn1_down: upload_w(&l.ffn1.down, false)?,
                attn_norm: up_f32(&l.attn.norm),
                attn_qkv: upload_w(&enc_qkvs[i], false)?,
                attn_o: upload_w(&l.attn.o, false)?,
                q_norm: up_f32(&l.attn.q_norm),
                k_norm: up_f32(&l.attn.k_norm),
                conv_norm: up_f32(&l.conv.norm),
                conv_pw1: upload_w(&l.conv.pw1, false)?,
                dw_w: up_f32(&l.conv.dw_weight),
                dw_b: up_f32(&l.conv.dw_bias),
                conv_pw2: upload_w(&l.conv.pw2, false)?,
                ffn2_norm: up_f32(&l.ffn2.norm),
                ffn2_gate: upload_w(&l.ffn2.gate, false)?,
                ffn2_up: upload_w(&l.ffn2.up, false)?,
                ffn2_down: upload_w(&l.ffn2.down, false)?,
            });
        }
        let mut dec_layers = Vec::with_capacity(decoder.layers.len());
        for (i, l) in decoder.layers.iter().enumerate() {
            check_ffn(
                &format!("dec.{i}.ffn"),
                &l.ffn_gate,
                &l.ffn_up,
                dc.hidden_size,
                dc.intermediate_size,
            )?;
            dec_layers.push(GpuDecLayer {
                self_norm: up_f32(&l.self_norm),
                self_qkv: upload_w(&dec_qkvs[i], true)?,
                self_o: upload_w(&l.self_o, true)?,
                self_q_norm: up_f32(&l.self_q_norm),
                self_k_norm: up_f32(&l.self_k_norm),
                cross_norm: up_f32(&l.cross_norm),
                cross_q: upload_w(&l.cross_q, true)?,
                cross_k: upload_w(&l.cross_k, true)?,
                cross_v: upload_w(&l.cross_v, true)?,
                cross_o: upload_w(&l.cross_o, true)?,
                cross_q_norm: up_f32(&l.cross_q_norm),
                cross_k_norm: up_f32(&l.cross_k_norm),
                ffn_norm: up_f32(&l.ffn_norm),
                ffn_gate: upload_w(&l.ffn_gate, true)?,
                ffn_up: upload_w(&l.ffn_up, true)?,
                ffn_down: upload_w(&l.ffn_down, true)?,
            });
        }
        let proj = upload_w(projector, false)?;
        let dec_embed = upload_w(&decoder.embed, true)?;
        drop(upload_w);
        debug_assert_eq!(cache_cursor, expected_slots.len());
        if !used_cache {
            if let Some(builder) = cache_builder {
                if let Err(err) = builder.finish() {
                    eprintln!("starling-engine: failed to write GPU weight cache ({err})");
                }
            }
        }
        Ok(Self {
            zero_bias: client.create_from_slice(f32::as_bytes(&[0.0f32])),
            subsampler,
            enc_final_norm: up_f32(&encoder.final_norm),
            projector: proj,
            dec_embed,
            quant_policy: policy,
            loaded_from_cache: used_cache,
            dec_final_norm: up_f32(&decoder.final_norm),
            align_ctc_cache: std::sync::OnceLock::new(),
            enc_layers,
            dec_layers,
            client,
            device_name,
            enc_hidden: ec.hidden_size,
            enc_inter: ec.intermediate_size,
            enc_heads: ec.num_heads,
            enc_head_dim: ec.head_dim,
            enc_conv_k: ec.conv_kernel_size,
            enc_eps: ec.rms_norm_eps,
            enc_theta: ec.rope_theta,
            enc_ffn_scale: ec.ffn_residual_scale,
            dec_hidden: dc.hidden_size,
            dec_inter: dc.intermediate_size,
            dec_heads: dc.num_heads,
            dec_kv_heads: dc.num_kv_heads,
            dec_head_dim: dc.head_dim,
            dec_vocab: dc.vocab_size,
            dec_eps: dc.rms_norm_eps,
            dec_theta: dc.rope_theta,
            dec_max_len: dc.max_length,
        })
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn quant_policy(&self) -> GpuQuantPolicy {
        self.quant_policy
    }

    /// Returns `true` when GPU weights were streamed from the mmap'd sidecar cache.
    pub fn loaded_from_cache(&self) -> bool {
        self.loaded_from_cache
    }

    /// Runs the 3-stage ConvSubsampler entirely on GPU, keeping output `h: [t_enc, H_enc]`
    /// resident in VRAM with zero CPU round-trip.
    pub fn run_subsampler_dev(
        &self,
        mel: &[f32],
        t_in: usize,
        f_in: usize,
        valid_in: usize,
        cancel: &CancelToken,
    ) -> Result<(Handle, usize, usize)> {
        cancel.check()?;
        use crate::conformer::subsampling_step_len;
        let sub = &self.subsampler;
        let c = sub.channels;
        let f32_b = std::mem::size_of::<f32>();
        let v0 = valid_in.min(t_in);
        let mut x0 = vec![0.0f32; t_in * f_in];
        x0[..v0 * f_in].copy_from_slice(&mel[..v0 * f_in]);
        let x0_h = self.client.create_from_slice(f32::as_bytes(&x0));

        let t1 = subsampling_step_len(t_in, 3, 2, 1);
        let f1 = subsampling_step_len(f_in, 3, 2, 1);
        let v1 = subsampling_step_len(v0, 3, 2, 1);
        let n1 = c * t1 * f1;
        let h1 = self.client.empty(n1 * f32_b);
        let dim = CubeDim::new_1d(ELEMWISE_BLOCK as u32);
        let plane1 = t1 * f1;
        unsafe {
            if plane1 > 0 && c > 0 {
                super::gpu_wt_kernels::conv2d_c1_3x3_s2_p1_silu_tiled_kernel::launch_unchecked(
                    &self.client,
                    CubeCount::Static(plane1.div_ceil(64) as u32, c.div_ceil(16) as u32, 1),
                    CubeDim::new_1d(64),
                    BufferArg::from_raw_parts(x0_h, t_in * f_in),
                    BufferArg::from_raw_parts(sub.conv0_w.clone(), c * 9),
                    BufferArg::from_raw_parts(sub.conv0_b.clone(), c),
                    BufferArg::from_raw_parts(h1.clone(), n1),
                    c as u32,
                    t_in as u32,
                    f_in as u32,
                    t1 as u32,
                    f1 as u32,
                    v1 as u32,
                );
            }
        }

        let t2 = subsampling_step_len(t1, 3, 2, 1);
        let f2 = subsampling_step_len(f1, 3, 2, 1);
        let v2 = subsampling_step_len(v1, 3, 2, 1);
        let n2 = c * t2 * f2;
        let h2_dw = self.client.empty(n2 * f32_b);
        let h2 = self.client.empty(n2 * f32_b);
        unsafe {
            let cnt2 = calculate_cube_count_elemwise(&self.client, n2, dim);
            super::gpu_fast_gemm::conv2d_dw_3x3_s2_p1_kernel::launch_unchecked(
                &self.client,
                cnt2.clone(),
                dim,
                BufferArg::from_raw_parts(h1, n1),
                BufferArg::from_raw_parts(sub.conv2_w.clone(), c * 9),
                BufferArg::from_raw_parts(sub.conv2_b.clone(), c),
                BufferArg::from_raw_parts(h2_dw.clone(), n2),
                n2 as u32,
                t1 as u32,
                f1 as u32,
                t2 as u32,
                f2 as u32,
                v2 as u32,
                0u32,
            );
            let sp2 = t2 * f2;
            if let Some(ref w3_f16) = sub.conv3_w_f16
                && c.is_multiple_of(16)
                && sp2.is_multiple_of(4)
            {
                super::gpu_wt_kernels::conv2d_pw1x1_silu_f16_kernel::launch_unchecked(
                    &self.client,
                    CubeCount::Static(sp2.div_ceil(128) as u32, c.div_ceil(32) as u32, 1),
                    CubeDim::new_1d(128),
                    BufferArg::from_raw_parts(h2_dw, n2 / 4),
                    BufferArg::from_raw_parts(w3_f16.clone(), c * (c / 4)),
                    BufferArg::from_raw_parts(sub.conv3_b.clone(), c),
                    BufferArg::from_raw_parts(h2.clone(), n2 / 4),
                    c as u32,
                    c as u32,
                    sp2 as u32,
                    f2 as u32,
                    v2 as u32,
                );
            } else {
                super::gpu_fast_gemm::conv2d_pw1x1_silu_kernel::launch_unchecked(
                    &self.client,
                    CubeCount::Static(sp2.div_ceil(32) as u32, c.div_ceil(32) as u32, 1),
                    dim,
                    BufferArg::from_raw_parts(h2_dw, n2),
                    BufferArg::from_raw_parts(sub.conv3_w.clone(), c * c),
                    BufferArg::from_raw_parts(sub.conv3_b.clone(), c),
                    BufferArg::from_raw_parts(h2.clone(), n2),
                    c as u32,
                    c as u32,
                    sp2 as u32,
                    f2 as u32,
                    v2 as u32,
                );
            }
        }

        let t3 = subsampling_step_len(t2, 3, 2, 1);
        let f3 = subsampling_step_len(f2, 3, 2, 1);
        let v3 = subsampling_step_len(v2, 3, 2, 1);
        let n3 = c * t3 * f3;
        let h3_dw = self.client.empty(n3 * f32_b);
        let h3 = self.client.empty(n3 * f32_b);
        let flat = self.client.empty(n3 * f32_b);
        unsafe {
            let cnt3 = calculate_cube_count_elemwise(&self.client, n3, dim);
            super::gpu_fast_gemm::conv2d_dw_3x3_s2_p1_kernel::launch_unchecked(
                &self.client,
                cnt3.clone(),
                dim,
                BufferArg::from_raw_parts(h2, n2),
                BufferArg::from_raw_parts(sub.conv5_w.clone(), c * 9),
                BufferArg::from_raw_parts(sub.conv5_b.clone(), c),
                BufferArg::from_raw_parts(h3_dw.clone(), n3),
                n3 as u32,
                t2 as u32,
                f2 as u32,
                t3 as u32,
                f3 as u32,
                v3 as u32,
                0u32,
            );
            let sp3 = t3 * f3;
            if let Some(ref w6_f16) = sub.conv6_w_f16
                && c.is_multiple_of(16)
                && sp3.is_multiple_of(4)
            {
                super::gpu_wt_kernels::conv2d_pw1x1_silu_f16_kernel::launch_unchecked(
                    &self.client,
                    CubeCount::Static(sp3.div_ceil(128) as u32, c.div_ceil(32) as u32, 1),
                    CubeDim::new_1d(128),
                    BufferArg::from_raw_parts(h3_dw, n3 / 4),
                    BufferArg::from_raw_parts(w6_f16.clone(), c * (c / 4)),
                    BufferArg::from_raw_parts(sub.conv6_b.clone(), c),
                    BufferArg::from_raw_parts(h3.clone(), n3 / 4),
                    c as u32,
                    c as u32,
                    sp3 as u32,
                    f3 as u32,
                    v3 as u32,
                );
            } else {
                super::gpu_fast_gemm::conv2d_pw1x1_silu_kernel::launch_unchecked(
                    &self.client,
                    CubeCount::Static(sp3.div_ceil(32) as u32, c.div_ceil(32) as u32, 1),
                    dim,
                    BufferArg::from_raw_parts(h3_dw, n3),
                    BufferArg::from_raw_parts(sub.conv6_w.clone(), c * c),
                    BufferArg::from_raw_parts(sub.conv6_b.clone(), c),
                    BufferArg::from_raw_parts(h3.clone(), n3),
                    c as u32,
                    c as u32,
                    sp3 as u32,
                    f3 as u32,
                    v3 as u32,
                );
            }
            super::gpu_fast_gemm::subsampler_ctf_to_tcf_kernel::launch_unchecked(
                &self.client,
                cnt3,
                dim,
                BufferArg::from_raw_parts(h3, n3),
                BufferArg::from_raw_parts(flat.clone(), n3),
                n3 as u32,
                c as u32,
                t3 as u32,
                f3 as u32,
            );
        }

        let h_out = self.client.empty(t3 * self.enc_hidden * f32_b);
        launch_linear_dev(
            &self.client,
            &flat,
            t3,
            &sub.out,
            &h_out,
            &self.zero_bias,
            false,
            1.0,
        );
        Ok((h_out, t3, v3))
    }

    /// Runs ALL encoder layers + final RMSNorm + multimodal projector fully on GPU,
    /// keeping `enc_proj` resident in VRAM as a `Handle` (plus optional tapped layers).
    pub fn run_encoder_dev(
        &self,
        sub_out: &[f32],
        t_enc: usize,
        valid_enc: usize,
        tap_layers: &[usize],
        cancel: &CancelToken,
    ) -> Result<(Handle, Vec<(usize, Vec<f32>)>)> {
        let expected = t_enc
            .checked_mul(self.enc_hidden)
            .ok_or_else(|| EngineError::InvalidInput("encoder input shape overflow".into()))?;
        if t_enc == 0 || sub_out.len() != expected {
            return Err(EngineError::InvalidInput(format!(
                "run_encoder_dev input len {} != {t_enc} * {}",
                sub_out.len(),
                self.enc_hidden
            )));
        }
        cancel.check()?;
        let h = self.client.create_from_slice(f32::as_bytes(sub_out));
        self.run_encoder_from_handle(h, t_enc, valid_enc, tap_layers, cancel)
    }

    /// Runs ALL encoder layers starting from a GPU-resident `sub_out` handle.
    pub fn run_encoder_from_handle(
        &self,
        h: Handle,
        t_enc: usize,
        valid_enc: usize,
        tap_layers: &[usize],
        cancel: &CancelToken,
    ) -> Result<(Handle, Vec<(usize, Vec<f32>)>)> {
        let (enc_proj, tapped, _) =
            self.run_encoder_from_handle_with_ctc(h, t_enc, valid_enc, tap_layers, None, cancel)?;
        Ok((enc_proj, tapped))
    }

    /// Runs ALL encoder layers starting from a GPU-resident `sub_out` handle, optionally
    /// computing the `align.ctc` projection directly on GPU at `ctc_head.0` to avoid a
    /// costly CPU `[t_enc, 768] @ [14965, 768]^T` matmul during word-timestamp alignment.
    #[allow(clippy::type_complexity)]
    pub fn run_encoder_from_handle_with_ctc(
        &self,
        h: Handle,
        t_enc: usize,
        valid_enc: usize,
        tap_layers: &[usize],
        ctc_head: Option<(usize, &LinearWeight)>,
        cancel: &CancelToken,
    ) -> Result<(Handle, Vec<(usize, Vec<f32>)>, Option<Vec<f32>>)> {
        if t_enc == 0 {
            return Err(EngineError::InvalidInput(
                "run_encoder_from_handle received t_enc == 0".into(),
            ));
        }
        cancel.check()?;
        let h_dim = self.enc_hidden;
        let inter = self.enc_inter;
        let h_sz = t_enc * h_dim;
        let i_sz = t_enc * inter;
        let f32_b = std::mem::size_of::<f32>();

        let max_bindings = self.client.properties().hardware.max_bindings;
        let cmma_cfg = super::gpu_cmma_gemm::best_cmma_f16_f32_config(&self.client);
        let is_fused_pair = |g: &GpuWeight, u: &GpuWeight| -> bool {
            if g.bias.is_some() != u.bias.is_some() {
                return false;
            }
            let prefer_cmma = cmma_cfg.is_some_and(|cfg| {
                t_enc >= (2 * cfg.tm) as usize && g.in_features.is_multiple_of(32)
            });
            match (&g.kind, &u.kind) {
                (GpuWeightKind::PackedQ4_0Wt { .. }, GpuWeightKind::PackedQ4_0Wt { .. })
                | (GpuWeightKind::PackedQ8_0Wt { .. }, GpuWeightKind::PackedQ8_0Wt { .. }) => {
                    !prefer_cmma && max_bindings >= 8
                }
                (GpuWeightKind::PackedF16Wt(_), GpuWeightKind::PackedF16Wt(_)) => !prefer_cmma,
                (GpuWeightKind::PackedF16(_), GpuWeightKind::PackedF16(_)) => t_enc > 16,
                _ => false,
            }
        };
        let needs_ffn_scratch = self.enc_layers.iter().any(|l| {
            !is_fused_pair(&l.ffn1_gate, &l.ffn1_up) || !is_fused_pair(&l.ffn2_gate, &l.ffn2_up)
        });
        let u = self.client.empty(h_sz * f32_b);
        let (g, v_ff) = if needs_ffn_scratch {
            (
                self.client.empty(i_sz * f32_b),
                self.client.empty(i_sz * f32_b),
            )
        } else {
            (self.zero_bias.clone(), self.zero_bias.clone())
        };
        let act = self.client.empty(i_sz * f32_b);
        let qkv = self.client.empty(h_sz * 3 * f32_b);
        let q = self.client.empty(h_sz * f32_b);
        let k = self.client.empty(h_sz * f32_b);
        let v = self.client.empty(h_sz * f32_b);
        let attn = self.client.empty(h_sz * f32_b);
        let pw1 = self.client.empty(h_sz * 2 * f32_b);
        let glu = self.client.empty(h_sz * f32_b);
        let dw = self.client.empty(h_sz * f32_b);

        let gpu_ctc: Option<(usize, &GpuWeight, usize)> = ctc_head.and_then(|(layer_idx, w)| {
            let orig_out = w.out_features();
            let cached = self.align_ctc_cache.get_or_init(|| {
                let padded = w.pad_out_features_to_multiple(4).ok()?;
                let gw =
                    GpuWeight::upload_with_policy(&self.client, &padded, self.quant_policy, false)
                        .ok()?;
                Some((gw, orig_out))
            });
            cached.as_ref().map(|(gw, orig)| (layer_idx, gw, *orig))
        });
        let mut ctc_out_handle: Option<(Handle, usize, usize)> = None;

        let scale = 1.0 / (self.enc_head_dim as f32).sqrt();
        let pad = (self.enc_conv_k - 1) / 2;
        let mut tapped_handles: Vec<(usize, Handle)> = Vec::new();

        for (li, l) in self.enc_layers.iter().enumerate() {
            cancel.check()?;
            // 1. FFN1 (fused gate+up+SwiGLU + fused 0.5 * down(...) + h)
            launch_rmsnorm_dev(
                &self.client,
                &h,
                &l.ffn1_norm,
                &u,
                t_enc,
                h_dim,
                self.enc_eps,
            );
            launch_ffn_swiglu_dev(
                &self.client,
                &u,
                t_enc,
                &l.ffn1_gate,
                &l.ffn1_up,
                &g,
                &v_ff,
                &act,
                &self.zero_bias,
            );
            launch_linear_dev(
                &self.client,
                &act,
                t_enc,
                &l.ffn1_down,
                &h,
                &self.zero_bias,
                true,
                self.enc_ffn_scale,
            );

            // 2. Bidirectional Self-Attention (fused QKV GEMM + fused QK RMSNorm/RoPE/split + FlashAttn + residual)
            launch_rmsnorm_dev(
                &self.client,
                &h,
                &l.attn_norm,
                &u,
                t_enc,
                h_dim,
                self.enc_eps,
            );
            launch_linear_dev(
                &self.client,
                &u,
                t_enc,
                &l.attn_qkv,
                &qkv,
                &self.zero_bias,
                false,
                1.0,
            );
            launch_enc_qkv_split_rope_dev(
                &self.client,
                &qkv,
                &l.q_norm,
                &l.k_norm,
                &q,
                &k,
                &v,
                t_enc,
                self.enc_heads,
                self.enc_head_dim,
                self.enc_eps,
                self.enc_theta,
            );
            launch_flash_attention_dev(
                &self.client,
                &q,
                &k,
                &v,
                &attn,
                t_enc,
                t_enc,
                self.enc_heads,
                self.enc_heads,
                self.enc_head_dim,
                false,
                0,
                valid_enc,
                scale,
            );
            launch_linear_dev(
                &self.client,
                &attn,
                t_enc,
                &l.attn_o,
                &h,
                &self.zero_bias,
                true,
                1.0,
            );

            // 3. Conv Module (pw1 -> GLU+mask -> BN-folded DWConv1d+SiLU -> fused pw2+residual)
            launch_rmsnorm_dev(
                &self.client,
                &h,
                &l.conv_norm,
                &u,
                t_enc,
                h_dim,
                self.enc_eps,
            );
            launch_linear_dev(
                &self.client,
                &u,
                t_enc,
                &l.conv_pw1,
                &pw1,
                &self.zero_bias,
                false,
                1.0,
            );
            let glu_cnt = calculate_cube_count_elemwise(
                &self.client,
                h_sz,
                CubeDim::new_1d(ELEMWISE_BLOCK as u32),
            );
            unsafe {
                glu_mask_dev_kernel::launch_unchecked(
                    &self.client,
                    glu_cnt.clone(),
                    CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                    BufferArg::from_raw_parts(pw1.clone(), h_sz * 2),
                    BufferArg::from_raw_parts(glu.clone(), h_sz),
                    h_sz as u32,
                    h_dim as u32,
                    valid_enc as u32,
                );
                super::cubecl_kernels::depthwise_conv1d_kernel::launch_unchecked(
                    &self.client,
                    glu_cnt,
                    CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                    BufferArg::from_raw_parts(glu.clone(), h_sz),
                    BufferArg::from_raw_parts(l.dw_w.clone(), h_dim * self.enc_conv_k),
                    BufferArg::from_raw_parts(l.dw_b.clone(), h_dim),
                    BufferArg::from_raw_parts(dw.clone(), h_sz),
                    h_sz as u32,
                    t_enc as u32,
                    h_dim as u32,
                    self.enc_conv_k as u32,
                    pad as u32,
                    1u32,
                );
            }
            launch_linear_dev(
                &self.client,
                &dw,
                t_enc,
                &l.conv_pw2,
                &h,
                &self.zero_bias,
                true,
                1.0,
            );

            // 4. FFN2 (fused 0.5 * down(...) + h)
            launch_rmsnorm_dev(
                &self.client,
                &h,
                &l.ffn2_norm,
                &u,
                t_enc,
                h_dim,
                self.enc_eps,
            );
            launch_ffn_swiglu_dev(
                &self.client,
                &u,
                t_enc,
                &l.ffn2_gate,
                &l.ffn2_up,
                &g,
                &v_ff,
                &act,
                &self.zero_bias,
            );
            launch_linear_dev(
                &self.client,
                &act,
                t_enc,
                &l.ffn2_down,
                &h,
                &self.zero_bias,
                true,
                self.enc_ffn_scale,
            );

            if let Some((ctc_li, ctc_w, orig_vocab)) = gpu_ctc
                && li == ctc_li
            {
                let padded_vocab = ctc_w.out_features;
                let ctc_h = self.client.empty(t_enc * padded_vocab * f32_b);
                launch_linear_dev(
                    &self.client,
                    &h,
                    t_enc,
                    ctc_w,
                    &ctc_h,
                    &self.zero_bias,
                    false,
                    1.0,
                );
                ctc_out_handle = Some((ctc_h, padded_vocab, orig_vocab));
            }

            let need_cpu_ctc_tap =
                gpu_ctc.is_none() && ctc_head.is_some_and(|(ctc_li, _)| ctc_li == li);
            if tap_layers.contains(&li) || need_cpu_ctc_tap {
                let copy = self.client.empty(h_sz * f32_b);
                let cnt = calculate_cube_count_elemwise(
                    &self.client,
                    h_sz,
                    CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                );
                unsafe {
                    kv_append_dev_kernel::launch_unchecked(
                        &self.client,
                        cnt,
                        CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                        BufferArg::from_raw_parts(copy.clone(), h_sz),
                        BufferArg::from_raw_parts(h.clone(), h_sz),
                        0u32,
                        h_sz as u32,
                    );
                }
                tapped_handles.push((li, copy));
            }
        }

        // Final norm + multimodal projector (output stays resident in VRAM!)
        launch_rmsnorm_dev(
            &self.client,
            &h,
            &self.enc_final_norm,
            &u,
            t_enc,
            h_dim,
            self.enc_eps,
        );
        let enc_proj = self.client.empty(t_enc * self.dec_hidden * f32_b);
        launch_linear_dev(
            &self.client,
            &u,
            t_enc,
            &self.projector,
            &enc_proj,
            &self.zero_bias,
            false,
            1.0,
        );

        // Batch read back all requested alignment taps + optional GPU CTC logits in ONE sync.
        let mut tapped = Vec::with_capacity(tapped_handles.len());
        let mut ctc_logits = None;
        if !tapped_handles.is_empty() || ctc_out_handle.is_some() {
            cancel.check()?;
            let mut handles: Vec<Handle> = tapped_handles.iter().map(|(_, h)| h.clone()).collect();
            if let Some((ref ch, _, _)) = ctc_out_handle {
                handles.push(ch.clone());
            }
            let expected_n = handles.len();
            let mut buffers = self
                .client
                .read(handles)
                .map_err(|e| EngineError::Backend {
                    backend: self.device_name.clone(),
                    message: format!("GPU alignment tap readback failed: {e:?}"),
                })?;
            if buffers.len() != expected_n {
                return Err(EngineError::Backend {
                    backend: self.device_name.clone(),
                    message: format!(
                        "GPU alignment tap readback count mismatch: got {}, expected {expected_n}",
                        buffers.len()
                    ),
                });
            }
            if let Some((_, padded_vocab, orig_vocab)) = ctc_out_handle {
                let bytes = buffers.pop().expect("ctc buffer");
                let raw = f32::from_bytes(&bytes);
                if raw.len() < t_enc * padded_vocab {
                    return Err(EngineError::Backend {
                        backend: self.device_name.clone(),
                        message: format!(
                            "truncated GPU CTC readback: got {} floats, expected {}",
                            raw.len(),
                            t_enc * padded_vocab
                        ),
                    });
                }
                if padded_vocab == orig_vocab {
                    ctc_logits = Some(raw[..t_enc * orig_vocab].to_vec());
                } else {
                    let mut unpadded = Vec::with_capacity(t_enc * orig_vocab);
                    for t in 0..t_enc {
                        let start = t * padded_vocab;
                        unpadded.extend_from_slice(&raw[start..start + orig_vocab]);
                    }
                    ctc_logits = Some(unpadded);
                }
            }
            for ((li, _), bytes) in tapped_handles.into_iter().zip(buffers) {
                let slice = f32::from_bytes(&bytes);
                if slice.len() < h_sz {
                    return Err(EngineError::Backend {
                        backend: self.device_name.clone(),
                        message: format!(
                            "truncated alignment tap readback: got {} floats, expected {h_sz}",
                            slice.len()
                        ),
                    });
                }
                tapped.push((li, slice[..h_sz].to_vec()));
            }
        }
        Ok((enc_proj, tapped, ctc_logits))
    }

    fn precompute_cross_kv(
        &self,
        enc_proj: &Handle,
        t_enc: usize,
        cancel: &CancelToken,
    ) -> Result<(Vec<(Handle, Handle)>, bool)> {
        let h_dec = self.dec_hidden;
        let nh = self.dec_heads;
        let hd = self.dec_head_dim;
        let f32_b = std::mem::size_of::<f32>();
        let f16_b = std::mem::size_of::<half::f16>();

        // Store cross-KV in FP16 when supported (halves cross-attention DRAM reads every token).
        let use_f16_cross_kv = self.quant_policy != GpuQuantPolicy::Bf16
            && super::gpu_fast_gemm::supports_f16(&self.client)
            && fixed_plane_size(&self.client).is_some_and(|ps| {
                hd <= (4 * ps) as usize
                    && ps <= self.client.properties().hardware.max_units_per_cube
            });
        let ck_raw = self.client.empty(t_enc * h_dec * f32_b);
        let ck_norm_tmp = if use_f16_cross_kv {
            self.client.empty(t_enc * h_dec * f32_b)
        } else {
            self.zero_bias.clone()
        };
        let mut cross_kv: Vec<(Handle, Handle)> = Vec::with_capacity(self.dec_layers.len());
        for l in &self.dec_layers {
            cancel.check()?;
            if use_f16_cross_kv {
                let ck_f16 = self.client.empty(t_enc * h_dec * f16_b);
                let cv_f16 = self.client.empty(t_enc * h_dec * f16_b);
                let cvt_cnt = calculate_cube_count_elemwise(
                    &self.client,
                    t_enc * h_dec,
                    CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                );
                launch_linear_dev(
                    &self.client,
                    enc_proj,
                    t_enc,
                    &l.cross_k,
                    &ck_raw,
                    &self.zero_bias,
                    false,
                    1.0,
                );
                launch_rmsnorm_dev(
                    &self.client,
                    &ck_raw,
                    &l.cross_k_norm,
                    &ck_norm_tmp,
                    t_enc * nh,
                    hd,
                    self.dec_eps,
                );
                unsafe {
                    super::gpu_wt_kernels::f32_to_f16_dev_kernel::launch_unchecked(
                        &self.client,
                        cvt_cnt.clone(),
                        CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                        BufferArg::from_raw_parts(ck_norm_tmp.clone(), t_enc * h_dec),
                        BufferArg::from_raw_parts(ck_f16.clone(), t_enc * h_dec),
                        (t_enc * h_dec) as u32,
                    );
                }
                launch_linear_dev(
                    &self.client,
                    enc_proj,
                    t_enc,
                    &l.cross_v,
                    &ck_raw,
                    &self.zero_bias,
                    false,
                    1.0,
                );
                unsafe {
                    super::gpu_wt_kernels::f32_to_f16_dev_kernel::launch_unchecked(
                        &self.client,
                        cvt_cnt,
                        CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                        BufferArg::from_raw_parts(ck_raw.clone(), t_enc * h_dec),
                        BufferArg::from_raw_parts(cv_f16.clone(), t_enc * h_dec),
                        (t_enc * h_dec) as u32,
                    );
                }
                cross_kv.push((ck_f16, cv_f16));
            } else {
                let ck = self.client.empty(t_enc * h_dec * f32_b);
                let cv = self.client.empty(t_enc * h_dec * f32_b);
                launch_linear_dev(
                    &self.client,
                    enc_proj,
                    t_enc,
                    &l.cross_k,
                    &ck_raw,
                    &self.zero_bias,
                    false,
                    1.0,
                );
                // Non-aliased RMSNorm (safe on CUDA/HIP/ROCm __restrict__ pointers).
                launch_rmsnorm_dev(
                    &self.client,
                    &ck_raw,
                    &l.cross_k_norm,
                    &ck,
                    t_enc * nh,
                    hd,
                    self.dec_eps,
                );
                launch_linear_dev(
                    &self.client,
                    enc_proj,
                    t_enc,
                    &l.cross_v,
                    &cv,
                    &self.zero_bias,
                    false,
                    1.0,
                );
                cross_kv.push((ck, cv));
            }
        }
        Ok((cross_kv, use_f16_cross_kv))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decoder_layers_dev(
        &self,
        ids_h: Handle,
        l: usize,
        pos_offset: usize,
        t_enc: usize,
        valid_enc: usize,
        use_f16_cross_kv: bool,
        cross_kv: &[(Handle, Handle)],
        self_kv: &[(Handle, Handle)],
        dh: &Handle,
        u: &Handle,
        qkv_dec: &Handle,
        q: &Handle,
        attn: &Handle,
        part_o: &Handle,
        part_m: &Handle,
        part_l: &Handle,
        g: &Handle,
        fup: &Handle,
        fact: &Handle,
        max_splits: usize,
    ) {
        let h_dec = self.dec_hidden;
        let nh = self.dec_heads;
        let nkv = self.dec_kv_heads;
        let hd = self.dec_head_dim;
        let vocab = self.dec_vocab;
        let max_len = self.dec_max_len;
        let scale = 1.0 / (hd as f32).sqrt();

        let emb_cnt = calculate_cube_count_elemwise(
            &self.client,
            l * h_dec,
            CubeDim::new_1d(ELEMWISE_BLOCK as u32),
        );
        match &self.dec_embed.kind {
            GpuWeightKind::PackedF16(embed_f16) => unsafe {
                embed_lookup_f16_dev_kernel::launch_unchecked(
                    &self.client,
                    emb_cnt,
                    CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                    BufferArg::from_raw_parts(embed_f16.clone(), vocab * h_dec),
                    BufferArg::from_raw_parts(ids_h, l),
                    BufferArg::from_raw_parts(dh.clone(), l * h_dec),
                    (l * h_dec) as u32,
                    h_dec as u32,
                );
            },
            GpuWeightKind::PackedBf16(embed_bf16) => unsafe {
                embed_lookup_bf16_dev_kernel::launch_unchecked(
                    &self.client,
                    emb_cnt,
                    CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                    BufferArg::from_raw_parts(embed_bf16.clone(), vocab * h_dec / 2),
                    BufferArg::from_raw_parts(ids_h, l),
                    BufferArg::from_raw_parts(dh.clone(), l * h_dec),
                    (l * h_dec) as u32,
                    h_dec as u32,
                );
            },
            GpuWeightKind::PackedQ8_0 { scales, qs_u32 } => unsafe {
                embed_lookup_q8_0_dev_kernel::launch_unchecked(
                    &self.client,
                    emb_cnt,
                    CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                    BufferArg::from_raw_parts(scales.clone(), vocab * (h_dec / 32)),
                    BufferArg::from_raw_parts(qs_u32.clone(), vocab * (h_dec / 4)),
                    BufferArg::from_raw_parts(ids_h, l),
                    BufferArg::from_raw_parts(dh.clone(), l * h_dec),
                    (l * h_dec) as u32,
                    h_dec as u32,
                );
            },
            GpuWeightKind::PackedQ4_0 { scales, qs_u32 } => unsafe {
                super::gpu_wt_kernels::embed_lookup_q4_0_dev_kernel::launch_unchecked(
                    &self.client,
                    emb_cnt,
                    CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                    BufferArg::from_raw_parts(scales.clone(), vocab * (h_dec / 32)),
                    BufferArg::from_raw_parts(qs_u32.clone(), vocab * (h_dec / 8)),
                    BufferArg::from_raw_parts(ids_h, l),
                    BufferArg::from_raw_parts(dh.clone(), l * h_dec),
                    (l * h_dec) as u32,
                    h_dec as u32,
                );
            },
            GpuWeightKind::F32(embed_f32) => unsafe {
                embed_lookup_f32_dev_kernel::launch_unchecked(
                    &self.client,
                    emb_cnt,
                    CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                    BufferArg::from_raw_parts(embed_f32.clone(), vocab * h_dec),
                    BufferArg::from_raw_parts(ids_h, l),
                    BufferArg::from_raw_parts(dh.clone(), l * h_dec),
                    (l * h_dec) as u32,
                    h_dec as u32,
                );
            },
            GpuWeightKind::PackedF16Wt(_)
            | GpuWeightKind::PackedQ8_0Wt { .. }
            | GpuWeightKind::PackedQ4_0Wt { .. } => {
                unreachable!("decoder embed is always uploaded row-major (is_decoder=true)")
            }
        }

        let s_tot = pos_offset + l;
        for (li, dl) in self.dec_layers.iter().enumerate() {
            // Self-Attention (fused self_qkv + fused QK RMSNorm/RoPE/KV-append + Flash-Decode)
            launch_rmsnorm_dev(&self.client, dh, &dl.self_norm, u, l, h_dec, self.dec_eps);
            launch_linear_dev(
                &self.client,
                u,
                l,
                &dl.self_qkv,
                qkv_dec,
                &self.zero_bias,
                false,
                1.0,
            );
            launch_dec_qkv_rope_append_dev(
                &self.client,
                qkv_dec,
                &dl.self_q_norm,
                &dl.self_k_norm,
                q,
                &self_kv[li].0,
                &self_kv[li].1,
                l,
                nh,
                nkv,
                hd,
                max_len,
                pos_offset,
                self.dec_eps,
                self.dec_theta,
            );
            launch_flash_decode_or_attn_dev(
                &self.client,
                q,
                &self_kv[li].0,
                &self_kv[li].1,
                attn,
                part_o,
                part_m,
                part_l,
                max_splits,
                l,
                max_len,
                nh,
                nkv,
                hd,
                l > 1,
                pos_offset,
                s_tot,
                scale,
            );
            launch_linear_dev(
                &self.client,
                attn,
                l,
                &dl.self_o,
                dh,
                &self.zero_bias,
                true,
                1.0,
            );

            // Cross-Attention (write normed cross-Q into `u` to avoid aliasing `q`)
            launch_rmsnorm_dev(&self.client, dh, &dl.cross_norm, u, l, h_dec, self.dec_eps);
            launch_linear_dev(
                &self.client,
                u,
                l,
                &dl.cross_q,
                q,
                &self.zero_bias,
                false,
                1.0,
            );
            launch_rmsnorm_dev(
                &self.client,
                q,
                &dl.cross_q_norm,
                u,
                l * nh,
                hd,
                self.dec_eps,
            );
            if use_f16_cross_kv {
                let ps = fixed_plane_size(&self.client).expect("checked above");
                let use_four = hd > (2 * ps) as usize;
                let eff_kv = valid_enc.min(t_enc);
                if l == 1 && eff_kv >= 64 {
                    let n_splits = if eff_kv >= 256 { 8usize } else { 4usize }
                        .min(max_splits)
                        .min(eff_kv / 16);
                    unsafe {
                        super::gpu_wt_kernels::flash_decode_split_f16kv_plane_kernel::launch_unchecked(
                            &self.client,
                            CubeCount::Static(nh as u32, n_splits as u32, 1),
                            CubeDim::new_1d(ps),
                            BufferArg::from_raw_parts(u.clone(), nh * hd),
                            BufferArg::from_raw_parts(cross_kv[li].0.clone(), t_enc * h_dec),
                            BufferArg::from_raw_parts(cross_kv[li].1.clone(), t_enc * h_dec),
                            BufferArg::from_raw_parts(part_o.clone(), nh * n_splits * hd),
                            BufferArg::from_raw_parts(part_m.clone(), nh * n_splits),
                            BufferArg::from_raw_parts(part_l.clone(), nh * n_splits),
                            nh as u32,
                            nh as u32,
                            hd as u32,
                            eff_kv as u32,
                            n_splits as u32,
                            scale,
                            ps,
                            use_four,
                        );
                        super::gpu_wt_kernels::flash_decode_combine_kernel::launch_unchecked(
                            &self.client,
                            CubeCount::Static(nh as u32, 1, 1),
                            CubeDim::new_1d(ps),
                            BufferArg::from_raw_parts(part_o.clone(), nh * n_splits * hd),
                            BufferArg::from_raw_parts(part_m.clone(), nh * n_splits),
                            BufferArg::from_raw_parts(part_l.clone(), nh * n_splits),
                            BufferArg::from_raw_parts(attn.clone(), nh * hd),
                            hd as u32,
                            n_splits as u32,
                            ps,
                            use_four,
                        );
                    }
                } else {
                    unsafe {
                        super::gpu_wt_kernels::flash_attention_gqa_f16kv_plane_kernel::launch_unchecked(
                            &self.client,
                            CubeCount::Static((l * nh) as u32, 1, 1),
                            CubeDim::new_1d(ps),
                            BufferArg::from_raw_parts(u.clone(), l * nh * hd),
                            BufferArg::from_raw_parts(cross_kv[li].0.clone(), t_enc * h_dec),
                            BufferArg::from_raw_parts(cross_kv[li].1.clone(), t_enc * h_dec),
                            BufferArg::from_raw_parts(attn.clone(), l * nh * hd),
                            l as u32,
                            t_enc as u32,
                            nh as u32,
                            nh as u32,
                            hd as u32,
                            valid_enc as u32,
                            scale,
                            ps,
                            use_four,
                        );
                    }
                }
            } else {
                launch_flash_decode_or_attn_dev(
                    &self.client,
                    u,
                    &cross_kv[li].0,
                    &cross_kv[li].1,
                    attn,
                    part_o,
                    part_m,
                    part_l,
                    max_splits,
                    l,
                    t_enc,
                    nh,
                    nh,
                    hd,
                    false,
                    0,
                    valid_enc,
                    scale,
                );
            }
            launch_linear_dev(
                &self.client,
                attn,
                l,
                &dl.cross_o,
                dh,
                &self.zero_bias,
                true,
                1.0,
            );

            // SwiGLU MLP (fused gate+up+SwiGLU GEMV for single-token Q4_0/Q8_0 decode)
            launch_rmsnorm_dev(&self.client, dh, &dl.ffn_norm, u, l, h_dec, self.dec_eps);
            launch_ffn_swiglu_dev(
                &self.client,
                u,
                l,
                &dl.ffn_gate,
                &dl.ffn_up,
                g,
                fup,
                fact,
                &self.zero_bias,
            );
            launch_linear_dev(
                &self.client,
                fact,
                l,
                &dl.ffn_down,
                dh,
                &self.zero_bias,
                true,
                1.0,
            );
        }
    }

    /// Runs the complete autoregressive decoder purely on GPU, reading back ONLY
    /// **8 bytes (`best_id: u32, best_val: f32`) per generated token**!
    pub fn decode_greedy_dev(
        &self,
        enc_proj: &Handle,
        t_enc: usize,
        valid_enc: usize,
        prompt_ids: &[i32],
        eos_id: i32,
        cancel: &CancelToken,
    ) -> Result<Vec<i32>> {
        let h_dec = self.dec_hidden;
        let nh = self.dec_heads;
        let nkv = self.dec_kv_heads;
        let hd = self.dec_head_dim;
        let kv_dim = nkv * hd;
        let inter = self.dec_inter;
        let vocab = self.dec_vocab;
        let max_len = self.dec_max_len;
        if prompt_ids.is_empty() || t_enc == 0 {
            return Err(EngineError::InvalidInput(
                "GPU decoder received empty prompt or encoder output".into(),
            ));
        }
        if prompt_ids.len() > max_len {
            return Err(EngineError::InvalidInput(format!(
                "prompt length {} exceeds decoder max_length {max_len}",
                prompt_ids.len()
            )));
        }
        if vocab == 0 {
            return Err(EngineError::InvalidInput(
                "GPU decoder vocabulary size must be > 0".into(),
            ));
        }
        let mut prompt_u32 = Vec::with_capacity(prompt_ids.len());
        for &id in prompt_ids {
            if id < 0 || id as usize >= vocab {
                return Err(EngineError::InvalidInput(format!(
                    "token id {id} out of range (vocab {vocab})"
                )));
            }
            prompt_u32.push(id as u32);
        }
        let f32_b = std::mem::size_of::<f32>();
        const MAX_SPLITS: usize = 8;
        const DECODE_BATCH_INIT: usize = 4;
        const DECODE_BATCH_STEADY: usize = 4;
        const DECODE_BATCH_MAX: usize = 8;

        let (cross_kv, use_f16_cross_kv) = self.precompute_cross_kv(enc_proj, t_enc, cancel)?;

        let self_kv: Vec<(Handle, Handle)> = self
            .dec_layers
            .iter()
            .map(|_| {
                (
                    self.client.empty(max_len * kv_dim * f32_b),
                    self.client.empty(max_len * kv_dim * f32_b),
                )
            })
            .collect();
        let max_l = prompt_ids.len().max(1);
        let dh = self.client.empty(max_l * h_dec * f32_b);
        let u = self.client.empty(max_l * h_dec * f32_b);
        let qkv_dec = self.client.empty(max_l * (h_dec + 2 * kv_dim) * f32_b);
        let q = self.client.empty(max_l * h_dec * f32_b);
        let attn = self.client.empty(max_l * h_dec * f32_b);
        let part_o = self.client.empty(nh * MAX_SPLITS * hd * f32_b);
        let part_m = self.client.empty(nh * MAX_SPLITS * f32_b);
        let part_l = self.client.empty(nh * MAX_SPLITS * f32_b);
        let g = self.client.empty(max_l * inter * f32_b);
        let fup = self.client.empty(max_l * inter * f32_b);
        let fact = self.client.empty(max_l * inter * f32_b);
        let last_raw = self.client.empty(h_dec * f32_b);
        let last_n = self.client.empty(h_dec * f32_b);
        let logits = self.client.empty(vocab * f32_b);
        let cur_id_h = self.client.empty(std::mem::size_of::<u32>());
        let batch_ids_h = self
            .client
            .empty(DECODE_BATCH_MAX * std::mem::size_of::<u32>());
        let batch_vals_h = self
            .client
            .empty(DECODE_BATCH_MAX * std::mem::size_of::<f32>());

        let enqueue_step = |ids_opt: Option<&[u32]>, pos_offset: usize, slot: usize| {
            let (ids_h, l) = match ids_opt {
                Some(ids_u32) => (
                    self.client.create_from_slice(u32::as_bytes(ids_u32)),
                    ids_u32.len(),
                ),
                // Reuse device-resident argmax output handle directly: ZERO H2D upload per token!
                None => (cur_id_h.clone(), 1usize),
            };
            self.run_decoder_layers_dev(
                ids_h,
                l,
                pos_offset,
                t_enc,
                valid_enc,
                use_f16_cross_kv,
                &cross_kv,
                &self_kv,
                &dh,
                &u,
                &qkv_dec,
                &q,
                &attn,
                &part_o,
                &part_m,
                &part_l,
                &g,
                &fup,
                &fact,
                MAX_SPLITS,
            );

            // Copy last token hidden state -> final RMSNorm -> tied lm_head -> batched argmax
            let last_src_off = (l - 1) * h_dec;
            if l == 1 {
                launch_rmsnorm_dev(
                    &self.client,
                    &dh,
                    &self.dec_final_norm,
                    &last_n,
                    1,
                    h_dec,
                    self.dec_eps,
                );
            } else {
                unsafe {
                    embed_copy_row_kernel::launch_unchecked(
                        &self.client,
                        calculate_cube_count_elemwise(
                            &self.client,
                            h_dec,
                            CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                        ),
                        CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                        BufferArg::from_raw_parts(dh.clone(), l * h_dec),
                        BufferArg::from_raw_parts(last_raw.clone(), h_dec),
                        last_src_off as u32,
                        h_dec as u32,
                    );
                }
                launch_rmsnorm_dev(
                    &self.client,
                    &last_raw,
                    &self.dec_final_norm,
                    &last_n,
                    1,
                    h_dec,
                    self.dec_eps,
                );
            }
            launch_linear_dev(
                &self.client,
                &last_n,
                1,
                &self.dec_embed,
                &logits,
                &self.zero_bias,
                false,
                1.0,
            );
            const AM_BLOCK: usize = 256;
            unsafe {
                super::gpu_wt_kernels::argmax_batch_dev_kernel::launch_unchecked(
                    &self.client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(AM_BLOCK as u32),
                    BufferArg::from_raw_parts(logits.clone(), vocab),
                    BufferArg::from_raw_parts(cur_id_h.clone(), 1),
                    BufferArg::from_raw_parts(batch_ids_h.clone(), DECODE_BATCH_MAX),
                    BufferArg::from_raw_parts(batch_vals_h.clone(), DECODE_BATCH_MAX),
                    slot as u32,
                    vocab as u32,
                    (AM_BLOCK / 2) as u32,
                    f32::NEG_INFINITY,
                    AM_BLOCK,
                );
            }
        };

        let read_batch = |count: usize| -> Result<(Vec<u32>, Vec<f32>)> {
            let both = self
                .client
                .read(vec![batch_ids_h.clone(), batch_vals_h.clone()])
                .map_err(|e| EngineError::Backend {
                    backend: self.device_name.clone(),
                    message: format!("argmax readback failed: {e:?}"),
                })?;
            if both.len() != 2 {
                return Err(EngineError::Backend {
                    backend: self.device_name.clone(),
                    message: "argmax readback returned unexpected buffer count".into(),
                });
            }
            let ids = u32::from_bytes(&both[0]);
            let vals = f32::from_bytes(&both[1]);
            if ids.len() < count || vals.len() < count {
                return Err(EngineError::Backend {
                    backend: self.device_name.clone(),
                    message: "argmax batch readback truncated".into(),
                });
            }
            Ok((ids[..count].to_vec(), vals[..count].to_vec()))
        };

        cancel.check()?;
        let mut generated = Vec::new();
        let mut pos = prompt_ids.len();
        let max_new = max_len.saturating_sub(pos);

        // Batch 0: prefill prompt + up to (DECODE_BATCH_INIT - 1) speculative GPU decode steps.
        enqueue_step(Some(&prompt_u32), 0, 0);
        let init_extra = max_len
            .saturating_sub(pos + 1)
            .min(DECODE_BATCH_INIT.saturating_sub(1));
        for j in 0..init_extra {
            enqueue_step(None, pos + j, 1 + j);
        }
        let batch0_len = 1 + init_extra;
        let (ids0, vals0) = read_batch(batch0_len)?;
        if !vals0[0].is_finite() {
            return Err(EngineError::Backend {
                backend: self.device_name.clone(),
                message: "decoder produced non-finite logits".into(),
            });
        }
        if ids0[0] as usize >= vocab {
            return Err(EngineError::Backend {
                backend: self.device_name.clone(),
                message: "decoder argmax returned invalid token id".into(),
            });
        }
        if max_new == 0 {
            return Ok(generated);
        }
        for s in 0..batch0_len {
            if !vals0[s].is_finite() {
                return Err(EngineError::Backend {
                    backend: self.device_name.clone(),
                    message: "decoder produced non-finite logits".into(),
                });
            }
            if ids0[s] as usize >= vocab {
                return Err(EngineError::Backend {
                    backend: self.device_name.clone(),
                    message: "decoder argmax returned invalid token id".into(),
                });
            }
            if ids0[s] as i32 == eos_id {
                return Ok(generated);
            }
            generated.push(ids0[s] as i32);
            if generated.len() >= max_new {
                return Ok(generated);
            }
        }
        pos += init_extra;

        // Steady-state batches: K tokens per single GPU<->CPU readback.
        while generated.len() < max_new && pos + 1 < max_len {
            cancel.check()?;
            let steps = (max_new - generated.len())
                .min(max_len - 1 - pos)
                .min(DECODE_BATCH_STEADY);
            for s in 0..steps {
                enqueue_step(None, pos + s, s);
            }
            let (ids, vals) = read_batch(steps)?;
            for s in 0..steps {
                if !vals[s].is_finite() {
                    return Err(EngineError::Backend {
                        backend: self.device_name.clone(),
                        message: "decoder produced non-finite logits".into(),
                    });
                }
                if ids[s] as usize >= vocab {
                    return Err(EngineError::Backend {
                        backend: self.device_name.clone(),
                        message: "decoder argmax returned invalid token id".into(),
                    });
                }
                if ids[s] as i32 == eos_id {
                    return Ok(generated);
                }
                generated.push(ids[s] as i32);
                if generated.len() >= max_new {
                    return Ok(generated);
                }
            }
            pos += steps;
        }
        Ok(generated)
    }

    /// Runs lossless batched K-token speculative verification purely on GPU!
    ///
    /// Verifies up to `spec.max_draft` proposed tokens per GPU forward pass using the
    /// small-batch plane decoder GEMM kernels and single-launch multi-row `argmax`,
    /// reading back only `8 * (1 + k)` bytes per verification step with O(1) KV rollback
    /// (next step overwrites rejected `self_kv` slots cleanly). Produces 100% greedy-
    /// equivalent transcripts regardless of draft quality.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_speculative_dev(
        &self,
        enc_proj: &Handle,
        t_enc: usize,
        valid_enc: usize,
        prompt_ids: &[i32],
        eos_id: i32,
        spec: &mut crate::cohere2::decoder::SpeculativeOptions<'_>,
        cancel: &CancelToken,
    ) -> Result<(Vec<i32>, crate::cohere2::decoder::SpeculativeStats)> {
        // `PackedF16` weights match single-token greedy's `f32`-input / `f32`-accumulator
        // arithmetic only on `gemm_f16_4row_mplane_kernel` (up to `4 * max_planes <= 16` rows).
        // Larger batches or subgroup-less devices would fall back to `gemm_f16_pre_*`, which
        // rounds activations and 16-tap partial sums to `f16` and can diverge on close logits.
        let has_f16_dec = matches!(self.dec_embed.kind, GpuWeightKind::PackedF16(_))
            || self.dec_layers.iter().any(|dl| {
                matches!(dl.self_qkv.kind, GpuWeightKind::PackedF16(_))
                    || matches!(dl.self_o.kind, GpuWeightKind::PackedF16(_))
                    || matches!(dl.cross_q.kind, GpuWeightKind::PackedF16(_))
                    || matches!(dl.cross_o.kind, GpuWeightKind::PackedF16(_))
                    || matches!(dl.ffn_gate.kind, GpuWeightKind::PackedF16(_))
                    || matches!(dl.ffn_up.kind, GpuWeightKind::PackedF16(_))
                    || matches!(dl.ffn_down.kind, GpuWeightKind::PackedF16(_))
            });
        let effective_max_draft = if has_f16_dec {
            let max_f32_batch = if self.dec_hidden.is_multiple_of(4)
                && self.dec_inter.is_multiple_of(4)
                && let Some(ps) = fixed_plane_size(&self.client)
            {
                let max_planes = (self.client.properties().hardware.max_units_per_cube / ps).min(4);
                if max_planes >= 4 {
                    16usize
                } else if max_planes >= 2 {
                    8usize
                } else if max_planes >= 1 {
                    4usize
                } else {
                    1usize
                }
            } else {
                1usize
            };
            if max_f32_batch <= 1 {
                let toks =
                    self.decode_greedy_dev(enc_proj, t_enc, valid_enc, prompt_ids, eos_id, cancel)?;
                return Ok((toks, crate::cohere2::decoder::SpeculativeStats::default()));
            }
            spec.max_draft.min(max_f32_batch - 1)
        } else {
            spec.max_draft
        };
        if effective_max_draft == 0 {
            let toks =
                self.decode_greedy_dev(enc_proj, t_enc, valid_enc, prompt_ids, eos_id, cancel)?;
            return Ok((toks, crate::cohere2::decoder::SpeculativeStats::default()));
        }
        let h_dec = self.dec_hidden;
        let nh = self.dec_heads;
        let nkv = self.dec_kv_heads;
        let hd = self.dec_head_dim;
        let kv_dim = nkv * hd;
        let inter = self.dec_inter;
        let vocab = self.dec_vocab;
        let max_len = self.dec_max_len;
        if prompt_ids.is_empty() || t_enc == 0 {
            return Err(EngineError::InvalidInput(
                "GPU decoder received empty prompt or encoder output".into(),
            ));
        }
        if prompt_ids.len() > max_len {
            return Err(EngineError::InvalidInput(format!(
                "prompt length {} exceeds decoder max_length {max_len}",
                prompt_ids.len()
            )));
        }
        if vocab == 0 {
            return Err(EngineError::InvalidInput(
                "GPU decoder vocabulary size must be > 0".into(),
            ));
        }
        let mut prompt_u32 = Vec::with_capacity(prompt_ids.len());
        for &id in prompt_ids {
            if id < 0 || id as usize >= vocab {
                return Err(EngineError::InvalidInput(format!(
                    "token id {id} out of range (vocab {vocab})"
                )));
            }
            prompt_u32.push(id as u32);
        }

        let f32_b = std::mem::size_of::<f32>();
        const MAX_SPLITS: usize = 8;
        const AM_BLOCK: usize = 256;

        let (cross_kv, use_f16_cross_kv) = self.precompute_cross_kv(enc_proj, t_enc, cancel)?;
        let self_kv: Vec<(Handle, Handle)> = self
            .dec_layers
            .iter()
            .map(|_| {
                (
                    self.client.empty(max_len * kv_dim * f32_b),
                    self.client.empty(max_len * kv_dim * f32_b),
                )
            })
            .collect();

        let max_batch = 1 + effective_max_draft;
        let max_l = prompt_ids.len().max(max_batch);
        let dh = self.client.empty(max_l * h_dec * f32_b);
        let u = self.client.empty(max_l * h_dec * f32_b);
        let qkv_dec = self.client.empty(max_l * (h_dec + 2 * kv_dim) * f32_b);
        let q = self.client.empty(max_l * h_dec * f32_b);
        let attn = self.client.empty(max_l * h_dec * f32_b);
        let part_o = self.client.empty(nh * MAX_SPLITS * hd * f32_b);
        let part_m = self.client.empty(nh * MAX_SPLITS * f32_b);
        let part_l = self.client.empty(nh * MAX_SPLITS * f32_b);
        let g = self.client.empty(max_l * inter * f32_b);
        let fup = self.client.empty(max_l * inter * f32_b);
        let fact = self.client.empty(max_l * inter * f32_b);
        let last_raw = self.client.empty(h_dec * f32_b);
        let normed = self.client.empty(max_batch * h_dec * f32_b);
        let logits = self.client.empty(max_batch * vocab * f32_b);
        let out_ids_h = self.client.empty(max_batch * std::mem::size_of::<u32>());
        let out_vals_h = self.client.empty(max_batch * std::mem::size_of::<f32>());
        const GREEDY_BURST: usize = 4;
        let cur_id_h = self.client.empty(std::mem::size_of::<u32>());
        let burst_ids_h = self.client.empty(GREEDY_BURST * std::mem::size_of::<u32>());
        let burst_vals_h = self.client.empty(GREEDY_BURST * std::mem::size_of::<f32>());

        let eval_argmax =
            |ids_u32: &[u32], pos_offset: usize, all_rows: bool| -> Result<(Vec<u32>, Vec<f32>)> {
                let l = ids_u32.len();
                let ids_h = self.client.create_from_slice(u32::as_bytes(ids_u32));
                self.run_decoder_layers_dev(
                    ids_h,
                    l,
                    pos_offset,
                    t_enc,
                    valid_enc,
                    use_f16_cross_kv,
                    &cross_kv,
                    &self_kv,
                    &dh,
                    &u,
                    &qkv_dec,
                    &q,
                    &attn,
                    &part_o,
                    &part_m,
                    &part_l,
                    &g,
                    &fup,
                    &fact,
                    MAX_SPLITS,
                );
                let out_rows = if all_rows { l } else { 1 };
                if all_rows || l == 1 {
                    launch_rmsnorm_dev(
                        &self.client,
                        &dh,
                        &self.dec_final_norm,
                        &normed,
                        out_rows,
                        h_dec,
                        self.dec_eps,
                    );
                } else {
                    let last_src_off = (l - 1) * h_dec;
                    unsafe {
                        embed_copy_row_kernel::launch_unchecked(
                            &self.client,
                            calculate_cube_count_elemwise(
                                &self.client,
                                h_dec,
                                CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                            ),
                            CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                            BufferArg::from_raw_parts(dh.clone(), l * h_dec),
                            BufferArg::from_raw_parts(last_raw.clone(), h_dec),
                            last_src_off as u32,
                            h_dec as u32,
                        );
                    }
                    launch_rmsnorm_dev(
                        &self.client,
                        &last_raw,
                        &self.dec_final_norm,
                        &normed,
                        1,
                        h_dec,
                        self.dec_eps,
                    );
                }
                launch_linear_dev(
                    &self.client,
                    &normed,
                    out_rows,
                    &self.dec_embed,
                    &logits,
                    &self.zero_bias,
                    false,
                    1.0,
                );
                unsafe {
                    super::gpu_wt_kernels::argmax_rows_dev_kernel::launch_unchecked(
                        &self.client,
                        CubeCount::Static(out_rows as u32, 1, 1),
                        CubeDim::new_1d(AM_BLOCK as u32),
                        BufferArg::from_raw_parts(logits.clone(), out_rows * vocab),
                        BufferArg::from_raw_parts(out_ids_h.clone(), max_batch),
                        BufferArg::from_raw_parts(out_vals_h.clone(), max_batch),
                        vocab as u32,
                        (AM_BLOCK / 2) as u32,
                        f32::NEG_INFINITY,
                        AM_BLOCK,
                    );
                }
                let both = self
                    .client
                    .read(vec![out_ids_h.clone(), out_vals_h.clone()])
                    .map_err(|e| EngineError::Backend {
                        backend: self.device_name.clone(),
                        message: format!("speculative argmax readback failed: {e:?}"),
                    })?;
                if both.len() != 2 {
                    return Err(EngineError::Backend {
                        backend: self.device_name.clone(),
                        message: "speculative argmax readback returned unexpected buffer count"
                            .into(),
                    });
                }
                let ids = u32::from_bytes(&both[0]);
                let vals = f32::from_bytes(&both[1]);
                if ids.len() < out_rows || vals.len() < out_rows {
                    return Err(EngineError::Backend {
                        backend: self.device_name.clone(),
                        message: "speculative argmax readback truncated".into(),
                    });
                }
                for i in 0..out_rows {
                    if !vals[i].is_finite() {
                        return Err(EngineError::Backend {
                            backend: self.device_name.clone(),
                            message: "decoder produced non-finite logits".into(),
                        });
                    }
                    if ids[i] as usize >= vocab {
                        return Err(EngineError::Backend {
                            backend: self.device_name.clone(),
                            message: "decoder argmax returned invalid token id".into(),
                        });
                    }
                }
                Ok((ids[..out_rows].to_vec(), vals[..out_rows].to_vec()))
            };

        cancel.check()?;
        let (init_ids, _) = eval_argmax(&prompt_u32, 0, false)?;
        let mut out_tokens = Vec::new();
        let mut stats = crate::cohere2::decoder::SpeculativeStats::default();
        let mut pos = prompt_ids.len();
        if pos >= max_len {
            return Ok((out_tokens, stats));
        }

        let mut cur_tok = init_ids[0] as i32;
        let mut batch_u32 = Vec::with_capacity(max_batch);
        let mut consecutive_empty = 0usize;

        while pos < max_len {
            cancel.check()?;
            if cur_tok == eos_id {
                break;
            }
            out_tokens.push(cur_tok);

            let remaining_kv = max_len - pos;
            if remaining_kv <= 1 {
                break;
            }

            let cap = effective_max_draft.min(remaining_kv - 1);
            let mut draft = if cap > 0 {
                let mut d = (spec.propose)(&out_tokens, cap);
                if d.len() > cap {
                    d.truncate(cap);
                }
                if let Some(bad) = d.iter().position(|&id| id < 0 || id as usize >= vocab) {
                    d.truncate(bad);
                }
                d
            } else {
                Vec::new()
            };

            if draft.is_empty() {
                consecutive_empty += 1;
                if consecutive_empty >= 2 && remaining_kv >= 3 {
                    // Draft exhausted or mismatched: run a K=4 device-chained greedy burst
                    // (1 GPU<->CPU readback per 4 tokens, matching `decode_greedy_dev` speed).
                    let burst = (remaining_kv - 1).min(GREEDY_BURST);
                    for s in 0..burst {
                        let ids_h = if s == 0 {
                            self.client
                                .create_from_slice(u32::as_bytes(&[cur_tok as u32]))
                        } else {
                            cur_id_h.clone()
                        };
                        self.run_decoder_layers_dev(
                            ids_h,
                            1,
                            pos + s,
                            t_enc,
                            valid_enc,
                            use_f16_cross_kv,
                            &cross_kv,
                            &self_kv,
                            &dh,
                            &u,
                            &qkv_dec,
                            &q,
                            &attn,
                            &part_o,
                            &part_m,
                            &part_l,
                            &g,
                            &fup,
                            &fact,
                            MAX_SPLITS,
                        );
                        launch_rmsnorm_dev(
                            &self.client,
                            &dh,
                            &self.dec_final_norm,
                            &normed,
                            1,
                            h_dec,
                            self.dec_eps,
                        );
                        launch_linear_dev(
                            &self.client,
                            &normed,
                            1,
                            &self.dec_embed,
                            &logits,
                            &self.zero_bias,
                            false,
                            1.0,
                        );
                        unsafe {
                            super::gpu_wt_kernels::argmax_batch_dev_kernel::launch_unchecked(
                                &self.client,
                                CubeCount::Static(1, 1, 1),
                                CubeDim::new_1d(AM_BLOCK as u32),
                                BufferArg::from_raw_parts(logits.clone(), vocab),
                                BufferArg::from_raw_parts(cur_id_h.clone(), 1),
                                BufferArg::from_raw_parts(burst_ids_h.clone(), GREEDY_BURST),
                                BufferArg::from_raw_parts(burst_vals_h.clone(), GREEDY_BURST),
                                s as u32,
                                vocab as u32,
                                (AM_BLOCK / 2) as u32,
                                f32::NEG_INFINITY,
                                AM_BLOCK,
                            );
                        }
                    }
                    let both = self
                        .client
                        .read(vec![burst_ids_h.clone(), burst_vals_h.clone()])
                        .map_err(|e| EngineError::Backend {
                            backend: self.device_name.clone(),
                            message: format!("speculative burst argmax readback failed: {e:?}"),
                        })?;
                    let b_ids = u32::from_bytes(&both[0]);
                    let b_vals = f32::from_bytes(&both[1]);
                    let mut hit_eos_burst = false;
                    for s in 0..burst {
                        if !b_vals[s].is_finite() || (b_ids[s] as usize) >= vocab {
                            return Err(EngineError::Backend {
                                backend: self.device_name.clone(),
                                message: "decoder produced invalid logits in greedy burst".into(),
                            });
                        }
                        let tok = b_ids[s] as i32;
                        pos += 1;
                        stats.single_steps += 1;
                        if tok == eos_id {
                            hit_eos_burst = true;
                            break;
                        }
                        if s + 1 < burst {
                            out_tokens.push(tok);
                        } else {
                            cur_tok = tok;
                        }
                    }
                    if hit_eos_burst {
                        break;
                    }
                    continue;
                }
                let (next_ids, _) = eval_argmax(&[cur_tok as u32], pos, false)?;
                cur_tok = next_ids[0] as i32;
                pos += 1;
                stats.single_steps += 1;
                continue;
            }
            consecutive_empty = 0;

            let k = draft.len();
            batch_u32.clear();
            batch_u32.push(cur_tok as u32);
            for d in draft.drain(..) {
                batch_u32.push(d as u32);
            }

            let (pred_ids, _) = eval_argmax(&batch_u32, pos, true)?;

            let mut accepted = 0usize;
            let mut hit_eos = false;
            let mut next_tok = 0i32;
            while accepted < k {
                let target = pred_ids[accepted] as i32;
                let draft_tok = batch_u32[1 + accepted] as i32;
                if target == draft_tok {
                    if target == eos_id {
                        hit_eos = true;
                        break;
                    }
                    out_tokens.push(target);
                    accepted += 1;
                } else {
                    next_tok = target;
                    break;
                }
            }
            if !hit_eos && accepted == k && pos + accepted + 1 < max_len {
                next_tok = pred_ids[k] as i32;
            }

            stats.proposed += k;
            stats.accepted += accepted;
            stats.verify_steps += 1;
            // O(1) KV rollback: advance `pos` only past `cur_tok` + `accepted` verified
            // draft tokens; any rejected suffix entries in `self_kv` are overwritten by
            // the next forward pass.
            pos += 1 + accepted;
            if hit_eos {
                break;
            }
            cur_tok = next_tok;
        }

        Ok((out_tokens, stats))
    }

    /// Reads a device `Handle` back to host `Vec<f32>` (for parity checks / fallback).
    pub fn read_f32(&self, handle: Handle, len: usize) -> Result<Vec<f32>> {
        let bytes = self
            .client
            .read_one(handle)
            .map_err(|e| EngineError::Backend {
                backend: self.device_name.clone(),
                message: format!("GPU readback failed: {e:?}"),
            })?;
        let data = f32::from_bytes(&bytes);
        if data.len() < len {
            return Err(EngineError::Backend {
                backend: self.device_name.clone(),
                message: format!(
                    "GPU readback truncated: got {} floats, expected {len}",
                    data.len()
                ),
            });
        }
        Ok(data[..len].to_vec())
    }
}

#[cube(launch_unchecked)]
fn embed_copy_row_kernel(src: &[f32], dst: &mut [f32], src_offset: u32, count: u32) {
    let idx = ABSOLUTE_POS;
    if idx < count as usize {
        dst[idx] = src[src_offset as usize + idx];
    }
}
