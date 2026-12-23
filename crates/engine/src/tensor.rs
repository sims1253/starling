//! Tensor storage, quantization formats (`Q8_0`, `Q4_0`), dtype conversions,
//! and load-time weight repacking for optimal CubeCL & SIMD CPU matmul layouts.

use crate::{EngineError, Result};
use half::{bf16, f16};

/// Element storage format supported across loaders and compute backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    F32,
    F16,
    Bf16,
    /// Block-quantized 8-bit symmetric (32 elements per block: `f16` scale + 32 `i8`).
    Q8_0,
    /// Block-quantized 4-bit symmetric (32 elements per block: `f16` scale + 16 packed bytes).
    Q4_0,
}

impl Dtype {
    /// Number of elements in one quantized block (1 for dense types).
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q8_0 | Self::Q4_0 => 32,
        }
    }

    /// Byte size of one quantized block (element byte size for dense types).
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q8_0 => 2 + 32, // 34 bytes per 32 elements
            Self::Q4_0 => 2 + 16, // 18 bytes per 32 elements
        }
    }

    /// Computes exact byte length for `num_elements` values with checked arithmetic.
    pub fn byte_len(self, num_elements: usize) -> Result<usize> {
        let bs = self.block_size();
        if !num_elements.is_multiple_of(bs) {
            return Err(EngineError::Format(format!(
                "element count {num_elements} is not divisible by block size {bs} for {self:?}"
            )));
        }
        (num_elements / bs)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| {
                EngineError::Format(format!(
                    "byte length overflow for {num_elements} elements of {self:?}"
                ))
            })
    }
}

/// Zero-copy borrowed tensor view referencing a mapped checkpoint buffer.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

impl<'a> TensorView<'a> {
    pub fn checked_num_elements(&self) -> Result<usize> {
        self.shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| EngineError::Format("tensor shape element count overflow".into()))
        })
    }

    pub fn validate(&self, name: &str) -> Result<usize> {
        let n = self.checked_num_elements()?;
        let expected = self.dtype.byte_len(n)?;
        if self.data.len() != expected {
            return Err(EngineError::Format(format!(
                "tensor {name} byte len {} != expected {expected} for {:?} {:?}",
                self.data.len(),
                self.dtype,
                self.shape
            )));
        }
        Ok(n)
    }

    /// Decodes the tensor directly into an owned `f32` vector with zero intermediate byte copy.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        let n = self.checked_num_elements()?;
        let mut out = vec![0.0f32; n];
        decode_to_f32(self.dtype, self.data, &mut out)?;
        Ok(out)
    }
}

/// Owned tensor payload with shape in standard row-major PyTorch order `[d0, d1, ...]`.
#[derive(Debug, Clone)]
pub struct TensorData {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl TensorData {
    pub fn as_view(&self) -> TensorView<'_> {
        TensorView {
            dtype: self.dtype,
            shape: &self.shape,
            data: &self.data,
        }
    }

    /// Decodes the entire tensor into row-major `f32` values.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        self.as_view().to_f32_vec()
    }
}

/// Decodes raw bytes of `dtype` into `dst`.
pub fn decode_to_f32(dtype: Dtype, src: &[u8], dst: &mut [f32]) -> Result<()> {
    let expected = dtype.byte_len(dst.len())?;
    if src.len() < expected {
        return Err(EngineError::Format(format!(
            "tensor buffer truncated: expected {expected} bytes for {dtype:?}, got {}",
            src.len()
        )));
    }
    match dtype {
        Dtype::F32 => {
            for (o, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        Dtype::F16 => {
            for (o, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *o = f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
            }
        }
        Dtype::Bf16 => {
            for (o, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *o = bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
            }
        }
        Dtype::Q8_0 => {
            for (dst_blk, src_blk) in dst.chunks_exact_mut(32).zip(src.chunks_exact(34)) {
                let d = f16::from_bits(u16::from_le_bytes([src_blk[0], src_blk[1]])).to_f32();
                for i in 0..32 {
                    dst_blk[i] = (src_blk[2 + i] as i8) as f32 * d;
                }
            }
        }
        Dtype::Q4_0 => {
            for (dst_blk, src_blk) in dst.chunks_exact_mut(32).zip(src.chunks_exact(18)) {
                let d = f16::from_bits(u16::from_le_bytes([src_blk[0], src_blk[1]])).to_f32();
                for i in 0..16 {
                    let byte = src_blk[2 + i];
                    let lo = (byte & 0x0F) as i32 - 8;
                    let hi = ((byte >> 4) & 0x0F) as i32 - 8;
                    dst_blk[i] = lo as f32 * d;
                    dst_blk[i + 16] = hi as f32 * d;
                }
            }
        }
    }
    Ok(())
}

/// Repacked linear weight storage optimized for cache-friendly SIMD matmul/matvec
/// and CubeCL GPU upload.
///
/// Shape convention is standard PyTorch linear: `out_features = rows`, `in_features = cols`.
/// `y[m, n] = sum_k x[m, k] * W[n, k]`.
#[derive(Debug, Clone)]
pub enum PackedWeightData {
    F32(Vec<f32>),
    /// Raw IEEE bfloat16 bits `[out_features, in_features]`, row-major.
    Bf16(Vec<u16>),
    /// Raw IEEE float16 bits `[out_features, in_features]`, row-major.
    F16(Vec<u16>),
    /// Split-SOA Q8_0 for SIMD/GPU coalescing:
    /// `scales`: `[out_features * blocks_per_row]` (`f32` pre-decoded at load time),
    /// `qs`: `[out_features * blocks_per_row * 32]` (`i8`).
    Q8_0 {
        scales: Vec<f32>,
        qs: Vec<i8>,
        blocks_per_row: usize,
    },
    /// Split-SOA Q4_0:
    /// `scales`: `[out_features * blocks_per_row]` (`f32`),
    /// `qs`: `[out_features * blocks_per_row * 16]` (packed low/high nibbles offset by +8).
    Q4_0 {
        scales: Vec<f32>,
        qs: Vec<u8>,
        blocks_per_row: usize,
    },
}

/// A validated linear weight matrix `[out_features, in_features]` with optional bias `[out_features]`,
/// repacked at load time into an execution-friendly layout.
#[derive(Debug, Clone)]
pub struct LinearWeight {
    out_features: usize,
    in_features: usize,
    data: PackedWeightData,
    bias: Option<Vec<f32>>,
}

impl LinearWeight {
    #[inline]
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    #[inline]
    pub fn data(&self) -> &PackedWeightData {
        &self.data
    }

    #[inline]
    pub fn bias(&self) -> Option<&[f32]> {
        self.bias.as_deref()
    }

    /// Creates a `LinearWeight` from a dense `f32` row-major `[out_features, in_features]` matrix.
    pub fn from_f32(
        out_features: usize,
        in_features: usize,
        weights: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self> {
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| EngineError::Format("LinearWeight dimensions overflow".into()))?;
        if weights.len() != expected {
            return Err(EngineError::Format(format!(
                "LinearWeight expected {expected} elements, got {}",
                weights.len()
            )));
        }
        if let Some(ref b) = bias
            && b.len() != out_features
        {
            return Err(EngineError::ShapeMismatch {
                name: "linear.bias".into(),
                expected: vec![out_features],
                actual: vec![b.len()],
            });
        }
        Ok(Self {
            out_features,
            in_features,
            data: PackedWeightData::F32(weights),
            bias,
        })
    }

    /// Creates a `LinearWeight` by repacking a borrowed [`TensorView`] directly from
    /// mmap storage with zero intermediate byte copy.
    pub fn from_view(w: TensorView<'_>, bias: Option<Vec<f32>>) -> Result<Self> {
        if w.shape.len() != 2 {
            return Err(EngineError::ShapeMismatch {
                name: "linear.weight".into(),
                expected: vec![0, 0],
                actual: w.shape.to_vec(),
            });
        }
        let out_features = w.shape[0];
        let in_features = w.shape[1];
        let n_elems = w.validate("linear.weight")?;
        if let Some(ref b) = bias
            && b.len() != out_features
        {
            return Err(EngineError::ShapeMismatch {
                name: "linear.bias".into(),
                expected: vec![out_features],
                actual: vec![b.len()],
            });
        }
        let data = match w.dtype {
            Dtype::F32 => PackedWeightData::F32(w.to_f32_vec()?),
            Dtype::Bf16 => {
                let mut v = Vec::with_capacity(n_elems);
                for c in w.data.chunks_exact(2) {
                    v.push(u16::from_le_bytes([c[0], c[1]]));
                }
                PackedWeightData::Bf16(v)
            }
            Dtype::F16 => {
                let mut v = Vec::with_capacity(n_elems);
                for c in w.data.chunks_exact(2) {
                    v.push(u16::from_le_bytes([c[0], c[1]]));
                }
                PackedWeightData::F16(v)
            }
            Dtype::Q8_0 => {
                if !in_features.is_multiple_of(32) {
                    PackedWeightData::F32(w.to_f32_vec()?)
                } else {
                    let bpr = in_features / 32;
                    let n_blocks = out_features * bpr;
                    let mut scales = Vec::with_capacity(n_blocks);
                    let mut qs = Vec::with_capacity(n_elems);
                    for blk in w.data.chunks_exact(34).take(n_blocks) {
                        scales.push(f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32());
                        for &b in &blk[2..34] {
                            qs.push(b as i8);
                        }
                    }
                    PackedWeightData::Q8_0 {
                        scales,
                        qs,
                        blocks_per_row: bpr,
                    }
                }
            }
            Dtype::Q4_0 => {
                if !in_features.is_multiple_of(32) {
                    PackedWeightData::F32(w.to_f32_vec()?)
                } else {
                    let bpr = in_features / 32;
                    let n_blocks = out_features * bpr;
                    let mut scales = Vec::with_capacity(n_blocks);
                    let mut qs = Vec::with_capacity(n_blocks * 16);
                    for blk in w.data.chunks_exact(18).take(n_blocks) {
                        scales.push(f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32());
                        qs.extend_from_slice(&blk[2..18]);
                    }
                    PackedWeightData::Q4_0 {
                        scales,
                        qs,
                        blocks_per_row: bpr,
                    }
                }
            }
        };
        Ok(Self {
            out_features,
            in_features,
            data,
            bias,
        })
    }

    /// Creates a `LinearWeight` by repacking an owned [`TensorData`].
    pub fn from_tensor(w: &TensorData, bias: Option<Vec<f32>>) -> Result<Self> {
        Self::from_view(w.as_view(), bias)
    }

    /// Quantizes this weight matrix to split-SOA `Q8_0` for reduced memory bandwidth.
    /// Returns `Err(EngineError::InvalidInput)` if `in_features` is not divisible by 32.
    pub fn quantize_q8_0(&self) -> Result<Self> {
        use rayon::prelude::*;
        if !self.in_features.is_multiple_of(32) {
            return Err(EngineError::InvalidInput(format!(
                "Q8_0 quantization requires in_features divisible by 32, got {}",
                self.in_features
            )));
        }
        let f = self.to_f32_row_major()?;
        let bpr = self.in_features / 32;
        let n_blocks = self.out_features * bpr;
        let mut scales = vec![0.0f32; n_blocks];
        let mut qs = vec![0i8; n_blocks * 32];
        scales
            .par_iter_mut()
            .zip(qs.par_chunks_exact_mut(32))
            .zip(f.par_chunks_exact(32))
            .for_each(|((s_dst, q_dst), blk)| {
                let max_abs = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let d = max_abs / 127.0;
                let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                *s_dst = d;
                for (dst, &x) in q_dst.iter_mut().zip(blk.iter()) {
                    *dst = (x * inv_d).round().clamp(-127.0, 127.0) as i8;
                }
            });
        Ok(Self {
            out_features: self.out_features,
            in_features: self.in_features,
            data: PackedWeightData::Q8_0 {
                scales,
                qs,
                blocks_per_row: bpr,
            },
            bias: self.bias.clone(),
        })
    }

    /// Quantizes this weight matrix to split-SOA `Q4_0` (GGUF split-half nibble layout,
    /// 32 weights per block) using signed-max block scaling for minimum 4-bit MSE.
    /// Returns `Err(EngineError::InvalidInput)` if `in_features` is not divisible by 32.
    pub fn quantize_q4_0(&self) -> Result<Self> {
        use rayon::prelude::*;
        if !self.in_features.is_multiple_of(32) {
            return Err(EngineError::InvalidInput(format!(
                "Q4_0 quantization requires in_features divisible by 32, got {}",
                self.in_features
            )));
        }
        if matches!(self.data, PackedWeightData::Q4_0 { .. }) {
            return Ok(self.clone());
        }
        let f = self.to_f32_row_major()?;
        let bpr = self.in_features / 32;
        let n_blocks = self.out_features * bpr;
        let mut scales = vec![0.0f32; n_blocks];
        let mut qs = vec![0u8; n_blocks * 16];
        scales
            .par_iter_mut()
            .zip(qs.par_chunks_exact_mut(16))
            .zip(f.par_chunks_exact(32))
            .for_each(|((s_dst, q_dst), blk)| {
                let mut max_abs = 0.0f32;
                let mut max_val = 0.0f32;
                for &x in blk {
                    let ax = x.abs();
                    if ax > max_abs {
                        max_abs = ax;
                        max_val = x;
                    }
                }
                let d = max_val / -8.0;
                let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
                *s_dst = d;
                for i in 0..16 {
                    let lo = ((blk[i] * inv_d + 8.5).floor().clamp(0.0, 15.0)) as u8;
                    let hi = ((blk[i + 16] * inv_d + 8.5).floor().clamp(0.0, 15.0)) as u8;
                    q_dst[i] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                }
            });
        Ok(Self {
            out_features: self.out_features,
            in_features: self.in_features,
            data: PackedWeightData::Q4_0 {
                scales,
                qs,
                blocks_per_row: bpr,
            },
            bias: self.bias.clone(),
        })
    }

    /// Concatenates multiple `LinearWeight` matrices vertically along `out_features`
    /// (e.g. fusing `Q`, `K`, `V` projections into one `[out_q + out_k + out_v, in]` weight).
    pub fn concat_rows(parts: &[&Self]) -> Result<Self> {
        if parts.is_empty() {
            return Err(EngineError::InvalidInput(
                "concat_rows requires at least one weight".into(),
            ));
        }
        let in_features = parts[0].in_features;
        let mut out_features = 0usize;
        let mut any_bias = false;
        for p in parts {
            if p.in_features != in_features {
                return Err(EngineError::ShapeMismatch {
                    name: "concat_rows.in_features".into(),
                    expected: vec![in_features],
                    actual: vec![p.in_features],
                });
            }
            out_features = out_features
                .checked_add(p.out_features)
                .ok_or_else(|| EngineError::Format("concat_rows out_features overflow".into()))?;
            any_bias |= p.bias.is_some();
        }
        let bias = if any_bias {
            let mut b = Vec::with_capacity(out_features);
            for p in parts {
                if let Some(pb) = &p.bias {
                    b.extend_from_slice(pb);
                } else {
                    b.resize(b.len() + p.out_features, 0.0f32);
                }
            }
            Some(b)
        } else {
            None
        };
        let same_dtype = parts.iter().all(|p| p.dtype() == parts[0].dtype());
        let data = if same_dtype {
            match &parts[0].data {
                PackedWeightData::F32(_) => {
                    let mut v = Vec::with_capacity(out_features * in_features);
                    for p in parts {
                        if let PackedWeightData::F32(s) = &p.data {
                            v.extend_from_slice(s);
                        }
                    }
                    PackedWeightData::F32(v)
                }
                PackedWeightData::Bf16(_) => {
                    let mut v = Vec::with_capacity(out_features * in_features);
                    for p in parts {
                        if let PackedWeightData::Bf16(s) = &p.data {
                            v.extend_from_slice(s);
                        }
                    }
                    PackedWeightData::Bf16(v)
                }
                PackedWeightData::F16(_) => {
                    let mut v = Vec::with_capacity(out_features * in_features);
                    for p in parts {
                        if let PackedWeightData::F16(s) = &p.data {
                            v.extend_from_slice(s);
                        }
                    }
                    PackedWeightData::F16(v)
                }
                PackedWeightData::Q8_0 { blocks_per_row, .. } => {
                    let bpr = *blocks_per_row;
                    let mut scales = Vec::with_capacity(out_features * bpr);
                    let mut qs = Vec::with_capacity(out_features * in_features);
                    for p in parts {
                        if let PackedWeightData::Q8_0 {
                            scales: ps, qs: pq, ..
                        } = &p.data
                        {
                            scales.extend_from_slice(ps);
                            qs.extend_from_slice(pq);
                        }
                    }
                    PackedWeightData::Q8_0 {
                        scales,
                        qs,
                        blocks_per_row: bpr,
                    }
                }
                PackedWeightData::Q4_0 { blocks_per_row, .. } => {
                    let bpr = *blocks_per_row;
                    let mut scales = Vec::with_capacity(out_features * bpr);
                    let mut qs = Vec::with_capacity(out_features * bpr * 16);
                    for p in parts {
                        if let PackedWeightData::Q4_0 {
                            scales: ps, qs: pq, ..
                        } = &p.data
                        {
                            scales.extend_from_slice(ps);
                            qs.extend_from_slice(pq);
                        }
                    }
                    PackedWeightData::Q4_0 {
                        scales,
                        qs,
                        blocks_per_row: bpr,
                    }
                }
            }
        } else {
            let mut v = Vec::with_capacity(out_features * in_features);
            for p in parts {
                v.extend_from_slice(&p.to_f32_row_major()?);
            }
            PackedWeightData::F32(v)
        };
        Ok(Self {
            out_features,
            in_features,
            data,
            bias,
        })
    }

    /// Pads `out_features` with zero rows up to a multiple of `align` (for vectorized GPU heads).
    pub fn pad_out_features_to_multiple(&self, align: usize) -> Result<Self> {
        if align <= 1 || self.out_features.is_multiple_of(align) {
            return Ok(self.clone());
        }
        let new_out = self.out_features.next_multiple_of(align);
        let pad_rows = new_out - self.out_features;
        let k = self.in_features;
        let bias = self.bias.as_ref().map(|b| {
            let mut nb = Vec::with_capacity(new_out);
            nb.extend_from_slice(b);
            nb.resize(new_out, 0.0f32);
            nb
        });
        let data = match &self.data {
            PackedWeightData::F32(v) => {
                let mut nv = Vec::with_capacity(new_out * k);
                nv.extend_from_slice(v);
                nv.resize(new_out * k, 0.0f32);
                PackedWeightData::F32(nv)
            }
            PackedWeightData::Bf16(v) => {
                let mut nv = Vec::with_capacity(new_out * k);
                nv.extend_from_slice(v);
                nv.resize(new_out * k, 0u16);
                PackedWeightData::Bf16(nv)
            }
            PackedWeightData::F16(v) => {
                let mut nv = Vec::with_capacity(new_out * k);
                nv.extend_from_slice(v);
                nv.resize(new_out * k, 0u16);
                PackedWeightData::F16(nv)
            }
            PackedWeightData::Q8_0 {
                scales,
                qs,
                blocks_per_row,
            } => {
                let bpr = *blocks_per_row;
                let mut ns = Vec::with_capacity(new_out * bpr);
                ns.extend_from_slice(scales);
                ns.resize(new_out * bpr, 0.0f32);
                let mut nq = Vec::with_capacity(new_out * k);
                nq.extend_from_slice(qs);
                nq.resize(new_out * k, 0i8);
                PackedWeightData::Q8_0 {
                    scales: ns,
                    qs: nq,
                    blocks_per_row: bpr,
                }
            }
            PackedWeightData::Q4_0 {
                scales,
                qs,
                blocks_per_row,
            } => {
                let bpr = *blocks_per_row;
                let mut ns = Vec::with_capacity(new_out * bpr);
                ns.extend_from_slice(scales);
                ns.resize(new_out * bpr, 0.0f32);
                let mut nq = Vec::with_capacity(new_out * bpr * 16);
                nq.extend_from_slice(qs);
                nq.resize(nq.len() + pad_rows * bpr * 16, 0x88u8);
                PackedWeightData::Q4_0 {
                    scales: ns,
                    qs: nq,
                    blocks_per_row: bpr,
                }
            }
        };
        Ok(Self {
            out_features: new_out,
            in_features: k,
            data,
            bias,
        })
    }

    /// Returns storage dtype of the packed weight.
    pub fn dtype(&self) -> Dtype {
        match &self.data {
            PackedWeightData::F32(_) => Dtype::F32,
            PackedWeightData::Bf16(_) => Dtype::Bf16,
            PackedWeightData::F16(_) => Dtype::F16,
            PackedWeightData::Q8_0 { .. } => Dtype::Q8_0,
            PackedWeightData::Q4_0 { .. } => Dtype::Q4_0,
        }
    }

    /// Dequantizes/expands weights to row-major `[out_features, in_features]` `f32`.
    pub fn to_f32_row_major(&self) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.out_features * self.in_features];
        match &self.data {
            PackedWeightData::F32(v) => out.copy_from_slice(v),
            PackedWeightData::Bf16(v) => {
                for (o, &b) in out.iter_mut().zip(v.iter()) {
                    *o = bf16::from_bits(b).to_f32();
                }
            }
            PackedWeightData::F16(v) => {
                for (o, &h) in out.iter_mut().zip(v.iter()) {
                    *o = f16::from_bits(h).to_f32();
                }
            }
            PackedWeightData::Q8_0 {
                scales,
                qs,
                blocks_per_row,
            } => {
                let row_len = blocks_per_row * 32;
                for r in 0..self.out_features {
                    for b in 0..*blocks_per_row {
                        let bi = r * blocks_per_row + b;
                        let d = scales[bi];
                        let q_base = bi * 32;
                        let o_base = r * row_len + b * 32;
                        for i in 0..32 {
                            out[o_base + i] = qs[q_base + i] as f32 * d;
                        }
                    }
                }
            }
            PackedWeightData::Q4_0 {
                scales,
                qs,
                blocks_per_row,
            } => {
                let row_len = blocks_per_row * 32;
                for r in 0..self.out_features {
                    for b in 0..*blocks_per_row {
                        let bi = r * blocks_per_row + b;
                        let d = scales[bi];
                        let q_base = bi * 16;
                        let o_base = r * row_len + b * 32;
                        for i in 0..16 {
                            let byte = qs[q_base + i];
                            out[o_base + i] = ((byte & 0x0F) as i32 - 8) as f32 * d;
                            out[o_base + i + 16] = (((byte >> 4) & 0x0F) as i32 - 8) as f32 * d;
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Reads one embedding row `[in_features]` as `f32` (for tied `lm_head` / token embedding).
    pub fn row_to_f32(&self, row: usize, dst: &mut [f32]) -> Result<()> {
        if row >= self.out_features || dst.len() != self.in_features {
            return Err(EngineError::InvalidInput(format!(
                "row_to_f32 out of bounds: row={row}/{} dst={}/{}",
                self.out_features,
                dst.len(),
                self.in_features
            )));
        }
        let k = self.in_features;
        match &self.data {
            PackedWeightData::F32(v) => dst.copy_from_slice(&v[row * k..(row + 1) * k]),
            PackedWeightData::Bf16(v) => {
                for (o, &b) in dst.iter_mut().zip(&v[row * k..(row + 1) * k]) {
                    *o = bf16::from_bits(b).to_f32();
                }
            }
            PackedWeightData::F16(v) => {
                for (o, &h) in dst.iter_mut().zip(&v[row * k..(row + 1) * k]) {
                    *o = f16::from_bits(h).to_f32();
                }
            }
            PackedWeightData::Q8_0 {
                scales,
                qs,
                blocks_per_row,
            } => {
                for b in 0..*blocks_per_row {
                    let bi = row * blocks_per_row + b;
                    let d = scales[bi];
                    for i in 0..32 {
                        dst[b * 32 + i] = qs[bi * 32 + i] as f32 * d;
                    }
                }
            }
            PackedWeightData::Q4_0 {
                scales,
                qs,
                blocks_per_row,
            } => {
                for b in 0..*blocks_per_row {
                    let bi = row * blocks_per_row + b;
                    let d = scales[bi];
                    for i in 0..16 {
                        let byte = qs[bi * 16 + i];
                        dst[b * 32 + i] = ((byte & 0x0F) as i32 - 8) as f32 * d;
                        dst[b * 32 + i + 16] = (((byte >> 4) & 0x0F) as i32 - 8) as f32 * d;
                    }
                }
            }
        }
        Ok(())
    }

    /// Packs bytes into a `Q8_0` GGUF-compatible raw block buffer (for tests & converters).
    pub fn pack_f32_to_q8_0_gguf_bytes(values: &[f32]) -> Result<Vec<u8>> {
        if !values.len().is_multiple_of(32) {
            return Err(EngineError::InvalidInput(
                "Q8_0 block packing requires length divisible by 32".into(),
            ));
        }
        let mut bytes = Vec::with_capacity((values.len() / 32) * 34);
        for blk in values.chunks_exact(32) {
            let max_abs = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let d = max_abs / 127.0;
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            bytes.extend_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
            for &x in blk {
                bytes.push((x * inv_d).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        Ok(bytes)
    }

    /// Packs bytes into a `Q4_0` GGUF-compatible raw block buffer (for tests & converters).
    pub fn pack_f32_to_q4_0_gguf_bytes(values: &[f32]) -> Result<Vec<u8>> {
        if !values.len().is_multiple_of(32) {
            return Err(EngineError::InvalidInput(
                "Q4_0 block packing requires length divisible by 32".into(),
            ));
        }
        let mut bytes = Vec::with_capacity((values.len() / 32) * 18);
        for blk in values.chunks_exact(32) {
            let max_abs = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let d = max_abs / 7.0;
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            bytes.extend_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
            for i in 0..16 {
                let lo = ((blk[i] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                let hi = ((blk[i + 16] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                bytes.push((lo & 0x0F) | ((hi & 0x0F) << 4));
            }
        }
        Ok(bytes)
    }
}
