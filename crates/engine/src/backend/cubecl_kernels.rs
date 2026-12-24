//! Native GPU compute kernels compiled with **`cubecl` 0.11** (Vulkan / Metal / CUDA / ROCm / WGPU).
//!
//! Every kernel below is compiled from pure Rust via `#[cube(launch_unchecked)]`
//! to SPIR-V (Vulkan), MSL (Metal), WGSL (WGPU), PTX (CUDA), or HIP/ROCm.
//! All launches validate buffer lengths, integer widths, and WGPU 65,535-workgroup
//! dimension limits before invoking `unsafe { launch_unchecked }`.

use crate::backend::{
    BackendKind, ComputeBackend, ComputeDeviceInfo, CpuSimdBackend, check_linear_dims, checked_mul,
};
use crate::tensor::{LinearWeight, PackedWeightData};
use crate::{EngineError, Result};
use cubecl::calculate_cube_count_elemwise;
use cubecl::prelude::*;
use std::sync::Arc;

const MAX_WG_PER_DIM: usize = 65_535;
const ELEMWISE_BLOCK: usize = 256;

// ---------------------------------------------------------------------------
// CubeCL kernel definitions
// ---------------------------------------------------------------------------

/// Fused RMSNorm kernel: one cube per row of length `dim`, cooperative reduction
/// in shared memory across `block_size` (must be power-of-two) threads.
#[cube(launch_unchecked)]
pub fn rmsnorm_kernel(
    x: &[f32],
    weight: &[f32],
    out: &mut [f32],
    dim: u32,
    eps: f32,
    half_block: u32,
    #[comptime] block_size: usize,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X;
    let tid_us = tid as usize;
    let d = dim;
    let base = row * (dim as usize);

    let mut partial = 0.0f32;
    let mut i = tid;
    while i < d {
        let v = x[base + (i as usize)];
        partial += v * v;
        i += block_size as u32;
    }

    let mut shared: Shared<[f32]> = Shared::new_slice(block_size);
    shared[tid_us] = partial;
    sync_cube();

    let mut stride = half_block;
    while stride > 0u32 {
        if tid < stride {
            let other = shared[tid_us + (stride as usize)];
            let cur = shared[tid_us];
            shared[tid_us] = cur + other;
        }
        sync_cube();
        stride = stride / 2u32;
    }

    let total_sq = shared[0usize];
    let scale = 1.0f32 / (total_sq / (dim as f32) + eps).sqrt();
    let mut j = tid;
    while j < d {
        let idx = base + (j as usize);
        out[idx] = x[idx] * scale * weight[j as usize];
        j += block_size as u32;
    }
}

/// Elementwise fused SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
#[cube(launch_unchecked)]
pub fn swiglu_kernel(gate: &[f32], up: &[f32], out: &mut [f32], n: u32) {
    let idx = ABSOLUTE_POS;
    if idx < n as usize {
        let g = gate[idx];
        let silu_g = g / (1.0f32 + (-g).exp());
        out[idx] = silu_g * up[idx];
    }
}

/// Elementwise in-place SiLU activation: `x[i] = x[i] / (1 + exp(-x[i]))`.
#[cube(launch_unchecked)]
pub fn silu_kernel(x: &mut [f32], n: u32) {
    let idx = ABSOLUTE_POS;
    if idx < n as usize {
        let v = x[idx];
        x[idx] = v / (1.0f32 + (-v).exp());
    }
}

/// Gated Linear Unit with sigmoid gate over `[rows, 2 * dim]`.
#[cube(launch_unchecked)]
pub fn glu_sigmoid_kernel(x: &[f32], out: &mut [f32], total: u32, dim: u32) {
    let idx = ABSOLUTE_POS;
    if idx < total as usize {
        let d = dim as usize;
        let r = idx / d;
        let c = idx % d;
        let a = x[r * 2usize * d + c];
        let b = x[r * 2usize * d + d + c];
        out[idx] = a / (1.0f32 + (-b).exp());
    }
}

/// In-place NeoX (`rotate_half`) RoPE kernel over `[seq_len, num_heads, head_dim]`.
#[cube(launch_unchecked)]
pub fn rope_neox_kernel(
    x: &mut [f32],
    total_pairs: u32,
    num_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    theta: f32,
) {
    let idx = ABSOLUTE_POS;
    if idx < total_pairs as usize {
        let half = (head_dim / 2u32) as usize;
        let i = idx % half;
        let rem = idx / half;
        let nh = num_heads as usize;
        let h = rem % nh;
        let t = rem / nh;
        let hd = head_dim as usize;
        let base = (t * nh + h) * hd;
        let exp_val = (2usize * i) as f32 / (head_dim as f32);
        let inv_freq = 1.0f32 / theta.powf(exp_val);
        let angle = ((pos_offset as usize + t) as f32) * inv_freq;
        let c = angle.cos();
        let s = angle.sin();
        let x0 = x[base + i];
        let x1 = x[base + half + i];
        x[base + i] = x0 * c - x1 * s;
        x[base + half + i] = x1 * c + x0 * s;
    }
}

/// Shared-memory 16x16 tiled linear GEMM kernel with coalesced weight loads:
/// `out[row, col] = sum_k x[row, k] * w[col, k] + bias[col]`.
#[cube(launch_unchecked)]
pub fn linear_f32_tiled_kernel(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    rows: u32,
    in_features: u32,
    out_features: u32,
    has_bias: u32,
    #[comptime] tile: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let row = CUBE_POS_Y as usize * tile + ty;
    let col = CUBE_POS_X as usize * tile + tx;
    let m = rows as usize;
    let k_dim = in_features as usize;
    let n_dim = out_features as usize;

    // Pad tile stride by 1 to avoid shared-memory bank conflicts on transposed writes.
    let stride_s = tile + 1usize;
    let mut tile_x: Shared<[f32]> = Shared::new_slice(tile * stride_s);
    let mut tile_w: Shared<[f32]> = Shared::new_slice(tile * stride_s);

    let mut acc = 0.0f32;
    let tile_u = tile as u32;
    let num_tiles = in_features.div_ceil(tile_u);
    let mut kt = 0u32;
    while kt < num_tiles {
        let kx = (kt * tile_u) as usize + tx;
        if row < m && kx < k_dim {
            tile_x[ty * stride_s + tx] = x[row * k_dim + kx];
        } else {
            tile_x[ty * stride_s + tx] = 0.0f32;
        }
        // Coalesced load: adjacent tx lanes read contiguous K elements of row (cube_x * tile + ty).
        let w_row = CUBE_POS_X as usize * tile + ty;
        if w_row < n_dim && kx < k_dim {
            tile_w[tx * stride_s + ty] = w[w_row * k_dim + kx];
        } else {
            tile_w[tx * stride_s + ty] = 0.0f32;
        }
        sync_cube();

        let mut p = 0u32;
        while p < tile_u {
            let pus = p as usize;
            acc += tile_x[ty * stride_s + pus] * tile_w[pus * stride_s + tx];
            p += 1u32;
        }
        sync_cube();
        kt += 1u32;
    }

    if row < m && col < n_dim {
        if has_bias != 0u32 {
            acc += bias[col];
        }
        out[row * n_dim + col] = acc;
    }
}

/// Depthwise 1D convolution over time-major `[seq_len, channels]` input with bias & optional SiLU.
#[cube(launch_unchecked)]
pub fn depthwise_conv1d_kernel(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
    total: u32,
    seq_len: u32,
    channels: u32,
    kernel_size: u32,
    padding: u32,
    apply_silu: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx < total as usize {
        let ch = channels as usize;
        let pad = padding as usize;
        let sl = seq_len as usize;
        let t = idx / ch;
        let c = idx % ch;
        let mut acc = bias[c];
        let w_base = c * (kernel_size as usize);
        let mut k = 0u32;
        while k < kernel_size {
            let kus = k as usize;
            let num = t + kus;
            if num >= pad {
                let ti = num - pad;
                if ti < sl {
                    acc += x[ti * ch + c] * weight[w_base + kus];
                }
            }
            k += 1u32;
        }
        if apply_silu != 0u32 {
            acc = acc / (1.0f32 + (-acc).exp());
        }
        out[idx] = acc;
    }
}

// ---------------------------------------------------------------------------
// Generic CubeCL backend wrapper
// ---------------------------------------------------------------------------

/// Compute backend executing compiled CubeCL kernels via a non-generic [`Client`].
pub struct CubeclBackend {
    client: Client,
    kind: BackendKind,
    device_name: String,
    cpu_fallback: CpuSimdBackend,
}

impl CubeclBackend {
    pub fn new(client: Client, kind: BackendKind, device_name: String) -> Self {
        Self {
            client,
            kind,
            device_name,
            cpu_fallback: CpuSimdBackend::new(),
        }
    }

    #[inline]
    fn alloc_f32(&self, data: &[f32]) -> cubecl::server::Handle {
        self.client.create_from_slice(f32::as_bytes(data))
    }

    #[inline]
    fn read_f32(&self, handle: cubecl::server::Handle, dst: &mut [f32]) -> Result<()> {
        let bytes = self
            .client
            .read_one(handle)
            .map_err(|e| EngineError::Backend {
                backend: self.device_name.clone(),
                message: format!("GPU readback failed: {e:?}"),
            })?;
        let slice = f32::from_bytes(&bytes);
        if slice.len() < dst.len() {
            return Err(EngineError::Backend {
                backend: self.device_name.clone(),
                message: format!(
                    "truncated readback: got {} floats, expected {}",
                    slice.len(),
                    dst.len()
                ),
            });
        }
        dst.copy_from_slice(&slice[..dst.len()]);
        Ok(())
    }

    fn elemwise_count(&self, total: usize) -> CubeCount {
        calculate_cube_count_elemwise(&self.client, total, CubeDim::new_1d(ELEMWISE_BLOCK as u32))
    }
}

impl ComputeBackend for CubeclBackend {
    fn kind(&self) -> BackendKind {
        self.kind
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn cubecl_client(&self) -> Option<&Client> {
        Some(&self.client)
    }

    fn linear(&self, x: &[f32], rows: usize, w: &LinearWeight, out: &mut [f32]) -> Result<()> {
        check_linear_dims(x, rows, w, out)?;
        // Single-token GEMV & quantized/BF16 weights stay on SIMD CPU for host-resident models
        // to avoid uploading full weight matrices on every call.
        let PackedWeightData::F32(wf) = w.data() else {
            return self.cpu_fallback.linear(x, rows, w, out);
        };
        let flops = rows
            .saturating_mul(w.out_features())
            .saturating_mul(w.in_features());
        const TILE: usize = 16;
        let gx = w.out_features().div_ceil(TILE);
        let gy = rows.div_ceil(TILE);
        if rows < 8 || flops < 64 * 1024 || gx > MAX_WG_PER_DIM || gy > MAX_WG_PER_DIM {
            return self.cpu_fallback.linear(x, rows, w, out);
        }
        let (Ok(rows_u), Ok(in_u), Ok(out_u)) = (
            u32::try_from(rows),
            u32::try_from(w.in_features()),
            u32::try_from(w.out_features()),
        ) else {
            return self.cpu_fallback.linear(x, rows, w, out);
        };

        let x_h = self.alloc_f32(x);
        let w_h = self.alloc_f32(wf);
        let zero_bias = [0.0f32; 1];
        let (b_h, b_len, has_bias) = match w.bias() {
            Some(b) => (self.alloc_f32(b), b.len(), 1u32),
            None => (self.alloc_f32(&zero_bias), 1usize, 0u32),
        };
        let out_h = self.client.empty(out.len() * std::mem::size_of::<f32>());

        unsafe {
            linear_f32_tiled_kernel::launch_unchecked(
                &self.client,
                CubeCount::Static(gx as u32, gy as u32, 1),
                CubeDim::new_2d(TILE as u32, TILE as u32),
                BufferArg::from_raw_parts(x_h, x.len()),
                BufferArg::from_raw_parts(w_h, wf.len()),
                BufferArg::from_raw_parts(b_h, b_len),
                BufferArg::from_raw_parts(out_h.clone(), out.len()),
                rows_u,
                in_u,
                out_u,
                has_bias,
                TILE,
            );
        }
        self.read_f32(out_h, out)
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
        let Ok(dim_u) = u32::try_from(dim) else {
            return self.cpu_fallback.rms_norm(x, rows, dim, weight, eps, out);
        };
        if total < 8192 || rows == 0 || rows > MAX_WG_PER_DIM {
            return self.cpu_fallback.rms_norm(x, rows, dim, weight, eps, out);
        }
        let x_h = self.alloc_f32(x);
        let w_h = self.alloc_f32(weight);
        let out_h = self.client.empty(total * std::mem::size_of::<f32>());
        const BLOCK: usize = 256;
        debug_assert!(BLOCK.is_power_of_two());
        unsafe {
            rmsnorm_kernel::launch_unchecked(
                &self.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(BLOCK as u32),
                BufferArg::from_raw_parts(x_h, x.len()),
                BufferArg::from_raw_parts(w_h, weight.len()),
                BufferArg::from_raw_parts(out_h.clone(), total),
                dim_u,
                eps,
                (BLOCK / 2) as u32,
                BLOCK,
            );
        }
        self.read_f32(out_h, out)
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
        let total_pairs = total / 2;
        if total_pairs < 8192 {
            return self
                .cpu_fallback
                .rope_neox(x, seq_len, num_heads, head_dim, pos_offset, theta);
        }
        let (Ok(tp_u), Ok(nh_u), Ok(hd_u), Ok(po_u)) = (
            u32::try_from(total_pairs),
            u32::try_from(num_heads),
            u32::try_from(head_dim),
            u32::try_from(pos_offset),
        ) else {
            return self
                .cpu_fallback
                .rope_neox(x, seq_len, num_heads, head_dim, pos_offset, theta);
        };
        let x_h = self.alloc_f32(x);
        unsafe {
            rope_neox_kernel::launch_unchecked(
                &self.client,
                self.elemwise_count(total_pairs),
                CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                BufferArg::from_raw_parts(x_h.clone(), total),
                tp_u,
                nh_u,
                hd_u,
                po_u,
                theta,
            );
        }
        self.read_f32(x_h, x)
    }

    fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<()> {
        if gate.len() != up.len() || gate.len() != out.len() {
            return Err(EngineError::InvalidInput(
                "swiglu buffer length mismatch".into(),
            ));
        }
        let n = gate.len();
        let Ok(n_u) = u32::try_from(n) else {
            return self.cpu_fallback.swiglu(gate, up, out);
        };
        if n < 16_384 {
            return self.cpu_fallback.swiglu(gate, up, out);
        }
        let g_h = self.alloc_f32(gate);
        let u_h = self.alloc_f32(up);
        let o_h = self.client.empty(n * std::mem::size_of::<f32>());
        unsafe {
            swiglu_kernel::launch_unchecked(
                &self.client,
                self.elemwise_count(n),
                CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                BufferArg::from_raw_parts(g_h, n),
                BufferArg::from_raw_parts(u_h, n),
                BufferArg::from_raw_parts(o_h.clone(), n),
                n_u,
            );
        }
        self.read_f32(o_h, out)
    }

    fn silu_inplace(&self, x: &mut [f32]) -> Result<()> {
        let n = x.len();
        let Ok(n_u) = u32::try_from(n) else {
            return self.cpu_fallback.silu_inplace(x);
        };
        if n < 16_384 {
            return self.cpu_fallback.silu_inplace(x);
        }
        let x_h = self.alloc_f32(x);
        unsafe {
            silu_kernel::launch_unchecked(
                &self.client,
                self.elemwise_count(n),
                CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                BufferArg::from_raw_parts(x_h.clone(), n),
                n_u,
            );
        }
        self.read_f32(x_h, x)
    }

    fn glu_sigmoid(&self, x: &[f32], rows: usize, dim: usize, out: &mut [f32]) -> Result<()> {
        let total = checked_mul(rows, dim, "glu_sigmoid")?;
        let in_len = checked_mul(total, 2, "glu_sigmoid")?;
        if x.len() != in_len || out.len() != total {
            return Err(EngineError::InvalidInput(
                "glu_sigmoid buffer length mismatch".into(),
            ));
        }
        let (Ok(tot_u), Ok(dim_u)) = (u32::try_from(total), u32::try_from(dim)) else {
            return self.cpu_fallback.glu_sigmoid(x, rows, dim, out);
        };
        if total < 16_384 {
            return self.cpu_fallback.glu_sigmoid(x, rows, dim, out);
        }
        let x_h = self.alloc_f32(x);
        let o_h = self.client.empty(total * std::mem::size_of::<f32>());
        unsafe {
            glu_sigmoid_kernel::launch_unchecked(
                &self.client,
                self.elemwise_count(total),
                CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                BufferArg::from_raw_parts(x_h, in_len),
                BufferArg::from_raw_parts(o_h.clone(), total),
                tot_u,
                dim_u,
            );
        }
        self.read_f32(o_h, out)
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
        self.cpu_fallback.attention_gqa(
            q, k, v, q_len, kv_len, n_heads, n_kv_heads, head_dim, causal, pos_offset, valid_kv,
            out,
        )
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
        let (Ok(tot_u), Ok(sl_u), Ok(ch_u), Ok(ks_u), Ok(pad_u)) = (
            u32::try_from(total),
            u32::try_from(seq_len),
            u32::try_from(channels),
            u32::try_from(kernel_size),
            u32::try_from(padding),
        ) else {
            return self.cpu_fallback.depthwise_conv1d_time_major(
                x,
                seq_len,
                channels,
                weight,
                bias,
                kernel_size,
                padding,
                apply_silu,
                out,
            );
        };
        if total < 16_384 {
            return self.cpu_fallback.depthwise_conv1d_time_major(
                x,
                seq_len,
                channels,
                weight,
                bias,
                kernel_size,
                padding,
                apply_silu,
                out,
            );
        }
        let x_h = self.alloc_f32(x);
        let w_h = self.alloc_f32(weight);
        let b_h = self.alloc_f32(bias);
        let o_h = self.client.empty(total * std::mem::size_of::<f32>());
        unsafe {
            depthwise_conv1d_kernel::launch_unchecked(
                &self.client,
                self.elemwise_count(total),
                CubeDim::new_1d(ELEMWISE_BLOCK as u32),
                BufferArg::from_raw_parts(x_h, total),
                BufferArg::from_raw_parts(w_h, w_len),
                BufferArg::from_raw_parts(b_h, channels),
                BufferArg::from_raw_parts(o_h.clone(), total),
                tot_u,
                sl_u,
                ch_u,
                ks_u,
                pad_u,
                u32::from(apply_silu),
            );
        }
        self.read_f32(o_h, out)
    }
}

// ---------------------------------------------------------------------------
// Runtime constructors & safe GPU probing
// ---------------------------------------------------------------------------

fn client_display_name(client: &cubecl::client::Client) -> String {
    let hw = client.properties().identity.name.trim();
    if !hw.is_empty() {
        hw.to_string()
    } else {
        client.name().trim().to_string()
    }
}

#[cfg(feature = "wgpu")]
pub fn create_wgpu_backend() -> Result<Arc<dyn ComputeBackend>> {
    use cubecl::device::{Device, WgpuDevice};
    let result = std::panic::catch_unwind(|| {
        let dev = Device::Wgpu(WgpuDevice::default());
        let client = dev.client();
        let name = format!("cubecl-wgpu ({})", client_display_name(&client));
        Arc::new(CubeclBackend::new(client, BackendKind::CubeclWgpu, name))
            as Arc<dyn ComputeBackend>
    });
    result.map_err(|_| EngineError::Backend {
        backend: "cubecl-wgpu".into(),
        message: "no compatible GPU adapter available".into(),
    })
}

#[cfg(feature = "vulkan")]
pub fn create_vulkan_backend() -> Result<Arc<dyn ComputeBackend>> {
    use cubecl::device::{Device, WgpuBackend, WgpuDevice};
    let result = std::panic::catch_unwind(|| {
        let dev = Device::Wgpu(WgpuDevice {
            backend: WgpuBackend::Vulkan,
            ..WgpuDevice::default()
        });
        let client = dev.client();
        let name = format!("cubecl-vulkan ({})", client_display_name(&client));
        Arc::new(CubeclBackend::new(client, BackendKind::CubeclVulkan, name))
            as Arc<dyn ComputeBackend>
    });
    result.map_err(|_| EngineError::Backend {
        backend: "cubecl-vulkan".into(),
        message: "failed to initialize Vulkan runtime".into(),
    })
}

#[cfg(feature = "metal")]
pub fn create_metal_backend() -> Result<Arc<dyn ComputeBackend>> {
    use cubecl::device::{Device, WgpuBackend, WgpuDevice};
    let result = std::panic::catch_unwind(|| {
        let dev = Device::Wgpu(WgpuDevice {
            backend: WgpuBackend::Metal,
            ..WgpuDevice::default()
        });
        let client = dev.client();
        let name = format!("cubecl-metal ({})", client_display_name(&client));
        Arc::new(CubeclBackend::new(client, BackendKind::CubeclMetal, name))
            as Arc<dyn ComputeBackend>
    });
    result.map_err(|_| EngineError::Backend {
        backend: "cubecl-metal".into(),
        message: "failed to initialize Metal runtime".into(),
    })
}

#[cfg(feature = "cuda")]
pub fn create_cuda_backend() -> Result<Arc<dyn ComputeBackend>> {
    use cubecl::device::{CudaDevice, Device};
    let result = std::panic::catch_unwind(|| {
        let dev = Device::Cuda(CudaDevice::default());
        let client = dev.client();
        let name = format!("cubecl-cuda ({})", client_display_name(&client));
        Arc::new(CubeclBackend::new(client, BackendKind::CubeclCuda, name))
            as Arc<dyn ComputeBackend>
    });
    result.map_err(|_| EngineError::Backend {
        backend: "cubecl-cuda".into(),
        message: "failed to initialize CUDA runtime".into(),
    })
}

#[cfg(feature = "rocm")]
pub fn create_rocm_backend() -> Result<Arc<dyn ComputeBackend>> {
    use cubecl::device::{AmdDevice, Device};
    let result = std::panic::catch_unwind(|| {
        let dev = Device::Hip(AmdDevice::default());
        let client = dev.client();
        let name = format!("cubecl-rocm ({})", client_display_name(&client));
        Arc::new(CubeclBackend::new(client, BackendKind::CubeclRocm, name))
            as Arc<dyn ComputeBackend>
    });
    result.map_err(|_| EngineError::Backend {
        backend: "cubecl-rocm".into(),
        message: "failed to initialize ROCm/HIP runtime".into(),
    })
}

#[cfg(feature = "cubecl-cpu")]
pub fn create_cubecl_cpu_backend() -> Result<Arc<dyn ComputeBackend>> {
    use cubecl::device::{CpuDevice, Device};
    let dev = Device::Cpu(CpuDevice::default());
    let client = dev.client();
    let name = format!("cubecl-cpu ({})", client.name());
    Ok(Arc::new(CubeclBackend::new(
        client,
        BackendKind::CubeclCpu,
        name,
    )))
}

/// Probes available CubeCL GPU runtimes in platform preference order.
pub fn try_default_gpu() -> Option<Arc<dyn ComputeBackend>> {
    #[cfg(feature = "cuda")]
    if let Ok(b) = create_cuda_backend() {
        return Some(b);
    }
    #[cfg(feature = "rocm")]
    if let Ok(b) = create_rocm_backend() {
        return Some(b);
    }
    #[cfg(feature = "metal")]
    if let Ok(b) = create_metal_backend() {
        return Some(b);
    }
    #[cfg(feature = "vulkan")]
    if let Ok(b) = create_vulkan_backend() {
        return Some(b);
    }
    #[cfg(feature = "wgpu")]
    if let Ok(b) = create_wgpu_backend() {
        return Some(b);
    }
    None
}

/// Enumerates all hardware GPU devices across the linked CubeCL runtimes,
/// skipping software rasterizers (e.g. WARP / llvmpipe / lavapipe).
pub fn enumerate_gpu_devices() -> Vec<ComputeDeviceInfo> {
    use cubecl::device::{Device, MetalDevice, WgpuDeviceKind};

    let Ok(all) = std::panic::catch_unwind(Device::enumerate_all) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for dev in all {
        let meta: Option<(String, BackendKind, &'static str, &'static str)> = match &dev {
            Device::Cuda(c) => Some((
                format!("cubecl-cuda:{}", c.index),
                BackendKind::CubeclCuda,
                "discrete_gpu",
                "CUDA GPU",
            )),
            Device::Hip(a) => Some((
                format!("cubecl-rocm:{}", a.index),
                BackendKind::CubeclRocm,
                "discrete_gpu",
                "ROCm GPU",
            )),
            Device::Metal(m) => match m {
                MetalDevice::DiscreteGpu(i) => Some((
                    format!("cubecl-metal:discrete:{i}"),
                    BackendKind::CubeclMetal,
                    "discrete_gpu",
                    "Discrete GPU",
                )),
                MetalDevice::IntegratedGpu(i) => Some((
                    format!("cubecl-metal:integrated:{i}"),
                    BackendKind::CubeclMetal,
                    "integrated_gpu",
                    "Integrated GPU",
                )),
                MetalDevice::DefaultDevice => Some((
                    "cubecl-metal".to_string(),
                    BackendKind::CubeclMetal,
                    "gpu",
                    "Metal GPU",
                )),
                MetalDevice::Existing(_) => None,
            },
            Device::Wgpu(w) => {
                #[cfg(feature = "wgpu")]
                let (wgpu_prefix, wgpu_kind) = ("cubecl-wgpu", BackendKind::CubeclWgpu);
                #[cfg(all(not(feature = "wgpu"), feature = "vulkan"))]
                let (wgpu_prefix, wgpu_kind) = ("cubecl-vulkan", BackendKind::CubeclVulkan);
                #[cfg(all(not(feature = "wgpu"), not(feature = "vulkan"), feature = "metal"))]
                let (wgpu_prefix, wgpu_kind) = ("cubecl-metal", BackendKind::CubeclMetal);
                #[cfg(not(any(feature = "wgpu", feature = "vulkan", feature = "metal")))]
                let (wgpu_prefix, wgpu_kind) = ("cubecl-wgpu", BackendKind::CubeclWgpu);

                match w.kind {
                    WgpuDeviceKind::DiscreteGpu(i) => Some((
                        format!("{wgpu_prefix}:discrete:{i}"),
                        wgpu_kind,
                        "discrete_gpu",
                        "Discrete GPU",
                    )),
                    WgpuDeviceKind::IntegratedGpu(i) => Some((
                        format!("{wgpu_prefix}:integrated:{i}"),
                        wgpu_kind,
                        "integrated_gpu",
                        "Integrated GPU",
                    )),
                    WgpuDeviceKind::VirtualGpu(i) => Some((
                        format!("{wgpu_prefix}:virtual:{i}"),
                        wgpu_kind,
                        "virtual_gpu",
                        "Virtual GPU",
                    )),
                    WgpuDeviceKind::Other(i) => {
                        Some((format!("{wgpu_prefix}:other:{i}"), wgpu_kind, "gpu", "GPU"))
                    }
                    WgpuDeviceKind::Cpu
                    | WgpuDeviceKind::DefaultDevice
                    | WgpuDeviceKind::Existing(_) => None,
                }
            }
            _ => None,
        };
        let Some((id, backend, kind, fallback_tag)) = meta else {
            continue;
        };
        if out
            .iter()
            .any(|existing: &ComputeDeviceInfo| existing.id == id)
        {
            continue;
        }
        let client_name = std::panic::catch_unwind(|| client_display_name(&dev.client())).ok();
        let Some(raw_name) = client_name else {
            continue;
        };
        let trimmed = raw_name.trim();
        let label = if trimmed.is_empty() {
            fallback_tag.to_string()
        } else {
            format!("{trimmed} ({fallback_tag})")
        };
        out.push(ComputeDeviceInfo {
            id,
            label,
            backend,
            kind: kind.to_string(),
        });
    }
    out
}

#[cfg(any(feature = "wgpu", feature = "vulkan", feature = "metal"))]
fn parse_wgpu_device_kind(kind_str: &str, idx_str: &str) -> Result<cubecl::device::WgpuDeviceKind> {
    use cubecl::device::WgpuDeviceKind;
    let idx: usize = idx_str
        .parse()
        .map_err(|_| EngineError::InvalidInput(format!("invalid GPU device index {idx_str:?}")))?;
    match kind_str {
        "discrete" => Ok(WgpuDeviceKind::DiscreteGpu(idx)),
        "integrated" => Ok(WgpuDeviceKind::IntegratedGpu(idx)),
        "virtual" => Ok(WgpuDeviceKind::VirtualGpu(idx)),
        "other" => Ok(WgpuDeviceKind::Other(idx)),
        _ => Err(EngineError::InvalidInput(format!(
            "unknown GPU device kind {kind_str:?}"
        ))),
    }
}

/// Constructs a CubeCL backend pinned to a specific enumerated device selector
/// such as `"cubecl-wgpu:discrete:0"`, `"cubecl-wgpu:integrated:0"`,
/// `"cubecl-vulkan:discrete:0"`, `"cubecl-cuda:0"`, or `"cubecl-rocm:0"`.
pub fn create_backend_for_device(selector: &str) -> Result<Arc<dyn ComputeBackend>> {
    use cubecl::device::Device;
    let parts: Vec<&str> = selector.split(':').collect();
    match parts.as_slice() {
        #[cfg(feature = "wgpu")]
        ["cubecl-wgpu", kind_str, idx_str] => {
            let kind = parse_wgpu_device_kind(kind_str, idx_str)?;
            let dev = Device::wgpu(kind).map_err(|e| EngineError::Backend {
                backend: selector.to_string(),
                message: e.to_string(),
            })?;
            let result = std::panic::catch_unwind(|| {
                let client = dev.client();
                let name = format!("cubecl-wgpu ({})", client_display_name(&client));
                Arc::new(CubeclBackend::new(client, BackendKind::CubeclWgpu, name))
                    as Arc<dyn ComputeBackend>
            });
            result.map_err(|_| EngineError::Backend {
                backend: selector.to_string(),
                message: "failed to initialize selected WGPU adapter".into(),
            })
        }
        #[cfg(feature = "vulkan")]
        ["cubecl-vulkan", kind_str, idx_str] => {
            let kind = parse_wgpu_device_kind(kind_str, idx_str)?;
            let dev = Device::vulkan(kind).map_err(|e| EngineError::Backend {
                backend: selector.to_string(),
                message: e.to_string(),
            })?;
            let result = std::panic::catch_unwind(|| {
                let client = dev.client();
                let name = format!("cubecl-vulkan ({})", client_display_name(&client));
                Arc::new(CubeclBackend::new(client, BackendKind::CubeclVulkan, name))
                    as Arc<dyn ComputeBackend>
            });
            result.map_err(|_| EngineError::Backend {
                backend: selector.to_string(),
                message: "failed to initialize selected Vulkan adapter".into(),
            })
        }
        #[cfg(feature = "metal")]
        ["cubecl-metal", kind_str, idx_str] => {
            let kind = parse_wgpu_device_kind(kind_str, idx_str)?;
            let dev = Device::metal_msl(kind).map_err(|e| EngineError::Backend {
                backend: selector.to_string(),
                message: e.to_string(),
            })?;
            let result = std::panic::catch_unwind(|| {
                let client = dev.client();
                let name = format!("cubecl-metal ({})", client_display_name(&client));
                Arc::new(CubeclBackend::new(client, BackendKind::CubeclMetal, name))
                    as Arc<dyn ComputeBackend>
            });
            result.map_err(|_| EngineError::Backend {
                backend: selector.to_string(),
                message: "failed to initialize selected Metal adapter".into(),
            })
        }
        #[cfg(feature = "cuda")]
        ["cubecl-cuda", idx_str] => {
            let idx: usize = idx_str.parse().map_err(|_| {
                EngineError::InvalidInput(format!("invalid CUDA device index {idx_str:?}"))
            })?;
            let dev = Device::cuda(idx).map_err(|e| EngineError::Backend {
                backend: selector.to_string(),
                message: e.to_string(),
            })?;
            let result = std::panic::catch_unwind(|| {
                let client = dev.client();
                let name = format!("cubecl-cuda ({})", client_display_name(&client));
                Arc::new(CubeclBackend::new(client, BackendKind::CubeclCuda, name))
                    as Arc<dyn ComputeBackend>
            });
            result.map_err(|_| EngineError::Backend {
                backend: selector.to_string(),
                message: "failed to initialize selected CUDA device".into(),
            })
        }
        #[cfg(feature = "rocm")]
        ["cubecl-rocm", idx_str] => {
            let idx: usize = idx_str.parse().map_err(|_| {
                EngineError::InvalidInput(format!("invalid ROCm device index {idx_str:?}"))
            })?;
            let dev = Device::rocm(idx).map_err(|e| EngineError::Backend {
                backend: selector.to_string(),
                message: e.to_string(),
            })?;
            let result = std::panic::catch_unwind(|| {
                let client = dev.client();
                let name = format!("cubecl-rocm ({})", client_display_name(&client));
                Arc::new(CubeclBackend::new(client, BackendKind::CubeclRocm, name))
                    as Arc<dyn ComputeBackend>
            });
            result.map_err(|_| EngineError::Backend {
                backend: selector.to_string(),
                message: "failed to initialize selected ROCm device".into(),
            })
        }
        _ => Err(EngineError::Backend {
            backend: selector.to_string(),
            message: format!("unsupported or unlinked compute device selector {selector:?}"),
        }),
    }
}
