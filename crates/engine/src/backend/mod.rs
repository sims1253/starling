//! Compute backend abstraction uniting CubeCL GPU kernels and pure-Rust SIMD CPU fallback.

pub mod cpu;
#[cfg(any(
    feature = "wgpu",
    feature = "vulkan",
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "cubecl-cpu"
))]
pub mod cubecl_kernels;

use crate::tensor::LinearWeight;
use crate::{EngineError, Result};
use std::sync::Arc;

pub use cpu::CpuSimdBackend;

/// Selected execution runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    /// Pure-Rust SIMD CPU fallback (`pulp` + `faer`).
    CpuSimd,
    /// CubeCL WGPU runtime (Vulkan / Metal / DX12 / WebGPU).
    CubeclWgpu,
    /// CubeCL direct Vulkan SPIR-V runtime.
    CubeclVulkan,
    /// CubeCL direct Metal MSL runtime.
    CubeclMetal,
    /// CubeCL native CUDA runtime.
    CubeclCuda,
    /// CubeCL native ROCm/HIP runtime.
    CubeclRocm,
    /// CubeCL experimental CPU JIT runtime.
    CubeclCpu,
}

/// Validates input/output dimensions for `linear` before executing any kernel.
pub(crate) fn check_linear_dims(
    x: &[f32],
    rows: usize,
    w: &LinearWeight,
    out: &[f32],
) -> Result<()> {
    let expected_x = rows
        .checked_mul(w.in_features())
        .ok_or_else(|| EngineError::InvalidInput("linear input shape overflow".into()))?;
    let expected_out = rows
        .checked_mul(w.out_features())
        .ok_or_else(|| EngineError::InvalidInput("linear output shape overflow".into()))?;
    if x.len() != expected_x {
        return Err(EngineError::InvalidInput(format!(
            "linear input len {} != {} * {}",
            x.len(),
            rows,
            w.in_features()
        )));
    }
    if out.len() != expected_out {
        return Err(EngineError::InvalidInput(format!(
            "linear output len {} != {} * {}",
            out.len(),
            rows,
            w.out_features()
        )));
    }
    Ok(())
}

/// Validates dimensions for elementwise / reduction / conv ops before unsafe GPU launches.
pub(crate) fn checked_mul(a: usize, b: usize, label: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| EngineError::InvalidInput(format!("{label} size overflow ({a} * {b})")))
}

/// Core numerical primitives required by FastConformer, Cohere2 decoder, alignment
/// heads, Silero VAD, and future TTS models.
pub trait ComputeBackend: Send + Sync {
    /// Identifies the concrete backend runtime.
    fn kind(&self) -> BackendKind;

    /// Human-readable device description (e.g. `"cpu-simd (V3)"` or GPU adapter name).
    fn device_name(&self) -> &str;

    /// Matrix multiplication `out[m, n] = sum_k x[m, k] * w[n, k] + bias[n]`.
    fn linear(&self, x: &[f32], rows: usize, w: &LinearWeight, out: &mut [f32]) -> Result<()>;

    /// RMSNorm over the trailing `dim` axis of `[rows, dim]`.
    fn rms_norm(
        &self,
        x: &[f32],
        rows: usize,
        dim: usize,
        weight: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> Result<()>;

    /// In-place NeoX (`rotate_half`) rotary position embedding on `[seq_len, num_heads, head_dim]`.
    fn rope_neox(
        &self,
        x: &mut [f32],
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> Result<()>;

    /// Elementwise fused SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
    fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<()>;

    /// In-place SiLU: `x = x * sigmoid(x)`.
    fn silu_inplace(&self, x: &mut [f32]) -> Result<()>;

    /// Gated Linear Unit along the trailing dimension of `[rows, 2 * dim]`.
    fn glu_sigmoid(&self, x: &[f32], rows: usize, dim: usize, out: &mut [f32]) -> Result<()>;

    /// Multi-head / grouped-query scaled dot-product attention with online softmax.
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;

    /// Depthwise 1D convolution over time-major `[seq_len, channels]` input with
    /// weights `[channels, kernel_size]` and bias `[channels]` (already BN-folded).
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;
}

/// Probes available CubeCL GPU runtimes, returning `None` on CPU-only hosts or
/// builds compiled without GPU features.
pub fn try_default_gpu() -> Option<Arc<dyn ComputeBackend>> {
    #[cfg(any(
        feature = "wgpu",
        feature = "vulkan",
        feature = "metal",
        feature = "cuda",
        feature = "rocm",
        feature = "cubecl-cpu"
    ))]
    {
        cubecl_kernels::try_default_gpu()
    }
    #[cfg(not(any(
        feature = "wgpu",
        feature = "vulkan",
        feature = "metal",
        feature = "cuda",
        feature = "rocm",
        feature = "cubecl-cpu"
    )))]
    {
        None
    }
}

/// Returns the default backend for host-resident models.
///
/// Until persistent device-resident weight handles and KV caches are wired into
/// model sessions, [`CpuSimdBackend`] outperforms per-call GPU H2D/D2H transfers
/// by >10× on typical desktop hardware. Call [`create_backend`] or [`try_default_gpu`]
/// explicitly to target CubeCL GPU runtimes.
pub fn default_backend() -> Arc<dyn ComputeBackend> {
    Arc::new(CpuSimdBackend::new())
}

/// Constructs a specific backend if compiled and available on this host.
pub fn create_backend(kind: BackendKind) -> Result<Arc<dyn ComputeBackend>> {
    match kind {
        BackendKind::CpuSimd => Ok(Arc::new(CpuSimdBackend::new())),
        #[cfg(feature = "wgpu")]
        BackendKind::CubeclWgpu => cubecl_kernels::create_wgpu_backend(),
        #[cfg(feature = "vulkan")]
        BackendKind::CubeclVulkan => cubecl_kernels::create_vulkan_backend(),
        #[cfg(feature = "metal")]
        BackendKind::CubeclMetal => cubecl_kernels::create_metal_backend(),
        #[cfg(feature = "cuda")]
        BackendKind::CubeclCuda => cubecl_kernels::create_cuda_backend(),
        #[cfg(feature = "rocm")]
        BackendKind::CubeclRocm => cubecl_kernels::create_rocm_backend(),
        #[cfg(feature = "cubecl-cpu")]
        BackendKind::CubeclCpu => cubecl_kernels::create_cubecl_cpu_backend(),
        #[allow(unreachable_patterns)]
        other => Err(EngineError::Backend {
            backend: format!("{other:?}"),
            message: "backend feature not enabled in this build".into(),
        }),
    }
}
