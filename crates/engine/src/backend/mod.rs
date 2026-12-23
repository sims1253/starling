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
#[cfg(any(
    feature = "wgpu",
    feature = "vulkan",
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "cubecl-cpu"
))]
pub mod gpu_cmma_gemm;
#[cfg(any(
    feature = "wgpu",
    feature = "vulkan",
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "cubecl-cpu"
))]
pub mod gpu_fast_gemm;
#[cfg(any(
    feature = "wgpu",
    feature = "vulkan",
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "cubecl-cpu"
))]
pub mod gpu_session;
#[cfg(any(
    feature = "wgpu",
    feature = "vulkan",
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "cubecl-cpu"
))]
pub mod gpu_wt_kernels;
pub mod weight_cache;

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

/// Description of one selectable compute device on this host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeDeviceInfo {
    /// Stable selector string accepted by [`create_backend_for_device`], e.g.
    /// `"cpu-simd"`, `"cubecl-wgpu:discrete:0"`, `"cubecl-wgpu:integrated:0"`,
    /// or `"cubecl-cuda:0"`.
    pub id: String,
    /// Human-readable device label (e.g. `"NVIDIA GeForce RTX 4080"` or `"CPU (AVX2)"`).
    pub label: String,
    /// Concrete backend runtime serving this device.
    pub backend: BackendKind,
    /// Device category (`"cpu"`, `"discrete_gpu"`, `"integrated_gpu"`, `"virtual_gpu"`, `"gpu"`).
    pub kind: String,
}

/// User-facing execution backend selection policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendPreference {
    /// Automatically prefer a device-resident CubeCL GPU backend when available,
    /// falling back seamlessly to [`CpuSimdBackend`] on CPU-only hosts or builds
    /// compiled without GPU features.
    #[default]
    Auto,
    /// Force the pure-Rust SIMD CPU backend (`pulp` + `faer`).
    Cpu,
    /// Force a CubeCL GPU backend (probing CUDA -> ROCm -> Metal -> Vulkan -> WGPU),
    /// returning an error if no compatible GPU adapter is available.
    Gpu,
    /// Force a specific backend runtime.
    Specific(BackendKind),
}

/// Precision/quantization policy for device-resident GPU weight uploads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuQuantPolicy {
    /// Hybrid policy (default): native `FP16` packed compute for the compute-bound
    /// encoder + packed `Q8_0` weights for the memory-bandwidth-bound decoder.
    #[default]
    HybridF16EncQ8Dec,
    /// Native `FP16` (with automatic `BF16` fallback) for both encoder and decoder.
    F16,
    /// Keep `BF16` weights on GPU (widest dynamic range; skips `FP16` conversion).
    Bf16,
    /// Quantize both encoder and decoder `BF16` weights to packed `Q8_0` for minimum
    /// VRAM footprint (recommended for memory-constrained 2B deployments).
    AllQ8_0,
    /// Hybrid 4-bit decoder policy: native `FP16` (or checkpoint-native `Q4_0`/`Q8_0`)
    /// `W^T` weights for the compute-bound encoder + packed 4-bit `Q4_0` weights for
    /// the memory-bandwidth-bound decoder (~1.8x lower decoder DRAM traffic vs `Q8_0`).
    HybridF16EncQ4Dec,
}

impl GpuQuantPolicy {
    /// Parses a user config / CLI / env value such as `"hybrid"`, `"hybrid-q4"`, `"f16"`,
    /// `"bf16"`, or `"q8_0"`.
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "hybrid" | "f16-q8" => Ok(Self::HybridF16EncQ8Dec),
            "hybrid-q4" | "f16-q4" | "q4-dec" | "q4" | "q4_0" => Ok(Self::HybridF16EncQ4Dec),
            "f16" | "fp16" => Ok(Self::F16),
            "bf16" | "no-f16" => Ok(Self::Bf16),
            "q8" | "q8_0" | "all-q8" | "int8" => Ok(Self::AllQ8_0),
            other => Err(EngineError::InvalidInput(format!(
                "unknown GPU quantization policy {other:?} (expected hybrid|hybrid-q4|f16|bf16|q8_0)"
            ))),
        }
    }

    /// Reads `STARLING_GPU_QUANT` (falling back to legacy `STARLING_GPU_ALL_Q8`,
    /// `STARLING_GPU_Q8`, or `STARLING_GPU_NO_F16`) if set, else [`Self::default`].
    pub fn from_env() -> Result<Self> {
        let is_truthy = |name: &str| {
            std::env::var(name)
                .map(|v| {
                    !matches!(
                        v.trim().to_ascii_lowercase().as_str(),
                        "" | "0" | "false" | "no"
                    )
                })
                .unwrap_or(false)
        };
        if let Ok(v) = std::env::var("STARLING_GPU_QUANT") {
            return Self::parse(&v);
        }
        if is_truthy("STARLING_GPU_ALL_Q8") {
            return Ok(Self::AllQ8_0);
        }
        if is_truthy("STARLING_GPU_NO_F16") {
            return Ok(Self::Bf16);
        }
        if is_truthy("STARLING_GPU_Q8") {
            return Ok(Self::HybridF16EncQ8Dec);
        }
        Ok(Self::default())
    }
}

impl BackendPreference {
    /// Parses a user config / CLI / env value such as `"auto"`, `"cpu"`, `"gpu"`,
    /// `"wgpu"`, `"vulkan"`, `"metal"`, `"cuda"`, or `"rocm"`.
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "cpu" | "cpu-simd" | "simd" => Ok(Self::Cpu),
            "gpu" | "cubecl" => Ok(Self::Gpu),
            "wgpu" => Ok(Self::Specific(BackendKind::CubeclWgpu)),
            "vulkan" => Ok(Self::Specific(BackendKind::CubeclVulkan)),
            "metal" => Ok(Self::Specific(BackendKind::CubeclMetal)),
            "cuda" => Ok(Self::Specific(BackendKind::CubeclCuda)),
            "rocm" | "hip" => Ok(Self::Specific(BackendKind::CubeclRocm)),
            "cubecl-cpu" => Ok(Self::Specific(BackendKind::CubeclCpu)),
            other => Err(EngineError::InvalidInput(format!(
                "unknown backend preference {other:?} (expected auto|cpu|gpu|wgpu|vulkan|metal|cuda|rocm|cubecl-cpu)"
            ))),
        }
    }

    /// Reads `STARLING_BACKEND` from the environment if set, else [`Self::Auto`].
    pub fn from_env() -> Result<Self> {
        match std::env::var("STARLING_BACKEND") {
            Ok(v) => Self::parse(&v),
            Err(_) => Ok(Self::Auto),
        }
    }
}

/// Resolves a [`BackendPreference`] into a concrete [`ComputeBackend`].
pub fn resolve_backend(pref: BackendPreference) -> Result<Arc<dyn ComputeBackend>> {
    match pref {
        BackendPreference::Auto => Ok(default_backend()),
        BackendPreference::Cpu => Ok(Arc::new(CpuSimdBackend::new())),
        BackendPreference::Gpu => try_default_gpu().ok_or_else(|| EngineError::Backend {
            backend: "gpu".into(),
            message: "no compatible CubeCL GPU runtime/adapter available".into(),
        }),
        BackendPreference::Specific(kind) => create_backend(kind),
    }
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

    /// Returns the underlying CubeCL client when backed by a CubeCL runtime.
    #[cfg(any(
        feature = "wgpu",
        feature = "vulkan",
        feature = "metal",
        feature = "cuda",
        feature = "rocm",
        feature = "cubecl-cpu"
    ))]
    fn cubecl_client(&self) -> Option<&cubecl::client::Client> {
        None
    }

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

/// Returns the default backend, preferring a device-resident CubeCL GPU runtime
/// when compiled in and available on this host, else falling back to [`CpuSimdBackend`].
pub fn default_backend() -> Arc<dyn ComputeBackend> {
    try_default_gpu().unwrap_or_else(|| Arc::new(CpuSimdBackend::new()))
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

/// Returns the pure-Rust SIMD CPU device entry (always available).
pub fn cpu_device_info() -> ComputeDeviceInfo {
    let cpu = CpuSimdBackend::new();
    let raw = cpu.device_name();
    let detail = raw
        .strip_prefix("cpu-simd ")
        .map(|s| s.trim_matches(|c| c == '(' || c == ')'))
        .filter(|s| !s.is_empty());
    let label = match detail {
        Some(arch) => format!("CPU ({arch})"),
        None => "CPU (SIMD)".to_string(),
    };
    ComputeDeviceInfo {
        id: "cpu-simd".to_string(),
        label,
        backend: BackendKind::CpuSimd,
        kind: "cpu".to_string(),
    }
}

/// Enumerates all hardware GPU devices exposed by the linked CubeCL runtimes
/// (excluding software rasterizers). Always safe to call; driver panics are
/// caught and ignored per adapter.
pub fn enumerate_gpu_devices() -> Vec<ComputeDeviceInfo> {
    #[cfg(any(
        feature = "wgpu",
        feature = "vulkan",
        feature = "metal",
        feature = "cuda",
        feature = "rocm",
        feature = "cubecl-cpu"
    ))]
    {
        cubecl_kernels::enumerate_gpu_devices()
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
        Vec::new()
    }
}

/// Enumerates all selectable compute devices on this host: discovered GPUs
/// followed by the always-available pure-Rust SIMD CPU backend.
pub fn enumerate_devices() -> Vec<ComputeDeviceInfo> {
    let mut devices = enumerate_gpu_devices();
    devices.push(cpu_device_info());
    devices
}

/// Constructs a compute backend from a device selector string returned by
/// [`enumerate_devices`] or a bare backend name (`"cpu-simd"`, `"cubecl-wgpu"`,
/// `"cubecl-wgpu:discrete:0"`, `"cubecl-wgpu:integrated:0"`, `"cubecl-cuda:0"`, etc.).
pub fn create_backend_for_device(selector: &str) -> Result<Arc<dyn ComputeBackend>> {
    let norm = selector.trim().to_ascii_lowercase().replace('_', "-");
    match norm.as_str() {
        "cpu" | "cpu-simd" | "simd" => return Ok(Arc::new(CpuSimdBackend::new())),
        "cubecl-wgpu" | "wgpu" => return create_backend(BackendKind::CubeclWgpu),
        "cubecl-vulkan" | "vulkan" => return create_backend(BackendKind::CubeclVulkan),
        "cubecl-metal" | "metal" => return create_backend(BackendKind::CubeclMetal),
        "cubecl-cuda" | "cuda" => return create_backend(BackendKind::CubeclCuda),
        "cubecl-rocm" | "rocm" | "hip" => return create_backend(BackendKind::CubeclRocm),
        "cubecl-cpu" => return create_backend(BackendKind::CubeclCpu),
        _ => {}
    }

    #[cfg(any(
        feature = "wgpu",
        feature = "vulkan",
        feature = "metal",
        feature = "cuda",
        feature = "rocm",
        feature = "cubecl-cpu"
    ))]
    {
        cubecl_kernels::create_backend_for_device(&norm)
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
        Err(EngineError::Backend {
            backend: norm,
            message: "no GPU backend feature enabled in this build".into(),
        })
    }
}
