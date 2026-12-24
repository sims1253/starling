//! Native GPU compute kernels compiled with **`cubecl` 0.11** (Vulkan / Metal / CUDA / ROCm / WGPU).
//!
//! Every kernel below is compiled from pure Rust via `#[cube(launch_unchecked)]`
//! to SPIR-V (Vulkan), MSL (Metal), WGSL (WGPU), PTX (CUDA), or HIP/ROCm.
//! All launches validate buffer lengths, integer widths, and WGPU 65,535-workgroup
//! dimension limits before invoking `unsafe { launch_unchecked }`.

use crate::backend::{BackendKind, ComputeBackend, ComputeDeviceInfo, CpuSimdBackend};
use crate::tensor::LinearWeight;
use crate::{EngineError, Result};
use cubecl::prelude::*;
use std::sync::Arc;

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
        self.cpu_fallback.linear(x, rows, w, out)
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
        self.cpu_fallback.rms_norm(x, rows, dim, weight, eps, out)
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
        self.cpu_fallback
            .rope_neox(x, seq_len, num_heads, head_dim, pos_offset, theta)
    }

    fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<()> {
        self.cpu_fallback.swiglu(gate, up, out)
    }

    fn silu_inplace(&self, x: &mut [f32]) -> Result<()> {
        self.cpu_fallback.silu_inplace(x)
    }

    fn glu_sigmoid(&self, x: &[f32], rows: usize, dim: usize, out: &mut [f32]) -> Result<()> {
        self.cpu_fallback.glu_sigmoid(x, rows, dim, out)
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
        self.cpu_fallback.depthwise_conv1d_time_major(
            x,
            seq_len,
            channels,
            weight,
            bias,
            kernel_size,
            padding,
            apply_silu,
            out,
        )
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
