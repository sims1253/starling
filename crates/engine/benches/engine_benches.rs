use starling_engine::VadProvider;
use starling_engine::audio::{FrontendConfig, MelFrontend};
#[cfg(any(
    feature = "wgpu",
    feature = "vulkan",
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "cubecl-cpu"
))]
use starling_engine::backend::gpu_session::{
    GpuWeight, argmax_dev_kernel, fixed_plane_size, flash_attention_gqa_dev_kernel,
    launch_flash_attention_dev, launch_linear_dev, rmsnorm_rope_neox_dev_kernel,
};
use starling_engine::backend::{ComputeBackend, CpuSimdBackend, default_backend, try_default_gpu};
use starling_engine::tensor::{Dtype, LinearWeight, TensorData};
use starling_engine::vad::{SileroVad, SileroWeights, VadConfig};
use std::hint::black_box;
use std::time::Instant;

fn bench_median(name: &str, iters: usize, mut f: impl FnMut()) {
    for _ in 0..2 {
        f();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    let med = times[times.len() / 2];
    let min = times[0];
    println!("{name:<46} {med:>8.3} ms (min {min:>7.3}, {iters} iters)");
}

#[cfg(any(
    feature = "wgpu",
    feature = "vulkan",
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "cubecl-cpu"
))]
fn bench_gpu_resident(
    name: &str,
    client: &cubecl::client::Client,
    iters: usize,
    divisor: f64,
    mut launch: impl FnMut(),
) {
    // Warmup includes shader compilation + pipeline caching.
    for _ in 0..3 {
        launch();
    }
    cubecl::future::block_on(client.sync()).expect("gpu sync warmup");

    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        launch();
        cubecl::future::block_on(client.sync()).expect("gpu sync");
        times.push(t0.elapsed().as_secs_f64() * 1000.0 / divisor);
    }
    times.sort_by(f64::total_cmp);
    let med = times[times.len() / 2];
    let min = times[0];
    println!("{name:<46} {med:>8.3} ms (min {min:>7.3}, {iters} iters)");
}

fn main() {
    let cpu = CpuSimdBackend::new();
    let active = default_backend();
    let gpu = try_default_gpu();
    println!("CPU backend:    {}", cpu.device_name());
    println!("Active backend: {}", active.device_name());
    if let Some(ref g) = gpu {
        println!("GPU backend:    {}", g.device_name());
    }
    println!("-----------------------------------------------------------------------");

    // 1. Mel frontend (5s 16kHz non-constant waveform)
    let pcm: Vec<f32> = (0..16_000 * 5)
        .map(|i| (i as f32 * 0.037).sin() * 0.25)
        .collect();
    let mel = MelFrontend::from_config(FrontendConfig::default()).unwrap();
    bench_median("mel (5s @ 16kHz)", 15, || {
        let out = mel.compute(black_box(&pcm));
        black_box(&out.data);
    });

    // 2. Silero VAD (100 windows = 3.2s audio)
    let mut vad = SileroVad::new(SileroWeights::synthetic_for_test(), VadConfig::default());
    let win: Vec<f32> = (0..512).map(|i| (i as f32 * 0.11).sin() * 0.1).collect();
    bench_median("silero_vad (100 windows = 3.2s)", 5, || {
        vad.reset();
        let mut s = 0.0f32;
        for _ in 0..100 {
            s += vad.process_window(black_box(&win)).unwrap();
        }
        black_box(s);
    });

    // 3. Linear projections: F32, BF16, Q8_0, Q4_0 encoder prefill & decoder GEMV
    let wf: Vec<f32> = (0..2304 * 768)
        .map(|i| ((i as f32) * 0.0013).sin() * 0.1)
        .collect();
    let w_enc_f32 =
        LinearWeight::from_f32(2304, 768, wf.clone(), Some(vec![0.0f32; 2304])).unwrap();
    let w_enc_bf16 = LinearWeight::from_tensor(
        &TensorData {
            dtype: Dtype::Bf16,
            shape: vec![2304, 768],
            data: wf
                .iter()
                .flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())
                .collect(),
        },
        Some(vec![0.0f32; 2304]),
    )
    .unwrap();
    let w_enc_q8 = w_enc_f32.quantize_q8_0().unwrap();
    let w_enc_q4 = LinearWeight::from_tensor(
        &TensorData {
            dtype: Dtype::Q4_0,
            shape: vec![2304, 768],
            data: LinearWeight::pack_f32_to_q4_0_gguf_bytes(&wf).unwrap(),
        },
        Some(vec![0.0f32; 2304]),
    )
    .unwrap();

    let x_enc: Vec<f32> = (0..100 * 768).map(|i| (i as f32 * 0.017).cos()).collect();
    let mut y_enc = vec![0.0f32; 100 * 2304];

    bench_median("cpu linear f32 (100x768 -> 2304)", 15, || {
        cpu.linear(black_box(&x_enc), 100, &w_enc_f32, &mut y_enc)
            .unwrap();
        black_box(&y_enc);
    });
    bench_median("cpu linear bf16 (100x768 -> 2304)", 15, || {
        cpu.linear(black_box(&x_enc), 100, &w_enc_bf16, &mut y_enc)
            .unwrap();
        black_box(&y_enc);
    });
    bench_median("cpu linear q8_0 (100x768 -> 2304)", 15, || {
        cpu.linear(black_box(&x_enc), 100, &w_enc_q8, &mut y_enc)
            .unwrap();
        black_box(&y_enc);
    });
    bench_median("cpu linear q4_0 (100x768 -> 2304)", 15, || {
        cpu.linear(black_box(&x_enc), 100, &w_enc_q4, &mut y_enc)
            .unwrap();
        black_box(&y_enc);
    });
    if let Some(ref g) = gpu {
        bench_median("gpu naive H2D+D2H f32 (100x768->2304)", 7, || {
            g.linear(black_box(&x_enc), 100, &w_enc_f32, &mut y_enc)
                .unwrap();
            black_box(&y_enc);
        });
    }

    let lm_f32: Vec<f32> = (0..16384 * 1024)
        .map(|i| ((i as f32) * 0.0007).sin() * 0.05)
        .collect();
    let w_lm_f32 = LinearWeight::from_f32(16384, 1024, lm_f32.clone(), None).unwrap();
    let w_lm_bf16 = LinearWeight::from_tensor(
        &TensorData {
            dtype: Dtype::Bf16,
            shape: vec![16384, 1024],
            data: lm_f32
                .iter()
                .flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())
                .collect(),
        },
        None,
    )
    .unwrap();
    let w_lm_q8 = w_lm_f32.quantize_q8_0().unwrap();
    let x_dec: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.023).sin()).collect();
    let mut y_dec = vec![0.0f32; 16384];
    bench_median("cpu matvec f32 lm_head (1x1024->16384)", 15, || {
        cpu.linear(black_box(&x_dec), 1, &w_lm_f32, &mut y_dec)
            .unwrap();
        black_box(&y_dec);
    });
    bench_median("cpu matvec bf16 lm_head (1x1024->16384)", 15, || {
        cpu.linear(black_box(&x_dec), 1, &w_lm_bf16, &mut y_dec)
            .unwrap();
        black_box(&y_dec);
    });
    bench_median("cpu matvec q8_0 lm_head (1x1024->16384)", 15, || {
        cpu.linear(black_box(&x_dec), 1, &w_lm_q8, &mut y_dec)
            .unwrap();
        black_box(&y_dec);
    });

    // 4. Attention GQA (non-constant inputs!)
    let q: Vec<f32> = (0..128 * 8 * 96)
        .map(|i| ((i as f32) * 0.013).sin())
        .collect();
    let k: Vec<f32> = (0..128 * 8 * 96)
        .map(|i| ((i as f32) * 0.019).cos())
        .collect();
    let v: Vec<f32> = (0..128 * 8 * 96)
        .map(|i| ((i as f32) * 0.029).sin())
        .collect();
    let mut ao = vec![0.0f32; 128 * 8 * 96];
    bench_median("cpu attention (T=128, 8h x 96d)", 25, || {
        cpu.attention_gqa(&q, &k, &v, 128, 128, 8, 8, 96, false, 0, None, &mut ao)
            .unwrap();
        black_box(&ao);
    });

    // 5. RMSNorm & RoPE
    let nw = vec![1.0f32; 768];
    let mut no = vec![0.0f32; 128 * 768];
    bench_median("cpu rmsnorm (128x768)", 100, || {
        cpu.rms_norm(&q, 128, 768, &nw, 1e-5, &mut no).unwrap();
        black_box(&no);
    });
    let mut rq = q.clone();
    bench_median("cpu rope_neox (128x8x96)", 50, || {
        cpu.rope_neox(&mut rq, 128, 8, 96, 0, 10_000.0).unwrap();
        black_box(&rq);
    });

    // 6. Device-resident GPU kernels (single sync after each kernel, NO per-call H2D/D2H!)
    #[cfg(any(
        feature = "wgpu",
        feature = "vulkan",
        feature = "metal",
        feature = "cuda",
        feature = "rocm",
        feature = "cubecl-cpu"
    ))]
    if let Some(ref g) = gpu {
        if let Some(client) = g.cubecl_client() {
            println!("-----------------------------------------------------------------------");
            println!(
                "Device-resident GPU kernels (weights pre-uploaded, synced per op, plane={:?}):",
                fixed_plane_size(client)
            );
            let zero_bias =
                client.create_from_slice(cubecl::prelude::CubeElement::as_bytes(&[0.0f32]));
            let gw_f32 = GpuWeight::upload(client, &w_enc_f32).unwrap();
            let gw_bf16 = GpuWeight::upload(client, &w_enc_bf16).unwrap();
            let gw_q8 = GpuWeight::upload(client, &w_enc_q8).unwrap();
            let x_h = client.create_from_slice(cubecl::prelude::CubeElement::as_bytes(&x_enc));
            let y_h = client.empty(100 * 2304 * 4);

            bench_gpu_resident(
                "gpu res gemm_f32_reg64 (100x768->2304)",
                client,
                25,
                1.0,
                || {
                    launch_linear_dev(client, &x_h, 100, &gw_f32, &y_h, &zero_bias, false, 1.0);
                },
            );
            bench_gpu_resident(
                "gpu res gemm_bf16_reg64 (100x768->2304)",
                client,
                25,
                1.0,
                || {
                    launch_linear_dev(client, &x_h, 100, &gw_bf16, &y_h, &zero_bias, false, 1.0);
                },
            );
            bench_gpu_resident(
                "gpu res gemm_q8_0_reg64 (100x768->2304)",
                client,
                25,
                1.0,
                || {
                    launch_linear_dev(client, &x_h, 100, &gw_q8, &y_h, &zero_bias, false, 1.0);
                },
            );

            // Pipelined 24x launch amortized latency (simulates encoder stream without sync between ops)
            bench_gpu_resident(
                "gpu res 24x gemm_bf16 stream (avg/op)",
                client,
                10,
                24.0,
                || {
                    for _ in 0..24 {
                        launch_linear_dev(
                            client, &x_h, 100, &gw_bf16, &y_h, &zero_bias, false, 1.0,
                        );
                    }
                },
            );

            // Resident GEMV (lm_head 1x1024 -> 16384)
            let glm_f32 = GpuWeight::upload(client, &w_lm_f32).unwrap();
            let glm_bf16 = GpuWeight::upload(client, &w_lm_bf16).unwrap();
            let glm_q8 = GpuWeight::upload(client, &w_lm_q8).unwrap();
            let xd_h = client.create_from_slice(cubecl::prelude::CubeElement::as_bytes(&x_dec));
            let yd_h = client.empty(16384 * 4);
            let id_h = client.empty(4);
            bench_gpu_resident(
                "gpu res gemv_f32 lm_head (1x1024->16384)",
                client,
                25,
                1.0,
                || {
                    launch_linear_dev(client, &xd_h, 1, &glm_f32, &yd_h, &zero_bias, false, 1.0);
                },
            );
            bench_gpu_resident(
                "gpu res gemv_bf16 lm_head (1x1024->16384)",
                client,
                25,
                1.0,
                || {
                    launch_linear_dev(client, &xd_h, 1, &glm_bf16, &yd_h, &zero_bias, false, 1.0);
                },
            );
            bench_gpu_resident(
                "gpu res gemv_q8_0 lm_head (1x1024->16384)",
                client,
                25,
                1.0,
                || {
                    launch_linear_dev(client, &xd_h, 1, &glm_q8, &yd_h, &zero_bias, false, 1.0);
                },
            );
            bench_gpu_resident("gpu res argmax (16384)", client, 25, 1.0, || unsafe {
                argmax_dev_kernel::launch_unchecked(
                    client,
                    cubecl::prelude::CubeCount::Static(1, 1, 1),
                    cubecl::prelude::CubeDim::new_1d(256),
                    cubecl::prelude::BufferArg::from_raw_parts(yd_h.clone(), 16384),
                    cubecl::prelude::BufferArg::from_raw_parts(id_h.clone(), 1),
                    16384u32,
                    128u32,
                    256usize,
                );
            });

            // Resident FlashAttention & fused QK-RMSNorm+RoPE
            let q_h = client.create_from_slice(cubecl::prelude::CubeElement::as_bytes(&q));
            let k_h = client.create_from_slice(cubecl::prelude::CubeElement::as_bytes(&k));
            let v_h = client.create_from_slice(cubecl::prelude::CubeElement::as_bytes(&v));
            let ao_h = client.empty(128 * 8 * 96 * 4);
            let qn_h =
                client.create_from_slice(cubecl::prelude::CubeElement::as_bytes(&vec![1.0f32; 96]));
            bench_gpu_resident(
                "gpu res flash_attn_smem (T=128, 8h x 96d)",
                client,
                25,
                1.0,
                || unsafe {
                    flash_attention_gqa_dev_kernel::launch_unchecked(
                        client,
                        cubecl::prelude::CubeCount::Static(128 * 8, 1, 1),
                        cubecl::prelude::CubeDim::new_1d(64),
                        cubecl::prelude::BufferArg::from_raw_parts(q_h.clone(), 128 * 8 * 96),
                        cubecl::prelude::BufferArg::from_raw_parts(k_h.clone(), 128 * 8 * 96),
                        cubecl::prelude::BufferArg::from_raw_parts(v_h.clone(), 128 * 8 * 96),
                        cubecl::prelude::BufferArg::from_raw_parts(ao_h.clone(), 128 * 8 * 96),
                        128u32,
                        128u32,
                        8u32,
                        8u32,
                        96u32,
                        0u32,
                        0u32,
                        128u32,
                        1.0f32 / (96.0f32).sqrt(),
                        32u32,
                        64usize,
                    );
                },
            );
            bench_gpu_resident(
                "gpu res flash_attn_plane (T=128, 8h x 96d)",
                client,
                25,
                1.0,
                || {
                    launch_flash_attention_dev(
                        client,
                        &q_h,
                        &k_h,
                        &v_h,
                        &ao_h,
                        128,
                        128,
                        8,
                        8,
                        96,
                        false,
                        0,
                        128,
                        1.0f32 / (96.0f32).sqrt(),
                    );
                },
            );
            bench_gpu_resident(
                "gpu res rmsnorm+rope (128x8x96)",
                client,
                25,
                1.0,
                || unsafe {
                    rmsnorm_rope_neox_dev_kernel::launch_unchecked(
                        client,
                        cubecl::prelude::CubeCount::Static(128 * 8, 1, 1),
                        cubecl::prelude::CubeDim::new_1d(64),
                        cubecl::prelude::BufferArg::from_raw_parts(q_h.clone(), 128 * 8 * 96),
                        cubecl::prelude::BufferArg::from_raw_parts(qn_h.clone(), 96),
                        128u32,
                        8u32,
                        96u32,
                        0u32,
                        1e-5f32,
                        10_000.0f32,
                        32u32,
                        64usize,
                    );
                },
            );
        }
    }
}
