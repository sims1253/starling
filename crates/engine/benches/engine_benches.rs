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
use starling_engine::backend::gpu_fast_gemm::{
    gemm_bf16_vec4_32x64_kernel, gemm_bf16_vec4_64x64_kernel, gemm_bf16_vec4_64x128_kernel,
    gemm_f16_f32acc_64x128_kernel, gemm_f16_tileacc_32x64_kernel, gemm_f16_tileacc_64x128_kernel,
    gemv_bf16_vec4_plane_kernel, gemv_q8_0_vec4_plane_kernel, gemv_q8_0_vec4_swiglu_plane_kernel,
    supports_f16, supports_vec4_u32,
};
#[cfg(any(
    feature = "wgpu",
    feature = "vulkan",
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "cubecl-cpu"
))]
use starling_engine::backend::gpu_session::{
    GpuWeight, GpuWeightKind, argmax_dev_kernel, fixed_plane_size, flash_attention_gqa_dev_kernel,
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
            let gw_f32 = GpuWeight::upload_with_policy(
                client,
                &w_enc_f32,
                starling_engine::GpuQuantPolicy::Bf16,
                false,
            )
            .unwrap();
            let gw_bf16 = GpuWeight::upload_with_policy(
                client,
                &w_enc_bf16,
                starling_engine::GpuQuantPolicy::Bf16,
                false,
            )
            .unwrap();
            let gw_q8 = GpuWeight::upload_with_policy(
                client,
                &w_enc_q8,
                starling_engine::GpuQuantPolicy::AllQ8_0,
                false,
            )
            .unwrap();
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
            let glm_f32 = GpuWeight::upload_with_policy(
                client,
                &w_lm_f32,
                starling_engine::GpuQuantPolicy::Bf16,
                false,
            )
            .unwrap();
            let glm_bf16 = GpuWeight::upload_with_policy(
                client,
                &w_lm_bf16,
                starling_engine::GpuQuantPolicy::Bf16,
                false,
            )
            .unwrap();
            let glm_q8 = GpuWeight::upload_with_policy(
                client,
                &w_lm_q8,
                starling_engine::GpuQuantPolicy::AllQ8_0,
                false,
            )
            .unwrap();
            let xd_h = client.create_from_slice(cubecl::prelude::CubeElement::as_bytes(&x_dec));
            let yd_h = client.empty(16384 * 4);
            let id_h = client.empty(4);
            let val_h = client.empty(4);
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
                    cubecl::prelude::BufferArg::from_raw_parts(val_h.clone(), 1),
                    16384u32,
                    128u32,
                    f32::NEG_INFINITY,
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

            // Fast vectorized & FP16 GEMM/GEMV sweep
            let has_f16 = supports_f16(client);
            let has_v4 = supports_vec4_u32(client);
            let ps = fixed_plane_size(client);
            println!("-----------------------------------------------------------------------");
            println!("Vectorized / FP16 sweep (f16={has_f16}, vec4_u32={has_v4}, plane={ps:?}):");
            let GpuWeightKind::PackedBf16(ref w_bf16_h) = gw_bf16.kind else {
                panic!("expected packed bf16");
            };
            let g32 =
                cubecl::prelude::CubeCount::Static(2304u32.div_ceil(64), 100u32.div_ceil(32), 1);
            let g64 =
                cubecl::prelude::CubeCount::Static(2304u32.div_ceil(64), 100u32.div_ceil(64), 1);
            let g128 =
                cubecl::prelude::CubeCount::Static(2304u32.div_ceil(128), 100u32.div_ceil(64), 1);
            bench_gpu_resident(
                "bf16 vec4 32x64 (stream 24x)",
                client,
                10,
                24.0,
                || unsafe {
                    for _ in 0..24 {
                        gemm_bf16_vec4_32x64_kernel::launch_unchecked(
                            client,
                            g32.clone(),
                            cubecl::prelude::CubeDim::new_1d(128),
                            cubecl::prelude::BufferArg::from_raw_parts(x_h.clone(), 100 * 768),
                            cubecl::prelude::BufferArg::from_raw_parts(
                                w_bf16_h.clone(),
                                2304 * 768 / 2,
                            ),
                            cubecl::prelude::BufferArg::from_raw_parts(zero_bias.clone(), 1),
                            cubecl::prelude::BufferArg::from_raw_parts(y_h.clone(), 100 * 2304),
                            100u32,
                            768u32,
                            2304u32,
                            0u32,
                            0u32,
                            1.0f32,
                        );
                    }
                },
            );
            bench_gpu_resident(
                "bf16 vec4 64x64 (stream 24x)",
                client,
                10,
                24.0,
                || unsafe {
                    for _ in 0..24 {
                        gemm_bf16_vec4_64x64_kernel::launch_unchecked(
                            client,
                            g64.clone(),
                            cubecl::prelude::CubeDim::new_1d(256),
                            cubecl::prelude::BufferArg::from_raw_parts(x_h.clone(), 100 * 768),
                            cubecl::prelude::BufferArg::from_raw_parts(
                                w_bf16_h.clone(),
                                2304 * 768 / 2,
                            ),
                            cubecl::prelude::BufferArg::from_raw_parts(zero_bias.clone(), 1),
                            cubecl::prelude::BufferArg::from_raw_parts(y_h.clone(), 100 * 2304),
                            100u32,
                            768u32,
                            2304u32,
                            0u32,
                            0u32,
                            1.0f32,
                        );
                    }
                },
            );
            bench_gpu_resident(
                "bf16 vec4 64x128 (stream 24x)",
                client,
                10,
                24.0,
                || unsafe {
                    for _ in 0..24 {
                        gemm_bf16_vec4_64x128_kernel::launch_unchecked(
                            client,
                            g128.clone(),
                            cubecl::prelude::CubeDim::new_1d(256),
                            cubecl::prelude::BufferArg::from_raw_parts(x_h.clone(), 100 * 768),
                            cubecl::prelude::BufferArg::from_raw_parts(
                                w_bf16_h.clone(),
                                2304 * 768 / 2,
                            ),
                            cubecl::prelude::BufferArg::from_raw_parts(zero_bias.clone(), 1),
                            cubecl::prelude::BufferArg::from_raw_parts(y_h.clone(), 100 * 2304),
                            100u32,
                            768u32,
                            2304u32,
                            0u32,
                            0u32,
                            1.0f32,
                        );
                    }
                },
            );
            if has_f16 {
                bench_gpu_resident(
                    "f16 f32acc 64x128 (stream 24x)",
                    client,
                    10,
                    24.0,
                    || unsafe {
                        for _ in 0..24 {
                            gemm_f16_f32acc_64x128_kernel::launch_unchecked(
                                client,
                                g128.clone(),
                                cubecl::prelude::CubeDim::new_1d(256),
                                cubecl::prelude::BufferArg::from_raw_parts(x_h.clone(), 100 * 768),
                                cubecl::prelude::BufferArg::from_raw_parts(
                                    w_bf16_h.clone(),
                                    2304 * 768 / 2,
                                ),
                                cubecl::prelude::BufferArg::from_raw_parts(zero_bias.clone(), 1),
                                cubecl::prelude::BufferArg::from_raw_parts(y_h.clone(), 100 * 2304),
                                100u32,
                                768u32,
                                2304u32,
                                0u32,
                                0u32,
                                1.0f32,
                            );
                        }
                    },
                );
                bench_gpu_resident(
                    "f16 tileacc 64x128 (stream 24x)",
                    client,
                    10,
                    24.0,
                    || unsafe {
                        for _ in 0..24 {
                            gemm_f16_tileacc_64x128_kernel::launch_unchecked(
                                client,
                                g128.clone(),
                                cubecl::prelude::CubeDim::new_1d(256),
                                cubecl::prelude::BufferArg::from_raw_parts(x_h.clone(), 100 * 768),
                                cubecl::prelude::BufferArg::from_raw_parts(
                                    w_bf16_h.clone(),
                                    2304 * 768 / 2,
                                ),
                                cubecl::prelude::BufferArg::from_raw_parts(zero_bias.clone(), 1),
                                cubecl::prelude::BufferArg::from_raw_parts(y_h.clone(), 100 * 2304),
                                100u32,
                                768u32,
                                2304u32,
                                0u32,
                                0u32,
                                1.0f32,
                            );
                        }
                    },
                );
                bench_gpu_resident(
                    "f16 tileacc 32x64 (stream 24x)",
                    client,
                    10,
                    24.0,
                    || unsafe {
                        for _ in 0..24 {
                            gemm_f16_tileacc_32x64_kernel::launch_unchecked(
                                client,
                                g32.clone(),
                                cubecl::prelude::CubeDim::new_1d(128),
                                cubecl::prelude::BufferArg::from_raw_parts(x_h.clone(), 100 * 768),
                                cubecl::prelude::BufferArg::from_raw_parts(
                                    w_bf16_h.clone(),
                                    2304 * 768 / 2,
                                ),
                                cubecl::prelude::BufferArg::from_raw_parts(zero_bias.clone(), 1),
                                cubecl::prelude::BufferArg::from_raw_parts(y_h.clone(), 100 * 2304),
                                100u32,
                                768u32,
                                2304u32,
                                0u32,
                                0u32,
                                1.0f32,
                            );
                        }
                    },
                );
            }
            if let (Some(p), true) = (ps, has_v4) {
                let GpuWeightKind::PackedBf16(ref lm_bf16_h) = glm_bf16.kind else {
                    panic!("expected packed bf16");
                };
                let GpuWeightKind::PackedQ8_0 {
                    scales: ref lm_sc,
                    qs_u32: ref lm_qs,
                } = glm_q8.kind
                else {
                    panic!("expected packed q8");
                };
                let vcnt = cubecl::prelude::CubeCount::Static(16384u32.div_ceil(4), 1, 1);
                let vdim = cubecl::prelude::CubeDim::new_2d(p, 4);
                bench_gpu_resident(
                    "gemv bf16 vec4 lm_head (1x1024->16384)",
                    client,
                    25,
                    1.0,
                    || unsafe {
                        gemv_bf16_vec4_plane_kernel::launch_unchecked(
                            client,
                            vcnt.clone(),
                            vdim,
                            cubecl::prelude::BufferArg::from_raw_parts(xd_h.clone(), 1024 / 4),
                            cubecl::prelude::BufferArg::from_raw_parts(
                                lm_bf16_h.clone(),
                                16384 * 1024 / 8,
                            ),
                            cubecl::prelude::BufferArg::from_raw_parts(zero_bias.clone(), 1),
                            cubecl::prelude::BufferArg::from_raw_parts(yd_h.clone(), 16384),
                            1024u32,
                            16384u32,
                            0u32,
                            0u32,
                            p,
                        );
                    },
                );
                bench_gpu_resident(
                    "gemv q8_0 vec4 lm_head (1x1024->16384)",
                    client,
                    25,
                    1.0,
                    || unsafe {
                        gemv_q8_0_vec4_plane_kernel::launch_unchecked(
                            client,
                            vcnt.clone(),
                            vdim,
                            cubecl::prelude::BufferArg::from_raw_parts(xd_h.clone(), 1024 / 4),
                            cubecl::prelude::BufferArg::from_raw_parts(lm_sc.clone(), 16384 * 32),
                            cubecl::prelude::BufferArg::from_raw_parts(
                                lm_qs.clone(),
                                16384 * 1024 / 16,
                            ),
                            cubecl::prelude::BufferArg::from_raw_parts(zero_bias.clone(), 1),
                            cubecl::prelude::BufferArg::from_raw_parts(yd_h.clone(), 16384),
                            1024u32,
                            16384u32,
                            0u32,
                            0u32,
                            p,
                        );
                    },
                );
                // Batched 16x lm_head throughput (single sync) to separate kernel speed from sync overhead.
                bench_gpu_resident(
                    "gemv q8_0 16x lm_head stream (avg/op)",
                    client,
                    10,
                    16.0,
                    || unsafe {
                        for _ in 0..16 {
                            gemv_q8_0_vec4_plane_kernel::launch_unchecked(
                                client,
                                vcnt.clone(),
                                vdim,
                                cubecl::prelude::BufferArg::from_raw_parts(xd_h.clone(), 1024 / 4),
                                cubecl::prelude::BufferArg::from_raw_parts(
                                    lm_sc.clone(),
                                    16384 * 32,
                                ),
                                cubecl::prelude::BufferArg::from_raw_parts(
                                    lm_qs.clone(),
                                    16384 * 1024 / 16,
                                ),
                                cubecl::prelude::BufferArg::from_raw_parts(zero_bias.clone(), 1),
                                cubecl::prelude::BufferArg::from_raw_parts(yd_h.clone(), 16384),
                                1024u32,
                                16384u32,
                                0u32,
                                0u32,
                                p,
                            );
                        }
                    },
                );
                // Distinct gate/up Q8_0 matrices for honest FFN SwiGLU bandwidth comparison.
                let ffn_gate_f32: Vec<f32> = (0..3072 * 1024)
                    .map(|i| ((i as f32) * 0.0011).sin() * 0.05)
                    .collect();
                let ffn_up_f32: Vec<f32> = (0..3072 * 1024)
                    .map(|i| ((i as f32) * 0.0017 + 0.3).cos() * 0.05)
                    .collect();
                let w_fg = LinearWeight::from_f32(3072, 1024, ffn_gate_f32, None)
                    .unwrap()
                    .quantize_q8_0()
                    .unwrap();
                let w_fu = LinearWeight::from_f32(3072, 1024, ffn_up_f32, None)
                    .unwrap()
                    .quantize_q8_0()
                    .unwrap();
                let g_fg = GpuWeight::upload_with_policy(
                    client,
                    &w_fg,
                    starling_engine::GpuQuantPolicy::AllQ8_0,
                    true,
                )
                .unwrap();
                let g_fu = GpuWeight::upload_with_policy(
                    client,
                    &w_fu,
                    starling_engine::GpuQuantPolicy::AllQ8_0,
                    true,
                )
                .unwrap();
                let fg_out_h = client.empty(3072 * 4);
                let fu_out_h = client.empty(3072 * 4);
                let ffn_out_h = client.empty(3072 * 4);
                bench_gpu_resident(
                    "gemv q8_0 unfused gate+up+swiglu (1x1024->3072)",
                    client,
                    25,
                    1.0,
                    || {
                        launch_linear_dev(
                            client, &xd_h, 1, &g_fg, &fg_out_h, &zero_bias, false, 1.0,
                        );
                        launch_linear_dev(
                            client, &xd_h, 1, &g_fu, &fu_out_h, &zero_bias, false, 1.0,
                        );
                        unsafe {
                            starling_engine::backend::cubecl_kernels::swiglu_kernel::launch_unchecked(
                                client,
                                cubecl::calculate_cube_count_elemwise(
                                    client,
                                    3072,
                                    cubecl::prelude::CubeDim::new_1d(256),
                                ),
                                cubecl::prelude::CubeDim::new_1d(256),
                                cubecl::prelude::BufferArg::from_raw_parts(fg_out_h.clone(), 3072),
                                cubecl::prelude::BufferArg::from_raw_parts(fu_out_h.clone(), 3072),
                                cubecl::prelude::BufferArg::from_raw_parts(ffn_out_h.clone(), 3072),
                                3072u32,
                            );
                        }
                    },
                );
                if client.properties().hardware.max_bindings >= 8 {
                    let (
                        GpuWeightKind::PackedQ8_0 {
                            scales: fg_sc,
                            qs_u32: fg_qs,
                        },
                        GpuWeightKind::PackedQ8_0 {
                            scales: fu_sc,
                            qs_u32: fu_qs,
                        },
                    ) = (&g_fg.kind, &g_fu.kind)
                    else {
                        panic!("expected packed q8_0");
                    };
                    let ffn_cnt = cubecl::prelude::CubeCount::Static(3072u32.div_ceil(4), 1, 1);
                    bench_gpu_resident(
                        "gemv q8_0 fused swiglu ffn (1x1024->3072)",
                        client,
                        25,
                        1.0,
                        || unsafe {
                            gemv_q8_0_vec4_swiglu_plane_kernel::launch_unchecked(
                                client,
                                ffn_cnt.clone(),
                                vdim,
                                cubecl::prelude::BufferArg::from_raw_parts(xd_h.clone(), 1024 / 4),
                                cubecl::prelude::BufferArg::from_raw_parts(
                                    fg_sc.clone(),
                                    3072 * 32,
                                ),
                                cubecl::prelude::BufferArg::from_raw_parts(
                                    fg_qs.clone(),
                                    3072 * 1024 / 16,
                                ),
                                cubecl::prelude::BufferArg::from_raw_parts(zero_bias.clone(), 1),
                                cubecl::prelude::BufferArg::from_raw_parts(
                                    fu_sc.clone(),
                                    3072 * 32,
                                ),
                                cubecl::prelude::BufferArg::from_raw_parts(
                                    fu_qs.clone(),
                                    3072 * 1024 / 16,
                                ),
                                cubecl::prelude::BufferArg::from_raw_parts(zero_bias.clone(), 1),
                                cubecl::prelude::BufferArg::from_raw_parts(ffn_out_h.clone(), 3072),
                                1024u32,
                                3072u32,
                                0u32,
                                p,
                            );
                        },
                    );
                }
                // Initialized non-constant decoder self-attention & cross-attention decode benches.
                let qd_data: Vec<f32> = (0..8 * 128)
                    .map(|i| ((i as f32) * 0.017).sin() * 0.5)
                    .collect();
                let kd_data: Vec<f32> = (0..128 * 8 * 128)
                    .map(|i| ((i as f32) * 0.013).cos() * 0.5)
                    .collect();
                let vd_data: Vec<f32> = (0..128 * 8 * 128)
                    .map(|i| ((i as f32) * 0.023).sin() * 0.5)
                    .collect();
                let qd_h =
                    client.create_from_slice(cubecl::prelude::CubeElement::as_bytes(&qd_data));
                let kd_h =
                    client.create_from_slice(cubecl::prelude::CubeElement::as_bytes(&kd_data));
                let vd_h =
                    client.create_from_slice(cubecl::prelude::CubeElement::as_bytes(&vd_data));
                let od_h = client.empty(8 * 128 * 4);
                bench_gpu_resident(
                    "gpu res attn_decode smem (q=1,kv=128,8/4x128)",
                    client,
                    25,
                    1.0,
                    || unsafe {
                        flash_attention_gqa_dev_kernel::launch_unchecked(
                            client,
                            cubecl::prelude::CubeCount::Static(8, 1, 1),
                            cubecl::prelude::CubeDim::new_1d(64),
                            cubecl::prelude::BufferArg::from_raw_parts(qd_h.clone(), 8 * 128),
                            cubecl::prelude::BufferArg::from_raw_parts(kd_h.clone(), 128 * 4 * 128),
                            cubecl::prelude::BufferArg::from_raw_parts(vd_h.clone(), 128 * 4 * 128),
                            cubecl::prelude::BufferArg::from_raw_parts(od_h.clone(), 8 * 128),
                            1u32,
                            128u32,
                            8u32,
                            4u32,
                            128u32,
                            1u32,
                            127u32,
                            128u32,
                            1.0f32 / (128.0f32).sqrt(),
                            32u32,
                            64usize,
                        );
                    },
                );
                bench_gpu_resident(
                    "gpu res attn_decode plane (q=1,kv=128,8/4x128)",
                    client,
                    25,
                    1.0,
                    || {
                        launch_flash_attention_dev(
                            client,
                            &qd_h,
                            &kd_h,
                            &vd_h,
                            &od_h,
                            1,
                            128,
                            8,
                            4,
                            128,
                            true,
                            127,
                            128,
                            1.0f32 / (128.0f32).sqrt(),
                        );
                    },
                );
                bench_gpu_resident(
                    "gpu res attn_xdec plane (q=1,kv=93,8/8x128)",
                    client,
                    25,
                    1.0,
                    || {
                        launch_flash_attention_dev(
                            client,
                            &qd_h,
                            &kd_h,
                            &vd_h,
                            &od_h,
                            1,
                            93,
                            8,
                            8,
                            128,
                            false,
                            0,
                            93,
                            1.0f32 / (128.0f32).sqrt(),
                        );
                    },
                );
            }

            // 2B-model encoder projection shape: 100x1280 -> 3840 (983 MFLOPs)
            let x2b_h = client.empty(100 * 1280 * 4);
            let w2b_h = client.empty(3840 * 1280 * 2);
            let y2b_h = client.empty(100 * 3840 * 4);
            let g2b_128 =
                cubecl::prelude::CubeCount::Static(3840u32.div_ceil(128), 100u32.div_ceil(64), 1);
            let g2b_32 =
                cubecl::prelude::CubeCount::Static(3840u32.div_ceil(64), 100u32.div_ceil(32), 1);
            bench_gpu_resident(
                "2B bf16 vec4 64x128 (100x1280->3840)",
                client,
                10,
                1.0,
                || unsafe {
                    gemm_bf16_vec4_64x128_kernel::launch_unchecked(
                        client,
                        g2b_128.clone(),
                        cubecl::prelude::CubeDim::new_1d(256),
                        cubecl::prelude::BufferArg::from_raw_parts(x2b_h.clone(), 100 * 1280),
                        cubecl::prelude::BufferArg::from_raw_parts(w2b_h.clone(), 3840 * 1280 / 2),
                        cubecl::prelude::BufferArg::from_raw_parts(zero_bias.clone(), 1),
                        cubecl::prelude::BufferArg::from_raw_parts(y2b_h.clone(), 100 * 3840),
                        100u32,
                        1280u32,
                        3840u32,
                        0u32,
                        0u32,
                        1.0f32,
                    );
                },
            );
            if has_f16 {
                bench_gpu_resident(
                    "2B f16 tileacc 32x64 (100x1280->3840)",
                    client,
                    10,
                    1.0,
                    || unsafe {
                        gemm_f16_tileacc_32x64_kernel::launch_unchecked(
                            client,
                            g2b_32.clone(),
                            cubecl::prelude::CubeDim::new_1d(128),
                            cubecl::prelude::BufferArg::from_raw_parts(x2b_h.clone(), 100 * 1280),
                            cubecl::prelude::BufferArg::from_raw_parts(
                                w2b_h.clone(),
                                3840 * 1280 / 2,
                            ),
                            cubecl::prelude::BufferArg::from_raw_parts(zero_bias.clone(), 1),
                            cubecl::prelude::BufferArg::from_raw_parts(y2b_h.clone(), 100 * 3840),
                            100u32,
                            1280u32,
                            3840u32,
                            0u32,
                            0u32,
                            1.0f32,
                        );
                    },
                );
                bench_gpu_resident(
                    "2B f16 tileacc 64x128 (100x1280->3840)",
                    client,
                    10,
                    1.0,
                    || unsafe {
                        gemm_f16_tileacc_64x128_kernel::launch_unchecked(
                            client,
                            g2b_128.clone(),
                            cubecl::prelude::CubeDim::new_1d(256),
                            cubecl::prelude::BufferArg::from_raw_parts(x2b_h.clone(), 100 * 1280),
                            cubecl::prelude::BufferArg::from_raw_parts(
                                w2b_h.clone(),
                                3840 * 1280 / 2,
                            ),
                            cubecl::prelude::BufferArg::from_raw_parts(zero_bias.clone(), 1),
                            cubecl::prelude::BufferArg::from_raw_parts(y2b_h.clone(), 100 * 3840),
                            100u32,
                            1280u32,
                            3840u32,
                            0u32,
                            0u32,
                            1.0f32,
                        );
                    },
                );
            }
        }
    }
}
