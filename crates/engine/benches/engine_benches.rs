use starling_engine::audio::{FrontendConfig, MelFrontend};
use starling_engine::backend::{ComputeBackend, CpuSimdBackend, default_backend, try_default_gpu};
use starling_engine::tensor::{Dtype, LinearWeight, TensorData};
use starling_engine::vad::{SileroVad, SileroWeights, VadConfig};
use starling_engine::VadProvider;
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
    println!("{name:<44} {med:>8.3} ms (min {min:>7.3}, {iters} iters)");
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
    println!("---------------------------------------------------------------------");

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
        bench_median("gpu linear f32 w/ H2D+D2H (100x768->2304)", 7, || {
            g.linear(black_box(&x_enc), 100, &w_enc_f32, &mut y_enc)
                .unwrap();
            black_box(&y_enc);
        });
    }

    let lm_f32: Vec<f32> = (0..16384 * 1024)
        .map(|i| ((i as f32) * 0.0007).sin() * 0.05)
        .collect();
    let w_lm = LinearWeight::from_f32(16384, 1024, lm_f32, None).unwrap();
    let w_lm_q8 = w_lm.quantize_q8_0().unwrap();
    let x_dec: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.023).sin()).collect();
    let mut y_dec = vec![0.0f32; 16384];
    bench_median("cpu matvec f32 lm_head (1x1024->16384)", 15, || {
        cpu.linear(black_box(&x_dec), 1, &w_lm, &mut y_dec).unwrap();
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
}
