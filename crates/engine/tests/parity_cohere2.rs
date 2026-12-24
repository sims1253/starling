use starling_engine::audio::{FrontendConfig, MelFrontend, split_audio_chunks_energy};
use starling_engine::backend::{
    BackendKind, BackendPreference, ComputeBackend, CpuSimdBackend, GpuQuantPolicy, try_default_gpu,
};
use starling_engine::cohere2::Cohere2Model;
use starling_engine::cohere2::alignment::{
    AlignmentConfig, align_chunk_words, ctc_forced_align, normalize_word_for_align,
};
use starling_engine::cohere2::tokenizer::Cohere2Tokenizer;
use starling_engine::conformer::ConformerConvModule;
use starling_engine::tensor::{Dtype, LinearWeight, TensorData};
use starling_engine::{AsrOptions, AsrProvider, CancelToken, EngineError};
use std::collections::HashMap;
use std::path::PathBuf;

fn assert_all_close(label: &str, a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let mut max_err = 0.0f32;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "{label}[{i}]: non-finite value ({x} vs {y})"
        );
        let e = (x - y).abs();
        if e > max_err {
            max_err = e;
        }
    }
    assert!(max_err <= tol, "{label}: max_err={max_err} > tol={tol}");
}

/// Exact port of `cpp/tests/cohere2_mel_test.cpp`.
#[test]
fn mel_matches_cpp_cohere2_mel_test() {
    let fe = FrontendConfig {
        sample_rate: 16_000,
        n_fft: 4,
        win_length: 4,
        hop_length: 4,
        n_mels: 5,
        preemphasis: 0.0,
        log_zero_guard: 5.960_464_5e-8,
        dither: 0.0,
        ..Default::default()
    };
    let filters = vec![
        1.0, 0.0, 0.0, // DC only
        0.0, 1.0, 0.0, // interior
        0.0, 0.0, 1.0, // Nyquist only
        1.0, 0.0, 1.0, // disjoint support
        0.0, 0.0, 0.0, // empty band
    ];
    let frontend = MelFrontend::from_tensors(fe, filters, &[1.0; 4]).unwrap();
    let pcm = [
        1.0f32, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 8.0,
    ];
    for n in [12usize, 13usize] {
        let mel = frontend.compute(&pcm[..n]);
        assert_eq!(mel.n_frames, 4);
        assert_eq!(mel.valid_frames, 3);
        assert_eq!(mel.data.len(), 20);
        for t in 0..4 {
            for m in 0..5 {
                let expected = if t == 3 || m == 4 {
                    0.0
                } else {
                    (t as f32) - 1.0
                };
                let got = mel.data[t * 5 + m];
                assert!(
                    (got - expected).abs() < 1e-5,
                    "n={n} t={t} m={m}: got {got} expected {expected}"
                );
            }
        }
    }
}

#[test]
fn energy_chunker_checks_final_complete_window() {
    let fe = FrontendConfig {
        sample_rate: 100,
        max_audio_clip_s: 10.0,
        overlap_chunk_second: 2.0,
        min_energy_window_samples: 100,
        ..Default::default()
    };
    let mut pcm = vec![0.5f32; 1500];
    // Quiet valley in the SECOND window [900, 1000) of search region [800, 1000).
    pcm[900..1000].fill(0.0);
    let chunks = split_audio_chunks_energy(&pcm, &fe);
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0], (0, 900));
    assert_eq!(chunks[1], (900, 1500));
}

#[test]
fn cpu_panel_gemm_parity_for_bf16_f16_q8_q4() {
    let cpu = CpuSimdBackend::new();
    // (24, 128, 320) hits single panel; (16, 128, 577) hits both the >=64K parallel
    // panel-fill threshold AND a second panel (panel_n = 512) with an odd tail.
    for (rows, k, n) in [(24usize, 128usize, 320usize), (16, 128, 577)] {
        let x: Vec<f32> = (0..rows * k).map(|i| ((i as f32) * 0.017).sin()).collect();
        let wf: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.013).cos() * 0.2)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.001).collect();

        let w_f32 = LinearWeight::from_f32(n, k, wf.clone(), Some(bias.clone())).unwrap();
        let mut y_ref = vec![0.0f32; rows * n];
        cpu.linear(&x, rows, &w_f32, &mut y_ref).unwrap();

        let w_bf16 = LinearWeight::from_tensor(
            &TensorData {
                dtype: Dtype::Bf16,
                shape: vec![n, k],
                data: wf
                    .iter()
                    .flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())
                    .collect(),
            },
            Some(bias.clone()),
        )
        .unwrap();
        let mut y_bf16 = vec![0.0f32; rows * n];
        cpu.linear(&x, rows, &w_bf16, &mut y_bf16).unwrap();
        assert_all_close(
            &format!("bf16 panel gemm ({rows}x{k}->{n})"),
            &y_ref,
            &y_bf16,
            0.05,
        );

        let w_f16 = LinearWeight::from_tensor(
            &TensorData {
                dtype: Dtype::F16,
                shape: vec![n, k],
                data: wf
                    .iter()
                    .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
                    .collect(),
            },
            Some(bias.clone()),
        )
        .unwrap();
        let mut y_f16 = vec![0.0f32; rows * n];
        cpu.linear(&x, rows, &w_f16, &mut y_f16).unwrap();
        assert_all_close(
            &format!("f16 panel gemm ({rows}x{k}->{n})"),
            &y_ref,
            &y_f16,
            0.01,
        );

        let w_q8 = w_f32.quantize_q8_0().unwrap();
        let mut y_q8 = vec![0.0f32; rows * n];
        cpu.linear(&x, rows, &w_q8, &mut y_q8).unwrap();
        assert_all_close(
            &format!("q8_0 panel gemm ({rows}x{k}->{n})"),
            &y_ref,
            &y_q8,
            0.05,
        );

        let q4_bytes = LinearWeight::pack_f32_to_q4_0_gguf_bytes(&wf).unwrap();
        let w_q4 = LinearWeight::from_tensor(
            &TensorData {
                dtype: Dtype::Q4_0,
                shape: vec![n, k],
                data: q4_bytes,
            },
            Some(bias),
        )
        .unwrap();
        let mut y_q4 = vec![0.0f32; rows * n];
        cpu.linear(&x, rows, &w_q4, &mut y_q4).unwrap();
        assert_all_close(
            &format!("q4_0 panel gemm ({rows}x{k}->{n})"),
            &y_ref,
            &y_q4,
            0.75,
        );
    }
}

#[test]
fn cpu_attention_gqa_handles_neg_inf_without_nan() {
    let cpu = CpuSimdBackend::new();
    let q = vec![1.0f32; 8];
    let k = vec![f32::NEG_INFINITY; 16];
    let v = vec![0.5f32; 16];
    let mut out = vec![99.0f32; 8];
    cpu.attention_gqa(&q, &k, &v, 1, 2, 1, 1, 8, false, 0, Some(2), &mut out)
        .unwrap();
    assert!(out.iter().all(|v| v.is_finite() && *v == 0.0));
}

#[test]
fn tokenizer_byte_fallback_and_utf8_sanitizer() {
    let mut tok = Cohere2Tokenizer::default();
    tok.pieces = vec![
        "▁hello".into(),
        "<0x20>".into(),
        "<0xC3>".into(),
        "<0xA9>".into(),
        "<0x00>".into(),
        "<0xFF>".into(),
        "<|eos|>".into(),
    ];
    tok.token_types = vec![0, 0, 0, 0, 0, 0, 3];
    let (text, spans) = tok.decode_with_spans(&[0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(text, "hello é\u{FFFD}");
    assert_eq!(spans.len(), 2);
    assert_eq!(&text[spans[0].0..spans[0].1], "hello");
    assert_eq!(&text[spans[1].0..spans[1].1], " é\u{FFFD}");
}

#[test]
fn alignment_normalization_bounds_and_ctc_viterbi() {
    assert_eq!(normalize_word_for_align("Straße!"), "strasse");
    assert_eq!(normalize_word_for_align("3.14,"), "3.14");
    assert_eq!(normalize_word_for_align("don't"), "dont");
    assert_eq!(normalize_word_for_align("Λόγος"), "λόγοσ");

    // Bounds safety: frame_scale == 0, truncated logits, OOB targets return empty without panic.
    assert!(ctc_forced_align(&[], 6, 4, 0, &[1], 0).is_empty());
    assert!(ctc_forced_align(&[0.0; 4], 6, 4, 0, &[1], 1).is_empty());
    assert!(ctc_forced_align(&[0.0; 24], 6, 4, 0, &[99], 1).is_empty());

    let mut logits = vec![-10.0f32; 6 * 4];
    let peaks = [0, 1, 0, 2, 2, 0];
    for (t, &c) in peaks.iter().enumerate() {
        logits[t * 4 + c] = 5.0;
    }
    let spans = ctc_forced_align(&logits, 6, 4, 0, &[1, 2], 1);
    assert_eq!(spans.len(), 2);
    assert_eq!(spans[0], (1.0, 2.0));
    assert_eq!(spans[1], (3.0, 5.0));

    let mut align_vocab = HashMap::new();
    align_vocab.insert("▁".into(), 0);
    align_vocab.insert("a".into(), 1);
    align_vocab.insert("b".into(), 2);
    let tok = Cohere2Tokenizer {
        align_vocab,
        ..Default::default()
    };
    let mut words = Vec::new();
    let cfg = AlignmentConfig {
        vocab_size: 4,
        blank_id: 0,
        ..Default::default()
    };
    assert!(align_chunk_words(
        &cfg,
        8,
        160,
        16_000,
        &tok,
        &logits,
        6,
        None,
        48,
        "a b",
        &[],
        Some("en"),
        0,
        0.0,
        1.0,
        &mut words
    ));
    assert_eq!(words.len(), 2);
    assert!(words[0].start_s < words[1].start_s);
}

#[test]
fn bn_fold_matches_explicit_depthwise_then_bn() {
    let dw_w = vec![0.5, -0.2, 0.8, 0.1, 0.4, -0.7];
    let dw_b = vec![0.1, -0.3];
    let bn_w = vec![1.5, 0.7];
    let bn_b = vec![-0.2, 0.4];
    let bn_mean = vec![0.3, -0.1];
    let bn_var = vec![2.0, 0.5];
    let (fw, fb) =
        ConformerConvModule::fold_batch_norm(&dw_w, &dw_b, &bn_w, &bn_b, &bn_mean, &bn_var, 2, 3);

    let cpu = CpuSimdBackend::new();
    let x = vec![1.0, 2.0, -1.0, 0.5, 0.3, -0.4, 2.0, 1.0];
    let mut y_folded = vec![0.0f32; 8];
    cpu.depthwise_conv1d_time_major(&x, 4, 2, &fw, &fb, 3, 1, false, &mut y_folded)
        .unwrap();

    let mut y_raw = vec![0.0f32; 8];
    cpu.depthwise_conv1d_time_major(&x, 4, 2, &dw_w, &dw_b, 3, 1, false, &mut y_raw)
        .unwrap();
    for t in 0..4 {
        for c in 0..2 {
            let expected =
                (y_raw[t * 2 + c] - bn_mean[c]) / (bn_var[c] + 1e-5f32).sqrt() * bn_w[c] + bn_b[c];
            assert!((y_folded[t * 2 + c] - expected).abs() < 1e-5);
        }
    }
}

#[test]
fn cubecl_backend_validates_buffers_and_matches_cpu_simd() {
    let cpu = CpuSimdBackend::new();
    let Some(gpu) = try_default_gpu() else {
        eprintln!("SKIP: no GPU adapter available for CubeCL parity test");
        return;
    };
    eprintln!("Testing CubeCL parity on: {}", gpu.device_name());

    // Buffer length validation must reject mismatched slices without launching unchecked kernels.
    assert!(matches!(
        gpu.swiglu(&[1.0; 20000], &[1.0; 100], &mut vec![0.0; 20000]),
        Err(EngineError::InvalidInput(_))
    ));
    assert!(matches!(
        gpu.rms_norm(
            &[1.0; 16384],
            16,
            1024,
            &[1.0; 512],
            1e-5,
            &mut vec![0.0; 16384]
        ),
        Err(EngineError::InvalidInput(_))
    ));

    // 1. RMSNorm across multiple dims including odd & large dims
    for (rows, dim) in [(32usize, 768usize), (36, 257), (16, 769)] {
        let x: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32) * 0.013).sin())
            .collect();
        let w: Vec<f32> = (0..dim)
            .map(|i| 0.5 + ((i as f32) * 0.07).cos() * 0.5)
            .collect();
        let mut y_cpu = vec![0.0f32; rows * dim];
        let mut y_gpu = vec![0.0f32; rows * dim];
        cpu.rms_norm(&x, rows, dim, &w, 1e-5, &mut y_cpu).unwrap();
        gpu.rms_norm(&x, rows, dim, &w, 1e-5, &mut y_gpu).unwrap();
        assert_all_close(&format!("rmsnorm({rows}x{dim})"), &y_cpu, &y_gpu, 1e-4);
    }

    // 2. SwiGLU
    let n = 32768;
    let g: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.003).sin() * 2.0).collect();
    let u: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.005).cos()).collect();
    let mut s_cpu = vec![0.0f32; n];
    let mut s_gpu = vec![0.0f32; n];
    cpu.swiglu(&g, &u, &mut s_cpu).unwrap();
    gpu.swiglu(&g, &u, &mut s_gpu).unwrap();
    assert_all_close("swiglu", &s_cpu, &s_gpu, 1e-4);

    // 3. GLU sigmoid
    let (gr, gd) = (64, 512);
    let gx: Vec<f32> = (0..gr * 2 * gd)
        .map(|i| ((i as f32) * 0.009).sin())
        .collect();
    let mut go_cpu = vec![0.0f32; gr * gd];
    let mut go_gpu = vec![0.0f32; gr * gd];
    cpu.glu_sigmoid(&gx, gr, gd, &mut go_cpu).unwrap();
    gpu.glu_sigmoid(&gx, gr, gd, &mut go_gpu).unwrap();
    assert_all_close("glu_sigmoid", &go_cpu, &go_gpu, 1e-4);

    // 4. RoPE NeoX
    let (seq, heads, hd) = (64, 8, 96);
    let mut r_cpu: Vec<f32> = (0..seq * heads * hd)
        .map(|i| ((i as f32) * 0.011).sin())
        .collect();
    let mut r_gpu = r_cpu.clone();
    cpu.rope_neox(&mut r_cpu, seq, heads, hd, 3, 10_000.0)
        .unwrap();
    gpu.rope_neox(&mut r_gpu, seq, heads, hd, 3, 10_000.0)
        .unwrap();
    assert_all_close("rope_neox", &r_cpu, &r_gpu, 1e-3);

    // 5. Linear F32 with bias (irregular dims exercising edge guards)
    for (m, k, out_n) in [(32usize, 128usize, 256usize), (19, 133, 71)] {
        let lx: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
        let lw: Vec<f32> = (0..out_n * k)
            .map(|i| ((i as f32) * 0.019).cos() * 0.2)
            .collect();
        let lb: Vec<f32> = (0..out_n).map(|i| (i as f32) * 0.001).collect();
        let lin = LinearWeight::from_f32(out_n, k, lw, Some(lb)).unwrap();
        let mut lo_cpu = vec![0.0f32; m * out_n];
        let mut lo_gpu = vec![0.0f32; m * out_n];
        cpu.linear(&lx, m, &lin, &mut lo_cpu).unwrap();
        gpu.linear(&lx, m, &lin, &mut lo_gpu).unwrap();
        assert_all_close(&format!("linear({m}x{k}->{out_n})"), &lo_cpu, &lo_gpu, 1e-3);
    }

    // 6. Depthwise Conv1d + SiLU
    let (ct, cc, ck) = (64, 512, 9);
    let cx: Vec<f32> = (0..ct * cc).map(|i| ((i as f32) * 0.007).sin()).collect();
    let cw: Vec<f32> = (0..cc * ck)
        .map(|i| ((i as f32) * 0.023).cos() * 0.2)
        .collect();
    let cb: Vec<f32> = (0..cc).map(|i| ((i as f32) * 0.031).sin() * 0.1).collect();
    let mut co_cpu = vec![0.0f32; ct * cc];
    let mut co_gpu = vec![0.0f32; ct * cc];
    cpu.depthwise_conv1d_time_major(&cx, ct, cc, &cw, &cb, ck, 4, true, &mut co_cpu)
        .unwrap();
    gpu.depthwise_conv1d_time_major(&cx, ct, cc, &cw, &cb, ck, 4, true, &mut co_gpu)
        .unwrap();
    assert_all_close("depthwise_conv1d", &co_cpu, &co_gpu, 1e-4);

    // 7. Regression test for WGPU 65,535-workgroup limit (> 20.46s audio subsampler activation!)
    let big_n = 16_777_216usize; // 65,536 * 256 -> exceeds 65,535 1D workgroups
    let mut big_gpu = vec![0.5f32; big_n];
    gpu.silu_inplace(&mut big_gpu).unwrap();
    let expected_silu = 0.5f32 / (1.0f32 + (-0.5f32).exp());
    assert!(
        (big_gpu[0] - expected_silu).abs() < 1e-4
            && (big_gpu[big_n - 1] - expected_silu).abs() < 1e-4,
        "large silu dispatch failed at edges"
    );
}

fn find_cached_cohere2_nano() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let base = PathBuf::from(home)
        .join(".cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0-nano/snapshots");
    let entries = std::fs::read_dir(base).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.join("model.safetensors").exists() && p.join("config.json").exists() {
            return Some(p);
        }
    }
    None
}

fn read_wav_f32(path: &std::path::Path) -> (Vec<f32>, u32) {
    let bytes = std::fs::read(path).expect("read wav");
    let sr = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let bits = u16::from_le_bytes(bytes[34..36].try_into().unwrap());
    assert_eq!(bits, 16, "expected 16-bit PCM WAV");
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if id == b"data" {
            let data = &bytes[pos + 8..(pos + 8 + sz).min(bytes.len())];
            let pcm = data
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                .collect();
            return (pcm, sr);
        }
        pos += 8 + sz;
    }
    panic!("missing data chunk in WAV");
}

#[test]
#[ignore = "loads full 450M Cohere2-nano weights from HF cache; run with --release -- --ignored"]
fn real_cohere2_nano_end_to_end_golden_parity() {
    let Some(snapshot) = find_cached_cohere2_nano() else {
        eprintln!("SKIP: cohere-transcribe-2.0-nano not found in HF cache");
        return;
    };
    let wav =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/2086-149220-0033.wav");
    let (pcm, sr) = read_wav_f32(&wav);
    assert_eq!(sr, 16_000);

    let model = Cohere2Model::load_hf_snapshot(&snapshot, None).expect("load cohere2-nano");
    assert!(model.supports_word_timestamps());

    let res = model
        .transcribe(
            &pcm,
            &AsrOptions {
                language: None,
                punctuation: true,
                word_timestamps: true,
                ..Default::default()
            },
            &CancelToken::new(),
        )
        .expect("transcribe");
    eprintln!("TRANSCRIPT: {:?}", res.text);
    // Verify canonical words match LibriSpeech 2086-149220-0033 reference.
    let lower = res.text.to_lowercase();
    for expected in ["well", "don't wish", "observed phoebe", "old portrait"] {
        assert!(
            lower.contains(expected),
            "missing {expected:?} in {:?}",
            res.text
        );
    }
    let words = res.words.expect("word timestamps");
    assert!(!words.is_empty());
    let mut prev_start = 0.0f32;
    for w in &words {
        assert!(w.byte_start <= w.byte_end && w.byte_end <= res.text.len());
        assert!(w.start_s.is_finite() && w.end_s.is_finite());
        assert!(w.start_s <= w.end_s);
        assert!(w.start_s + 1e-4 >= prev_start);
        prev_start = w.start_s;
        let _ = &res.text[w.byte_start..w.byte_end];
    }
}

#[test]
fn backend_preference_parsing() {
    assert_eq!(
        BackendPreference::parse("auto").unwrap(),
        BackendPreference::Auto
    );
    assert_eq!(
        BackendPreference::parse("CPU").unwrap(),
        BackendPreference::Cpu
    );
    assert_eq!(
        BackendPreference::parse("gpu").unwrap(),
        BackendPreference::Gpu
    );
    assert_eq!(
        BackendPreference::parse("vulkan").unwrap(),
        BackendPreference::Specific(BackendKind::CubeclVulkan)
    );
    assert_eq!(
        BackendPreference::parse("wgpu").unwrap(),
        BackendPreference::Specific(BackendKind::CubeclWgpu)
    );
    assert_eq!(
        BackendPreference::parse("metal").unwrap(),
        BackendPreference::Specific(BackendKind::CubeclMetal)
    );
    assert_eq!(
        BackendPreference::parse("cuda").unwrap(),
        BackendPreference::Specific(BackendKind::CubeclCuda)
    );
    assert_eq!(
        BackendPreference::parse("rocm").unwrap(),
        BackendPreference::Specific(BackendKind::CubeclRocm)
    );
    assert!(BackendPreference::parse("bogus").is_err());

    assert_eq!(
        GpuQuantPolicy::parse("hybrid").unwrap(),
        GpuQuantPolicy::HybridF16EncQ8Dec
    );
    assert_eq!(
        GpuQuantPolicy::parse("auto").unwrap(),
        GpuQuantPolicy::HybridF16EncQ8Dec
    );
    assert_eq!(GpuQuantPolicy::parse("FP16").unwrap(), GpuQuantPolicy::F16);
    assert_eq!(GpuQuantPolicy::parse("bf16").unwrap(), GpuQuantPolicy::Bf16);
    assert_eq!(
        GpuQuantPolicy::parse("q8_0").unwrap(),
        GpuQuantPolicy::AllQ8_0
    );
    assert!(GpuQuantPolicy::parse("bogus").is_err());
}

#[cfg(any(
    feature = "wgpu",
    feature = "vulkan",
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "cubecl-cpu"
))]
#[test]
fn gpu_resident_kernels_match_cpu_simd() {
    use cubecl::calculate_cube_count_elemwise;
    use cubecl::prelude::{BufferArg, CubeCount, CubeDim, CubeElement};
    use starling_engine::backend::gpu_session::{
        GpuWeight, argmax_dev_kernel, embed_lookup_bf16_dev_kernel, embed_lookup_f32_dev_kernel,
        fixed_plane_size, flash_attention_gqa_dev_kernel, glu_mask_dev_kernel,
        launch_flash_attention_dev, launch_linear_dev, rmsnorm_rope_neox_dev_kernel,
    };

    let cpu = CpuSimdBackend::new();
    let Some(gpu) = try_default_gpu() else {
        eprintln!("SKIP: no GPU adapter available for gpu_session parity test");
        return;
    };
    let client = gpu.cubecl_client().expect("cubecl client");
    eprintln!(
        "Testing gpu_session kernels on: {} (fixed_plane={:?})",
        gpu.device_name(),
        fixed_plane_size(client)
    );
    let zero_bias = client.create_from_slice(f32::as_bytes(&[0.0f32]));
    let read_f32 = |h, len: usize| -> Vec<f32> {
        let b = client.read_one(h).expect("read_one");
        f32::from_bytes(&b)[..len].to_vec()
    };

    // 1. Register-tiled GEMM (reg32x64 for <=160, reg64 for >160; F32, BF16, Q8_0)
    for (rows, k, n) in [
        (19usize, 128usize, 71usize),
        (100, 256, 192),
        (173, 128, 130),
    ] {
        let x: Vec<f32> = (0..rows * k).map(|i| ((i as f32) * 0.017).sin()).collect();
        let wf: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.013).cos() * 0.2)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.002 - 0.05).collect();
        let init_res: Vec<f32> = (0..rows * n)
            .map(|i| ((i as f32) * 0.029).sin() * 0.5)
            .collect();

        let w_f32 = LinearWeight::from_f32(n, k, wf.clone(), Some(bias.clone())).unwrap();
        let w_bf16 = LinearWeight::from_tensor(
            &TensorData {
                dtype: Dtype::Bf16,
                shape: vec![n, k],
                data: wf
                    .iter()
                    .flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())
                    .collect(),
            },
            Some(bias.clone()),
        )
        .unwrap();
        let w_q8 = w_f32.quantize_q8_0().unwrap();

        let x_h = client.create_from_slice(f32::as_bytes(&x));
        for (label, w, policy, tol) in [
            ("f32", &w_f32, GpuQuantPolicy::Bf16, 1e-3f32),
            ("bf16", &w_bf16, GpuQuantPolicy::Bf16, 2e-2f32),
            ("f16", &w_bf16, GpuQuantPolicy::F16, 3e-2f32),
            ("q8_0", &w_q8, GpuQuantPolicy::AllQ8_0, 2e-2f32),
        ] {
            let mut y_cpu = vec![0.0f32; rows * n];
            cpu.linear(&x, rows, w, &mut y_cpu).unwrap();

            let gw = GpuWeight::upload_with_policy(client, w, policy, false).unwrap();
            let y_h = client.empty(rows * n * 4);
            launch_linear_dev(client, &x_h, rows, &gw, &y_h, &zero_bias, false, 1.0);
            let y_gpu = read_f32(y_h, rows * n);
            assert_all_close(
                &format!("gemm_reg64_{label}({rows}x{k}->{n})"),
                &y_cpu,
                &y_gpu,
                tol,
            );

            // Fused residual add with res_scale = 0.5
            let res_scale = 0.5f32;
            let y_res_cpu: Vec<f32> = init_res
                .iter()
                .zip(y_cpu.iter())
                .map(|(r, y)| r + res_scale * y)
                .collect();
            let y_res_h = client.create_from_slice(f32::as_bytes(&init_res));
            launch_linear_dev(
                client, &x_h, rows, &gw, &y_res_h, &zero_bias, true, res_scale,
            );
            let y_res_gpu = read_f32(y_res_h, rows * n);
            assert_all_close(
                &format!("gemm_reg64_{label}_res({rows}x{k}->{n})"),
                &y_res_cpu,
                &y_res_gpu,
                tol,
            );
        }
    }

    // 1b. Single-row scaled residual add (rows == 1, res_scale = 0.5) regression test
    {
        let (k, n) = (128usize, 64usize);
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.031).sin()).collect();
        let wf: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.017).cos() * 0.2)
            .collect();
        let init: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).sin()).collect();
        let w = LinearWeight::from_f32(n, k, wf, None).unwrap();
        let mut y_cpu = vec![0.0f32; n];
        cpu.linear(&x, 1, &w, &mut y_cpu).unwrap();
        let exp: Vec<f32> = init
            .iter()
            .zip(y_cpu.iter())
            .map(|(r, y)| r + 0.5 * y)
            .collect();
        let gw = GpuWeight::upload_with_policy(client, &w, GpuQuantPolicy::Bf16, false).unwrap();
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let y_h = client.create_from_slice(f32::as_bytes(&init));
        launch_linear_dev(client, &x_h, 1, &gw, &y_h, &zero_bias, true, 0.5);
        assert_all_close("single_row_res_scale_0.5", &exp, &read_f32(y_h, n), 1e-3);
    }

    // 2. Wave64 GEMV (F32, BF16, Q8_0) with bias & residual add
    let (gk, gn) = (512usize, 323usize);
    let gx: Vec<f32> = (0..gk).map(|i| ((i as f32) * 0.021).sin()).collect();
    let gwf: Vec<f32> = (0..gn * gk)
        .map(|i| ((i as f32) * 0.011).cos() * 0.15)
        .collect();
    let gb: Vec<f32> = (0..gn).map(|i| (i as f32) * 0.001 - 0.1).collect();
    let w_f32 = LinearWeight::from_f32(gn, gk, gwf.clone(), Some(gb.clone())).unwrap();
    let w_bf16 = LinearWeight::from_tensor(
        &TensorData {
            dtype: Dtype::Bf16,
            shape: vec![gn, gk],
            data: gwf
                .iter()
                .flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())
                .collect(),
        },
        Some(gb.clone()),
    )
    .unwrap();
    let w_q8 = w_f32.quantize_q8_0().unwrap();
    let gx_h = client.create_from_slice(f32::as_bytes(&gx));
    for (label, w, tol) in [
        ("f32", &w_f32, 1e-3f32),
        ("bf16", &w_bf16, 1e-2f32),
        ("q8_0", &w_q8, 1e-2f32),
    ] {
        let mut y_cpu = vec![0.0f32; gn];
        cpu.linear(&gx, 1, w, &mut y_cpu).unwrap();
        let gw = GpuWeight::upload(client, w).unwrap();
        let y_h = client.empty(gn * 4);
        launch_linear_dev(client, &gx_h, 1, &gw, &y_h, &zero_bias, false, 1.0);
        let y_gpu = read_f32(y_h, gn);
        assert_all_close(&format!("gemv_{label}"), &y_cpu, &y_gpu, tol);

        let init: Vec<f32> = (0..gn).map(|i| (i as f32) * 0.01).collect();
        let y_res_cpu: Vec<f32> = init.iter().zip(y_cpu.iter()).map(|(a, b)| a + b).collect();
        let y_res_h = client.create_from_slice(f32::as_bytes(&init));
        launch_linear_dev(client, &gx_h, 1, &gw, &y_res_h, &zero_bias, true, 1.0);
        let y_res_gpu = read_f32(y_res_h, gn);
        assert_all_close(&format!("gemv_{label}_res"), &y_res_cpu, &y_res_gpu, tol);
    }

    // 2b. Unrolled GEMV path (k=2080 hits 2-way unroll + remainder on both wave32 and wave64)
    //     and fused Q8_0 gate+up+SwiGLU GEMV parity with distinct weights & optional bias.
    {
        let (uk, un) = (2080usize, 67usize);
        let ux: Vec<f32> = (0..uk).map(|i| ((i as f32) * 0.019).sin()).collect();
        let uwg: Vec<f32> = (0..un * uk)
            .map(|i| ((i as f32) * 0.007).cos() * 0.1)
            .collect();
        let uwu: Vec<f32> = (0..un * uk)
            .map(|i| ((i as f32) * 0.011 + 0.7).sin() * 0.1)
            .collect();
        let ubg: Vec<f32> = (0..un).map(|i| (i as f32) * 0.002 - 0.05).collect();
        let ubu: Vec<f32> = (0..un).map(|i| 0.04 - (i as f32) * 0.001).collect();

        let wg_f32 = LinearWeight::from_f32(un, uk, uwg.clone(), Some(ubg.clone())).unwrap();
        let wg_q8 = wg_f32.quantize_q8_0().unwrap();
        let wg_bf16 = LinearWeight::from_tensor(
            &TensorData {
                dtype: Dtype::Bf16,
                shape: vec![un, uk],
                data: uwg
                    .iter()
                    .flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())
                    .collect(),
            },
            Some(ubg.clone()),
        )
        .unwrap();
        let ux_h = client.create_from_slice(f32::as_bytes(&ux));
        for (label, w, policy, tol) in [
            ("bf16_u", &wg_bf16, GpuQuantPolicy::Bf16, 2e-2f32),
            ("f16_u", &wg_bf16, GpuQuantPolicy::F16, 3e-2f32),
            ("q8_0_u", &wg_q8, GpuQuantPolicy::AllQ8_0, 2e-2f32),
        ] {
            let mut y_cpu = vec![0.0f32; un];
            cpu.linear(&ux, 1, w, &mut y_cpu).unwrap();
            let gw = GpuWeight::upload_with_policy(client, w, policy, false).unwrap();
            let y_h = client.empty(un * 4);
            launch_linear_dev(client, &ux_h, 1, &gw, &y_h, &zero_bias, false, 1.0);
            assert_all_close(
                &format!("gemv_{label}_k2080"),
                &y_cpu,
                &read_f32(y_h, un),
                tol,
            );
        }

        if let (Some(ps), true) = (
            fixed_plane_size(client),
            starling_engine::backend::gpu_fast_gemm::supports_vec4_u32(client)
                && client.properties().hardware.max_bindings >= 8,
        ) {
            for with_bias in [false, true] {
                let bg = with_bias.then(|| ubg.clone());
                let bu = with_bias.then(|| ubu.clone());
                let wg = LinearWeight::from_f32(un, uk, uwg.clone(), bg)
                    .unwrap()
                    .quantize_q8_0()
                    .unwrap();
                let wu = LinearWeight::from_f32(un, uk, uwu.clone(), bu)
                    .unwrap()
                    .quantize_q8_0()
                    .unwrap();
                let mut g_cpu = vec![0.0f32; un];
                let mut u_cpu = vec![0.0f32; un];
                let mut o_cpu = vec![0.0f32; un];
                cpu.linear(&ux, 1, &wg, &mut g_cpu).unwrap();
                cpu.linear(&ux, 1, &wu, &mut u_cpu).unwrap();
                cpu.swiglu(&g_cpu, &u_cpu, &mut o_cpu).unwrap();

                let gwg = GpuWeight::upload_with_policy(client, &wg, GpuQuantPolicy::AllQ8_0, true)
                    .unwrap();
                let gwu = GpuWeight::upload_with_policy(client, &wu, GpuQuantPolicy::AllQ8_0, true)
                    .unwrap();
                let (
                    starling_engine::backend::gpu_session::GpuWeightKind::PackedQ8_0 {
                        scales: gs,
                        qs_u32: gq,
                    },
                    starling_engine::backend::gpu_session::GpuWeightKind::PackedQ8_0 {
                        scales: us,
                        qs_u32: uq,
                    },
                ) = (&gwg.kind, &gwu.kind)
                else {
                    panic!("expected PackedQ8_0");
                };
                let (bg_h, bg_len) = match &gwg.bias {
                    Some(b) => (b.clone(), un),
                    None => (zero_bias.clone(), 1),
                };
                let (bu_h, bu_len) = match &gwu.bias {
                    Some(b) => (b.clone(), un),
                    None => (zero_bias.clone(), 1),
                };
                let out_h = client.empty(un * 4);
                unsafe {
                    starling_engine::backend::gpu_fast_gemm::gemv_q8_0_vec4_swiglu_plane_kernel::launch_unchecked(
                        client,
                        CubeCount::Static(un.div_ceil(4) as u32, 1, 1),
                        CubeDim::new_2d(ps, 4),
                        BufferArg::from_raw_parts(ux_h.clone(), uk / 4),
                        BufferArg::from_raw_parts(gs.clone(), un * (uk / 32)),
                        BufferArg::from_raw_parts(gq.clone(), un * (uk / 16)),
                        BufferArg::from_raw_parts(bg_h, bg_len),
                        BufferArg::from_raw_parts(us.clone(), un * (uk / 32)),
                        BufferArg::from_raw_parts(uq.clone(), un * (uk / 16)),
                        BufferArg::from_raw_parts(bu_h, bu_len),
                        BufferArg::from_raw_parts(out_h.clone(), un),
                        uk as u32,
                        un as u32,
                        u32::from(with_bias),
                        ps,
                    );
                }
                assert_all_close(
                    &format!("gemv_q8_0_swiglu_bias_{with_bias}"),
                    &o_cpu,
                    &read_f32(out_h, un),
                    2e-2,
                );
            }
        }
    }

    // 3. Fused RMSNorm + NeoX RoPE
    let (seq, nh, hd) = (17usize, 8usize, 96usize);
    let rx: Vec<f32> = (0..seq * nh * hd)
        .map(|i| ((i as f32) * 0.019).sin())
        .collect();
    let nw: Vec<f32> = (0..hd)
        .map(|i| 0.7 + ((i as f32) * 0.05).cos() * 0.3)
        .collect();
    let mut r_cpu = vec![0.0f32; seq * nh * hd];
    cpu.rms_norm(&rx, seq * nh, hd, &nw, 1e-5, &mut r_cpu)
        .unwrap();
    cpu.rope_neox(&mut r_cpu, seq, nh, hd, 5, 10_000.0).unwrap();
    let r_h = client.create_from_slice(f32::as_bytes(&rx));
    let nw_h = client.create_from_slice(f32::as_bytes(&nw));
    unsafe {
        rmsnorm_rope_neox_dev_kernel::launch_unchecked(
            client,
            CubeCount::Static((seq * nh) as u32, 1, 1),
            CubeDim::new_1d(64),
            BufferArg::from_raw_parts(r_h.clone(), rx.len()),
            BufferArg::from_raw_parts(nw_h, hd),
            seq as u32,
            nh as u32,
            hd as u32,
            5u32,
            1e-5f32,
            10_000.0f32,
            32u32,
            64usize,
        );
    }
    let r_gpu = read_f32(r_h, rx.len());
    assert_all_close("rmsnorm_rope_neox_dev", &r_cpu, &r_gpu, 1e-3);

    // 4. Online-softmax FlashAttention GQA (bidirectional, causal, pos_offset, valid_kv mask)
    for (q_len, kv_len, n_heads, n_kv, head_dim, causal, pos_off, valid_kv) in [
        (
            16usize, 16usize, 8usize, 8usize, 96usize, false, 0usize, 12usize,
        ),
        (5, 19, 8, 4, 128, true, 14, 19),
        (1, 11, 8, 4, 128, false, 10, 11),
    ] {
        let q: Vec<f32> = (0..q_len * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.013).sin())
            .collect();
        let k: Vec<f32> = (0..kv_len * n_kv * head_dim)
            .map(|i| ((i as f32) * 0.017).cos())
            .collect();
        let v: Vec<f32> = (0..kv_len * n_kv * head_dim)
            .map(|i| ((i as f32) * 0.023).sin())
            .collect();
        let mut ao_cpu = vec![0.0f32; q.len()];
        cpu.attention_gqa(
            &q,
            &k,
            &v,
            q_len,
            kv_len,
            n_heads,
            n_kv,
            head_dim,
            causal,
            pos_off,
            Some(valid_kv),
            &mut ao_cpu,
        )
        .unwrap();
        let q_h = client.create_from_slice(f32::as_bytes(&q));
        let k_h = client.create_from_slice(f32::as_bytes(&k));
        let v_h = client.create_from_slice(f32::as_bytes(&v));
        let ao_h = client.empty(q.len() * 4);
        unsafe {
            flash_attention_gqa_dev_kernel::launch_unchecked(
                client,
                CubeCount::Static((q_len * n_heads) as u32, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(q_h.clone(), q.len()),
                BufferArg::from_raw_parts(k_h.clone(), k.len()),
                BufferArg::from_raw_parts(v_h.clone(), v.len()),
                BufferArg::from_raw_parts(ao_h.clone(), q.len()),
                q_len as u32,
                kv_len as u32,
                n_heads as u32,
                n_kv as u32,
                head_dim as u32,
                u32::from(causal),
                pos_off as u32,
                valid_kv as u32,
                1.0f32 / (head_dim as f32).sqrt(),
                32u32,
                64usize,
            );
        }
        let ao_gpu = read_f32(ao_h, q.len());
        assert_all_close(
            &format!("flash_attn_smem(q={q_len},kv={kv_len},h={n_heads}/{n_kv},c={causal})"),
            &ao_cpu,
            &ao_gpu,
            1e-4,
        );
        let ao_p_h = client.empty(q.len() * 4);
        launch_flash_attention_dev(
            client,
            &q_h,
            &k_h,
            &v_h,
            &ao_p_h,
            q_len,
            kv_len,
            n_heads,
            n_kv,
            head_dim,
            causal,
            pos_off,
            valid_kv,
            1.0f32 / (head_dim as f32).sqrt(),
        );
        let ao_p_gpu = read_f32(ao_p_h, q.len());
        assert_all_close(
            &format!("flash_attn_plane(q={q_len},kv={kv_len},h={n_heads}/{n_kv},c={causal})"),
            &ao_cpu,
            &ao_p_gpu,
            1e-4,
        );
    }

    // 5. GLU mask + BF16 embed lookup + argmax
    let (gr, gd, valid) = (12usize, 64usize, 9usize);
    let gx: Vec<f32> = (0..gr * 2 * gd)
        .map(|i| ((i as f32) * 0.013).sin())
        .collect();
    let mut go_cpu = vec![0.0f32; gr * gd];
    cpu.glu_sigmoid(&gx, gr, gd, &mut go_cpu).unwrap();
    go_cpu[valid * gd..].fill(0.0);
    let gx_h = client.create_from_slice(f32::as_bytes(&gx));
    let go_h = client.empty(gr * gd * 4);
    unsafe {
        glu_mask_dev_kernel::launch_unchecked(
            client,
            calculate_cube_count_elemwise(client, gr * gd, CubeDim::new_1d(256)),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(gx_h, gx.len()),
            BufferArg::from_raw_parts(go_h.clone(), gr * gd),
            (gr * gd) as u32,
            gd as u32,
            valid as u32,
        );
    }
    assert_all_close("glu_mask_dev", &go_cpu, &read_f32(go_h, gr * gd), 1e-4);

    let (vocab, eh) = (16usize, 64usize);
    let emb_f32: Vec<f32> = (0..vocab * eh)
        .map(|i| half::bf16::from_f32(((i as f32) * 0.037).sin()).to_f32())
        .collect();
    let emb_packed: Vec<u32> = emb_f32
        .chunks_exact(2)
        .map(|p| {
            let lo = half::bf16::from_f32(p[0]).to_bits() as u32;
            let hi = half::bf16::from_f32(p[1]).to_bits() as u32;
            lo | (hi << 16)
        })
        .collect();
    let ids = [3u32, 11, 0, 15];
    let ids_h = client.create_from_slice(u32::as_bytes(&ids));
    let emb_h = client.create_from_slice(u32::as_bytes(&emb_packed));
    let eo_h = client.empty(ids.len() * eh * 4);
    unsafe {
        embed_lookup_bf16_dev_kernel::launch_unchecked(
            client,
            calculate_cube_count_elemwise(client, ids.len() * eh, CubeDim::new_1d(256)),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(emb_h, emb_packed.len()),
            BufferArg::from_raw_parts(ids_h, ids.len()),
            BufferArg::from_raw_parts(eo_h.clone(), ids.len() * eh),
            (ids.len() * eh) as u32,
            eh as u32,
        );
    }
    let eo_gpu = read_f32(eo_h, ids.len() * eh);
    let mut eo_cpu = Vec::new();
    for &id in &ids {
        eo_cpu.extend_from_slice(&emb_f32[id as usize * eh..(id as usize + 1) * eh]);
    }
    assert_all_close("embed_lookup_bf16_dev", &eo_cpu, &eo_gpu, 1e-6);

    // Also verify F32 embedding lookup kernel (F32/Q4_0/fallback-F16 checkpoints).
    let emb_f32_h = client.create_from_slice(f32::as_bytes(&emb_f32));
    let ids_h2 = client.create_from_slice(u32::as_bytes(&ids));
    let eo32_h = client.empty(ids.len() * eh * 4);
    unsafe {
        embed_lookup_f32_dev_kernel::launch_unchecked(
            client,
            calculate_cube_count_elemwise(client, ids.len() * eh, CubeDim::new_1d(256)),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(emb_f32_h, emb_f32.len()),
            BufferArg::from_raw_parts(ids_h2, ids.len()),
            BufferArg::from_raw_parts(eo32_h.clone(), ids.len() * eh),
            (ids.len() * eh) as u32,
            eh as u32,
        );
    }
    assert_all_close(
        "embed_lookup_f32_dev",
        &eo_cpu,
        &read_f32(eo32_h, ids.len() * eh),
        1e-6,
    );

    // Argmax: basic max, NaN at index 0, and lowest-index tie break ([0, 5, 5] -> 1).
    let run_argmax = |vals: &[f32]| -> (u32, f32) {
        let lh = client.create_from_slice(f32::as_bytes(vals));
        let ih = client.empty(4);
        let vh = client.empty(4);
        unsafe {
            argmax_dev_kernel::launch_unchecked(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(lh, vals.len()),
                BufferArg::from_raw_parts(ih.clone(), 1),
                BufferArg::from_raw_parts(vh.clone(), 1),
                vals.len() as u32,
                128u32,
                f32::NEG_INFINITY,
                256usize,
            );
        }
        let both = client.read(vec![ih, vh]).expect("read argmax");
        (u32::from_bytes(&both[0])[0], f32::from_bytes(&both[1])[0])
    };
    let mut logits: Vec<f32> = (0..16384)
        .map(|i| ((i as f32) * 0.001).sin() - 5.0)
        .collect();
    logits[12345] = 42.5;
    assert_eq!(run_argmax(&logits), (12345, 42.5));
    let mut nan0 = vec![-1.0f32; 512];
    nan0[0] = f32::NAN;
    nan0[300] = 7.25;
    assert_eq!(run_argmax(&nan0), (300, 7.25));
    let tie = vec![0.0f32, 5.0, 5.0, 2.0];
    assert_eq!(run_argmax(&tie), (1, 5.0));
    let all_nan = vec![f32::NAN; 64];
    assert!(!run_argmax(&all_nan).1.is_finite());

    // 6. Transposed Q4_0 W^T GEMM (32x128 & 64x128 + non-128-multiple N=192 + residual)
    //    and tiled FP16 FlashAttention-2 (q_len=40, head_dim=96, valid_kv < kv_len).
    for (rows, k, n) in [(37usize, 128usize, 192usize), (173, 128, 192)] {
        let x: Vec<f32> = (0..rows * k).map(|i| ((i as f32) * 0.017).sin()).collect();
        let wf: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.013).cos() * 0.2)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.002 - 0.05).collect();
        let init_res: Vec<f32> = (0..rows * n)
            .map(|i| ((i as f32) * 0.029).sin() * 0.5)
            .collect();
        let q4_bytes = LinearWeight::pack_f32_to_q4_0_gguf_bytes(&wf).unwrap();
        let w_q4 = LinearWeight::from_tensor(
            &TensorData {
                dtype: Dtype::Q4_0,
                shape: vec![n, k],
                data: q4_bytes,
            },
            Some(bias),
        )
        .unwrap();
        let mut y_cpu = vec![0.0f32; rows * n];
        cpu.linear(&x, rows, &w_q4, &mut y_cpu).unwrap();
        let gw =
            GpuWeight::upload_with_policy(client, &w_q4, GpuQuantPolicy::HybridF16EncQ8Dec, false)
                .unwrap();
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let y_h = client.empty(rows * n * 4);
        launch_linear_dev(client, &x_h, rows, &gw, &y_h, &zero_bias, false, 1.0);
        assert_all_close(
            &format!("gemm_q4_0_wt({rows}x{k}->{n})"),
            &y_cpu,
            &read_f32(y_h, rows * n),
            3e-2,
        );
        let y_res_cpu: Vec<f32> = init_res
            .iter()
            .zip(y_cpu.iter())
            .map(|(r, y)| r + 0.5 * y)
            .collect();
        let y_res_h = client.create_from_slice(f32::as_bytes(&init_res));
        launch_linear_dev(client, &x_h, rows, &gw, &y_res_h, &zero_bias, true, 0.5);
        assert_all_close(
            &format!("gemm_q4_0_wt_res({rows}x{k}->{n})"),
            &y_res_cpu,
            &read_f32(y_res_h, rows * n),
            3e-2,
        );
    }

    // 7. Tiled FP16 FlashAttention-2 (hits q_len >= 16, head_dim = 96, valid_kv < kv_len).
    {
        let (q_len, kv_len, n_heads, head_dim, valid_kv) =
            (40usize, 40usize, 4usize, 96usize, 35usize);
        let q: Vec<f32> = (0..q_len * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();
        let k: Vec<f32> = (0..kv_len * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.017).cos() * 0.5)
            .collect();
        let v: Vec<f32> = (0..kv_len * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.023).sin() * 0.5)
            .collect();
        let mut ao_cpu = vec![0.0f32; q.len()];
        cpu.attention_gqa(
            &q,
            &k,
            &v,
            q_len,
            kv_len,
            n_heads,
            n_heads,
            head_dim,
            false,
            0,
            Some(valid_kv),
            &mut ao_cpu,
        )
        .unwrap();
        let q_h = client.create_from_slice(f32::as_bytes(&q));
        let k_h = client.create_from_slice(f32::as_bytes(&k));
        let v_h = client.create_from_slice(f32::as_bytes(&v));
        let ao_h = client.empty(q.len() * 4);
        launch_flash_attention_dev(
            client,
            &q_h,
            &k_h,
            &v_h,
            &ao_h,
            q_len,
            kv_len,
            n_heads,
            n_heads,
            head_dim,
            false,
            0,
            valid_kv,
            1.0f32 / (head_dim as f32).sqrt(),
        );
        assert_all_close(
            "flash_attn_f16_tiled(40x96)",
            &ao_cpu,
            &read_f32(ao_h, q.len()),
            2e-3,
        );
    }

    // Regression: conv2d_chw must not panic on empty output plane (input smaller than kernel).
    let mut empty_out = Vec::<f32>::new();
    starling_engine::conformer::conv2d_chw(
        &[1.0; 4],
        1,
        2,
        2,
        &[1.0; 9],
        &[0.0],
        1,
        3,
        3,
        2,
        0,
        1,
        &mut empty_out,
    );
}

#[test]
#[ignore = "compares full 450M Cohere2-nano CPU vs GPU-resident end-to-end; run with --release -- --ignored"]
fn real_cohere2_nano_cpu_vs_gpu_parity_and_bench() {
    let Some(snapshot) = find_cached_cohere2_nano() else {
        eprintln!("SKIP: cohere-transcribe-2.0-nano not found in HF cache");
        return;
    };
    let wav =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/2086-149220-0033.wav");
    let (pcm, sr) = read_wav_f32(&wav);
    assert_eq!(sr, 16_000);
    let audio_s = pcm.len() as f64 / sr as f64;
    let opts = AsrOptions {
        language: None,
        punctuation: true,
        word_timestamps: true,
        ..Default::default()
    };

    let t0 = std::time::Instant::now();
    let cpu_model =
        Cohere2Model::load_hf_snapshot_with_preference(&snapshot, BackendPreference::Cpu)
            .expect("load cpu");
    let cpu_load_s = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let cpu_res = cpu_model
        .transcribe(&pcm, &opts, &CancelToken::new())
        .expect("cpu transcribe");
    let cpu_tx_s = t1.elapsed().as_secs_f64();
    eprintln!(
        "[CPU {}] audio={audio_s:.2}s load={cpu_load_s:.2}s transcribe={cpu_tx_s:.3}s RTF={:.3} text={:?}",
        cpu_model.active_device_name(),
        cpu_tx_s / audio_s,
        cpu_res.text
    );

    let t2 = std::time::Instant::now();
    let gpu_model =
        Cohere2Model::load_hf_snapshot_with_preference(&snapshot, BackendPreference::Gpu)
            .expect("load gpu");
    let gpu_load_s = t2.elapsed().as_secs_f64();
    // Warmup run (compiles CubeCL pipelines once).
    let gpu_warm = gpu_model
        .transcribe(&pcm, &opts, &CancelToken::new())
        .expect("gpu warmup");
    let gpu_warm_s = t2.elapsed().as_secs_f64() - gpu_load_s;
    let t3 = std::time::Instant::now();
    let gpu_res = gpu_model
        .transcribe(&pcm, &opts, &CancelToken::new())
        .expect("gpu transcribe");
    let gpu_tx_s = t3.elapsed().as_secs_f64();
    eprintln!(
        "[GPU {}] audio={audio_s:.2}s load={gpu_load_s:.2}s warmup={gpu_warm_s:.3}s transcribe={gpu_tx_s:.3}s RTF={:.3} text={:?}",
        gpu_model.active_device_name(),
        gpu_tx_s / audio_s,
        gpu_res.text
    );
    assert_eq!(gpu_warm.text, gpu_res.text);
    assert_eq!(cpu_res.text, gpu_res.text, "CPU vs GPU transcript mismatch");
}

#[test]
#[ignore = "benchmarks cold vs warm mmap GPU weight cache on cohere-transcribe-2.0-nano; run with --release -- --ignored"]
fn real_cohere2_nano_weight_cache_cold_vs_warm_and_parity() {
    let Some(snapshot) = find_cached_cohere2_nano() else {
        eprintln!("SKIP: cohere-transcribe-2.0-nano not found in HF cache");
        return;
    };
    if try_default_gpu().is_none() {
        eprintln!("SKIP: no GPU adapter available");
        return;
    }
    let wav =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/2086-149220-0033.wav");
    let (pcm, sr) = read_wav_f32(&wav);
    assert_eq!(sr, 16_000);
    let opts = AsrOptions {
        language: None,
        punctuation: true,
        word_timestamps: false,
        ..Default::default()
    };

    // Measure baseline load with cache disabled.
    unsafe {
        std::env::set_var("STARLING_GPU_CACHE", "0");
    }
    let t_base = std::time::Instant::now();
    let base_model =
        Cohere2Model::load_hf_snapshot_with_preference(&snapshot, BackendPreference::Gpu)
            .expect("baseline load gpu");
    let base_load_s = t_base.elapsed().as_secs_f64();
    drop(base_model);
    unsafe {
        std::env::remove_var("STARLING_GPU_CACHE");
    }

    // Write cache to a temp directory so HF cache stays clean.
    let cache_dir =
        std::env::temp_dir().join(format!("starling-wcache-bench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    std::fs::create_dir_all(&cache_dir).unwrap();
    // SAFETY: single-threaded ignored test sets test-scoped cache dir env var.
    unsafe {
        std::env::set_var("STARLING_GPU_CACHE_DIR", &cache_dir);
    }

    let t_cold = std::time::Instant::now();
    let cold_model =
        Cohere2Model::load_hf_snapshot_with_preference(&snapshot, BackendPreference::Gpu)
            .expect("cold load gpu");
    let cold_load_s = t_cold.elapsed().as_secs_f64();
    assert!(!cold_model.loaded_gpu_cache(), "cold load must miss cache");
    let cold_tx = cold_model
        .transcribe(&pcm, &opts, &CancelToken::new())
        .expect("cold transcribe");
    let device = cold_model.active_device_name().to_owned();
    let quant_policy = cold_model
        .active_gpu_quant_policy()
        .unwrap_or(GpuQuantPolicy::HybridF16EncQ8Dec);
    drop(cold_model);

    let cache_files: Vec<_> = std::fs::read_dir(&cache_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wcache"))
        .collect();
    assert_eq!(
        cache_files.len(),
        1,
        "expected 1 .wcache file for {quant_policy:?}, got {cache_files:?}"
    );
    let cache_mb = std::fs::metadata(&cache_files[0])
        .expect("cache file should exist after cold load")
        .len() as f64
        / (1024.0 * 1024.0);

    let t_warm1 = std::time::Instant::now();
    let warm_model =
        Cohere2Model::load_hf_snapshot_with_preference(&snapshot, BackendPreference::Gpu)
            .expect("warm load gpu");
    let warm1_load_s = t_warm1.elapsed().as_secs_f64();
    assert!(
        warm_model.loaded_gpu_cache(),
        "warm1 load MUST hit mmap cache"
    );
    let warm_tx = warm_model
        .transcribe(&pcm, &opts, &CancelToken::new())
        .expect("warm transcribe");
    drop(warm_model);

    let t_warm2 = std::time::Instant::now();
    let warm_model2 =
        Cohere2Model::load_hf_snapshot_with_preference(&snapshot, BackendPreference::Gpu)
            .expect("warm load gpu 2");
    let warm2_load_s = t_warm2.elapsed().as_secs_f64();
    assert!(
        warm_model2.loaded_gpu_cache(),
        "warm2 load MUST hit mmap cache"
    );
    drop(warm_model2);

    eprintln!(
        "[WCACHE {device}] cache={cache_mb:.1}MB base={base_load_s:.3}s cold_write={cold_load_s:.3}s warm1={warm1_load_s:.3}s warm2={warm2_load_s:.3}s base/warm1={:.2}x base/warm2={:.2}x cold_text={:?} warm_text={:?}",
        base_load_s / warm1_load_s,
        base_load_s / warm2_load_s,
        cold_tx.text,
        warm_tx.text
    );
    assert_eq!(
        cold_tx.text, warm_tx.text,
        "cold vs warm transcript mismatch"
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
    unsafe {
        std::env::remove_var("STARLING_GPU_CACHE_DIR");
    }
}

#[cfg(any(
    feature = "wgpu",
    feature = "vulkan",
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "cubecl-cpu"
))]
#[test]
fn gpu_packed_q4_0_and_small_m_q8_0_and_argmax_rows_match_cpu() {
    use cubecl::calculate_cube_count_elemwise;
    use cubecl::prelude::{BufferArg, CubeCount, CubeDim, CubeElement};
    use starling_engine::backend::gpu_session::{
        GpuWeight, GpuWeightKind, fixed_plane_size, launch_linear_dev,
    };
    use starling_engine::backend::gpu_wt_kernels::{
        argmax_rows_dev_kernel, embed_lookup_q4_0_dev_kernel, gemv_q4_0_vec2_swiglu_plane_kernel,
    };

    let cpu = CpuSimdBackend::new();
    let Some(gpu) = try_default_gpu() else {
        eprintln!("SKIP: no GPU adapter available");
        return;
    };
    let client = gpu.cubecl_client().expect("cubecl client");
    let zero_bias = client.create_from_slice(f32::as_bytes(&[0.0f32]));
    let read_f32 = |h, len: usize| -> Vec<f32> {
        let b = client.read_one(h).expect("read_one");
        f32::from_bytes(&b)[..len].to_vec()
    };

    // 1. Row-major PackedQ4_0 GEMV (rows=1), small-M plane GEMM (2, 5, 13, 16), and reg32x64 (35)
    //    plus PackedQ8_0 small-M plane GEMM (2, 7, 15).
    for (k, n) in [(128usize, 67usize), (1024, 130)] {
        let wf: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.019).sin() * 0.35)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.003 - 0.1).collect();
        let w_f32 = LinearWeight::from_f32(n, k, wf, Some(bias)).unwrap();
        let w_q4 = w_f32.quantize_q4_0().unwrap();
        let w_q8 = w_f32.quantize_q8_0().unwrap();

        let gw_q4 =
            GpuWeight::upload_with_policy(client, &w_q4, GpuQuantPolicy::HybridF16EncQ4Dec, true)
                .unwrap();
        assert!(
            matches!(gw_q4.kind, GpuWeightKind::PackedQ4_0 { .. }),
            "expected PackedQ4_0 for decoder weight"
        );
        let gw_q8 =
            GpuWeight::upload_with_policy(client, &w_q8, GpuQuantPolicy::HybridF16EncQ8Dec, true)
                .unwrap();
        assert!(
            matches!(gw_q8.kind, GpuWeightKind::PackedQ8_0 { .. }),
            "expected PackedQ8_0 for decoder weight"
        );

        for rows in [1usize, 2, 5, 13, 16, 35] {
            let x: Vec<f32> = (0..rows * k).map(|i| ((i as f32) * 0.023).cos()).collect();
            let init_res: Vec<f32> = (0..rows * n)
                .map(|i| ((i as f32) * 0.031).sin() * 0.4)
                .collect();
            let x_h = client.create_from_slice(f32::as_bytes(&x));

            // Q4_0 exact match against CPU Q4_0 dequantized linear
            let mut y_q4_cpu = vec![0.0f32; rows * n];
            cpu.linear(&x, rows, &w_q4, &mut y_q4_cpu).unwrap();
            let y_h = client.empty(rows * n * 4);
            launch_linear_dev(client, &x_h, rows, &gw_q4, &y_h, &zero_bias, false, 1.0);
            let y_q4_gpu = read_f32(y_h, rows * n);
            assert_all_close(
                &format!("packed_q4_0({rows}x{k}->{n})"),
                &y_q4_cpu,
                &y_q4_gpu,
                1e-3,
            );

            // Q4_0 with residual add (res_scale = 0.5 when rows > 1, 1.0 when rows == 1)
            let rs = if rows == 1 { 1.0f32 } else { 0.5f32 };
            let y_res_cpu: Vec<f32> = init_res
                .iter()
                .zip(y_q4_cpu.iter())
                .map(|(r, y)| r + rs * y)
                .collect();
            let y_res_h = client.create_from_slice(f32::as_bytes(&init_res));
            launch_linear_dev(client, &x_h, rows, &gw_q4, &y_res_h, &zero_bias, true, rs);
            let y_res_gpu = read_f32(y_res_h, rows * n);
            assert_all_close(
                &format!("packed_q4_0_res({rows}x{k}->{n})"),
                &y_res_cpu,
                &y_res_gpu,
                1e-3,
            );

            // Q8_0 small-M plane GEMM exact match against CPU Q8_0 linear
            if (2..=16).contains(&rows) {
                let mut y_q8_cpu = vec![0.0f32; rows * n];
                cpu.linear(&x, rows, &w_q8, &mut y_q8_cpu).unwrap();
                let y8_h = client.empty(rows * n * 4);
                launch_linear_dev(client, &x_h, rows, &gw_q8, &y8_h, &zero_bias, false, 1.0);
                let y_q8_gpu = read_f32(y8_h, rows * n);
                assert_all_close(
                    &format!("small_m_q8_0({rows}x{k}->{n})"),
                    &y_q8_cpu,
                    &y_q8_gpu,
                    1e-3,
                );
            }
        }
    }

    // 2. Fused Q4_0 SwiGLU GEMV (rows == 1)
    if let Some(ps) = fixed_plane_size(client) {
        let (k, n) = (1024usize, 131usize);
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.021).sin()).collect();
        let wg_f: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.017).cos() * 0.25)
            .collect();
        let wu_f: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.029).sin() * 0.25)
            .collect();
        let wg = LinearWeight::from_f32(n, k, wg_f, None)
            .unwrap()
            .quantize_q4_0()
            .unwrap();
        let wu = LinearWeight::from_f32(n, k, wu_f, None)
            .unwrap()
            .quantize_q4_0()
            .unwrap();
        let mut g_cpu = vec![0.0f32; n];
        let mut u_cpu = vec![0.0f32; n];
        let mut out_cpu = vec![0.0f32; n];
        cpu.linear(&x, 1, &wg, &mut g_cpu).unwrap();
        cpu.linear(&x, 1, &wu, &mut u_cpu).unwrap();
        cpu.swiglu(&g_cpu, &u_cpu, &mut out_cpu).unwrap();

        let gwg =
            GpuWeight::upload_with_policy(client, &wg, GpuQuantPolicy::HybridF16EncQ4Dec, true)
                .unwrap();
        let gwu =
            GpuWeight::upload_with_policy(client, &wu, GpuQuantPolicy::HybridF16EncQ4Dec, true)
                .unwrap();
        let (
            GpuWeightKind::PackedQ4_0 {
                scales: gs,
                qs_u32: gq,
            },
            GpuWeightKind::PackedQ4_0 {
                scales: us,
                qs_u32: uq,
            },
        ) = (&gwg.kind, &gwu.kind)
        else {
            panic!("expected PackedQ4_0 weights");
        };
        let x_h = client.create_from_slice(f32::as_bytes(&x));
        let out_h = client.empty(n * 4);
        unsafe {
            gemv_q4_0_vec2_swiglu_plane_kernel::launch_unchecked(
                client,
                CubeCount::Static(n.div_ceil(2) as u32, 1, 1),
                CubeDim::new_1d(ps),
                BufferArg::from_raw_parts(x_h, k / 4),
                BufferArg::from_raw_parts(gs.clone(), n * (k / 32)),
                BufferArg::from_raw_parts(gq.clone(), n * (k / 16)),
                BufferArg::from_raw_parts(zero_bias.clone(), 1),
                BufferArg::from_raw_parts(us.clone(), n * (k / 32)),
                BufferArg::from_raw_parts(uq.clone(), n * (k / 16)),
                BufferArg::from_raw_parts(zero_bias.clone(), 1),
                BufferArg::from_raw_parts(out_h.clone(), n),
                k as u32,
                n as u32,
                0u32,
                ps,
            );
        }
        let out_gpu = read_f32(out_h, n);
        assert_all_close("gemv_q4_0_swiglu", &out_cpu, &out_gpu, 1e-3);
    }

    // 3. PackedQ4_0 GPU embedding lookup matches CPU row_to_f32 bit-for-bit (< 1e-5)
    {
        let (vocab, h) = (64usize, 128usize);
        let wf: Vec<f32> = (0..vocab * h)
            .map(|i| ((i as f32) * 0.037).sin() * 0.8)
            .collect();
        let w_q4 = LinearWeight::from_f32(vocab, h, wf, None)
            .unwrap()
            .quantize_q4_0()
            .unwrap();
        let gw_q4 =
            GpuWeight::upload_with_policy(client, &w_q4, GpuQuantPolicy::HybridF16EncQ4Dec, true)
                .unwrap();
        let GpuWeightKind::PackedQ4_0 { scales, qs_u32 } = &gw_q4.kind else {
            panic!("expected PackedQ4_0");
        };
        let ids = [0u32, 7, 31, 63, 12];
        let mut expected = vec![0.0f32; ids.len() * h];
        for (ri, &id) in ids.iter().enumerate() {
            w_q4.row_to_f32(id as usize, &mut expected[ri * h..(ri + 1) * h])
                .unwrap();
        }
        let ids_h = client.create_from_slice(u32::as_bytes(&ids));
        let out_h = client.empty(ids.len() * h * 4);
        let cnt = calculate_cube_count_elemwise(client, ids.len() * h, CubeDim::new_1d(256));
        unsafe {
            embed_lookup_q4_0_dev_kernel::launch_unchecked(
                client,
                cnt,
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(scales.clone(), vocab * (h / 32)),
                BufferArg::from_raw_parts(qs_u32.clone(), vocab * (h / 8)),
                BufferArg::from_raw_parts(ids_h, ids.len()),
                BufferArg::from_raw_parts(out_h.clone(), ids.len() * h),
                (ids.len() * h) as u32,
                h as u32,
            );
        }
        let got = read_f32(out_h, ids.len() * h);
        assert_all_close("embed_lookup_q4_0", &expected, &got, 1e-5);
    }

    // 4. Multi-row argmax_rows_dev_kernel (including exact lowest-ID tie breaking)
    {
        let (rows, vocab) = (7usize, 519usize);
        let mut logits = vec![-10.0f32; rows * vocab];
        let expected_ids = [0u32, 518, 255, 256, 17, 100, 42];
        for (r, &target) in expected_ids.iter().enumerate() {
            logits[r * vocab + target as usize] = 3.5;
            // Insert equal tie at a higher index to verify deterministic lowest-ID wins.
            if (target as usize) + 1 < vocab {
                logits[r * vocab + target as usize + 1] = 3.5;
            }
        }
        let logits_h = client.create_from_slice(f32::as_bytes(&logits));
        let out_ids_h = client.empty(rows * 4);
        let out_vals_h = client.empty(rows * 4);
        unsafe {
            argmax_rows_dev_kernel::launch_unchecked(
                client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(logits_h, rows * vocab),
                BufferArg::from_raw_parts(out_ids_h.clone(), rows),
                BufferArg::from_raw_parts(out_vals_h.clone(), rows),
                vocab as u32,
                128u32,
                f32::NEG_INFINITY,
                256usize,
            );
        }
        let both = client.read(vec![out_ids_h, out_vals_h]).unwrap();
        let got_ids = u32::from_bytes(&both[0]);
        let got_vals = f32::from_bytes(&both[1]);
        assert_eq!(&got_ids[..rows], &expected_ids);
        for &v in &got_vals[..rows] {
            assert!((v - 3.5).abs() < 1e-6);
        }
    }

    // 5. Small-M PackedF16 verification GEMM (`gemm_f16_4row_mplane_kernel`) keeps
    // `f32` activations + `f32` accumulation across 1/2/4-plane batch sizes.
    {
        let (k, n) = (128usize, 67usize);
        let wf: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.029).sin() * 0.6)
            .collect();
        let mut f16_bytes = Vec::with_capacity(wf.len() * 2);
        for &v in &wf {
            f16_bytes.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
        }
        let w = LinearWeight::from_view(
            starling_engine::tensor::TensorView {
                dtype: Dtype::F16,
                shape: &[n, k],
                data: &f16_bytes,
            },
            None,
        )
        .unwrap();
        let ref_f16 = LinearWeight::from_f32(
            n,
            k,
            wf.iter()
                .map(|&v| half::f16::from_f32(v).to_f32())
                .collect(),
            None,
        )
        .unwrap();
        let gw_f16 = GpuWeight::upload_with_policy(client, &w, GpuQuantPolicy::F16, true).unwrap();
        assert!(matches!(
            gw_f16.kind,
            GpuWeightKind::PackedF16(_) | GpuWeightKind::PackedBf16(_)
        ));
        for rows in [1usize, 2, 4, 7, 13, 16] {
            // Include large activations (`~250.0`) so any accidental `f16` rounding of `x`
            // (`f16` ULP = 0.25) or 16-tap partial sums (`f16` ULP = 2.0) would cause > 5.0
            // error, while `f32` accumulation stays within ~1e-2 (a few f32 ULPs at ~1e4).
            let x: Vec<f32> = (0..rows * k)
                .map(|i| ((i as f32) * 0.017).cos() * 250.0)
                .collect();
            let mut y_f16w_f32acc = vec![0.0f32; rows * n];
            cpu.linear(&x, rows, &ref_f16, &mut y_f16w_f32acc).unwrap();
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            let y_h = client.empty(rows * n * 4);
            launch_linear_dev(client, &x_h, rows, &gw_f16, &y_h, &zero_bias, false, 1.0);
            let y_gpu = read_f32(y_h, rows * n);
            assert_all_close(
                &format!("gemm_f16_4row_mplane(rows={rows})"),
                &y_f16w_f32acc,
                &y_gpu,
                2e-2,
            );
            // Also verify batch row 0 matches single-row GPU GEMV (`rows=1`).
            if rows > 1 {
                let x0_h = client.create_from_slice(f32::as_bytes(&x[..k]));
                let y0_h = client.empty(n * 4);
                launch_linear_dev(client, &x0_h, 1, &gw_f16, &y0_h, &zero_bias, false, 1.0);
                let y0_gpu = read_f32(y0_h, n);
                assert_all_close(
                    &format!("gemm_f16_4row_mplane_vs_gemv(rows={rows})"),
                    &y0_gpu,
                    &y_gpu[..n],
                    2e-2,
                );
            }
        }
    }
}
