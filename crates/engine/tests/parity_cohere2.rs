use starling_engine::audio::{FrontendConfig, MelFrontend, split_audio_chunks_energy};
use starling_engine::backend::{ComputeBackend, CpuSimdBackend, try_default_gpu};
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
    let (rows, k, n) = (24, 128, 320);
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
    assert_all_close("bf16 panel gemm", &y_ref, &y_bf16, 0.05);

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
    assert_all_close("f16 panel gemm", &y_ref, &y_f16, 0.01);

    let w_q8 = w_f32.quantize_q8_0().unwrap();
    let mut y_q8 = vec![0.0f32; rows * n];
    cpu.linear(&x, rows, &w_q8, &mut y_q8).unwrap();
    assert_all_close("q8_0 panel gemm", &y_ref, &y_q8, 0.05);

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
    assert_all_close("q4_0 panel gemm", &y_ref, &y_q4, 0.75);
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
