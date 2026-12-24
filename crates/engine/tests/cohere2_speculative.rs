//! Parity tests for Cohere Transcribe 2 batched speculative verification
//! (`Cohere2Decoder::decode_speculative`) and CTC self-drafting (`CopyDrafter`).
//! Mirrors `cpp/tests/cohere2_speculative_test.cpp`.

use starling_engine::backend::CpuSimdBackend;
use starling_engine::cohere2::ctc_draft::CopyDrafter;
use starling_engine::cohere2::decoder::{
    Cohere2Decoder, DecoderConfig, DecoderLayer, SpeculativeOptions,
};
use starling_engine::cohere2::tokenizer::Cohere2Tokenizer;
use starling_engine::loader::{GgufFile, GgufValue};
use starling_engine::tensor::{Dtype, LinearWeight};
use starling_engine::{CancelToken, EngineError};

fn make_vec(seed: &mut usize, n: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let s = *seed as f32;
            *seed += 1;
            bias + scale * (s * 0.371 + (i as f32) * 0.113).sin()
        })
        .collect()
}

fn make_linear(seed: &mut usize, out_f: usize, in_f: usize, scale: f32) -> LinearWeight {
    LinearWeight::from_f32(out_f, in_f, make_vec(seed, out_f * in_f, scale, 0.0), None).unwrap()
}

#[cfg(any(
    feature = "wgpu",
    feature = "vulkan",
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "cubecl-cpu"
))]
fn make_linear_bf16(seed: &mut usize, out_f: usize, in_f: usize, scale: f32) -> LinearWeight {
    let vals = make_vec(seed, out_f * in_f, scale, 0.0);
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        bytes.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
    }
    LinearWeight::from_view(
        starling_engine::tensor::TensorView {
            dtype: Dtype::Bf16,
            shape: &[out_f, in_f],
            data: &bytes,
        },
        None,
    )
    .unwrap()
}

fn tiny_decoder_with(
    max_length: usize,
    mk_lin: fn(&mut usize, usize, usize, f32) -> LinearWeight,
) -> Cohere2Decoder {
    let cfg = DecoderConfig {
        vocab_size: 64,
        hidden_size: 32,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 8,
        intermediate_size: 64,
        max_position_embeddings: 64,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        max_length,
    };
    let mut seed = 1usize;
    let embed = mk_lin(&mut seed, cfg.vocab_size, cfg.hidden_size, 0.3);
    let final_norm = make_vec(&mut seed, cfg.hidden_size, 0.1, 1.0);
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let layers = (0..cfg.num_layers)
        .map(|_| DecoderLayer {
            self_norm: make_vec(&mut seed, cfg.hidden_size, 0.1, 1.0),
            self_q: mk_lin(&mut seed, cfg.hidden_size, cfg.hidden_size, 0.2),
            self_k: mk_lin(&mut seed, kv_dim, cfg.hidden_size, 0.2),
            self_v: mk_lin(&mut seed, kv_dim, cfg.hidden_size, 0.2),
            self_o: mk_lin(&mut seed, cfg.hidden_size, cfg.hidden_size, 0.2),
            self_q_norm: make_vec(&mut seed, cfg.head_dim, 0.1, 1.0),
            self_k_norm: make_vec(&mut seed, cfg.head_dim, 0.1, 1.0),
            cross_norm: make_vec(&mut seed, cfg.hidden_size, 0.1, 1.0),
            cross_q: mk_lin(&mut seed, cfg.hidden_size, cfg.hidden_size, 0.2),
            cross_k: mk_lin(&mut seed, cfg.hidden_size, cfg.hidden_size, 0.2),
            cross_v: mk_lin(&mut seed, cfg.hidden_size, cfg.hidden_size, 0.2),
            cross_o: mk_lin(&mut seed, cfg.hidden_size, cfg.hidden_size, 0.2),
            cross_q_norm: make_vec(&mut seed, cfg.head_dim, 0.1, 1.0),
            cross_k_norm: make_vec(&mut seed, cfg.head_dim, 0.1, 1.0),
            ffn_norm: make_vec(&mut seed, cfg.hidden_size, 0.1, 1.0),
            ffn_gate: mk_lin(&mut seed, cfg.intermediate_size, cfg.hidden_size, 0.2),
            ffn_up: mk_lin(&mut seed, cfg.intermediate_size, cfg.hidden_size, 0.2),
            ffn_down: mk_lin(&mut seed, cfg.hidden_size, cfg.intermediate_size, 0.2),
        })
        .collect();
    Cohere2Decoder {
        config: cfg,
        embed,
        layers,
        final_norm,
    }
}

fn tiny_decoder(max_length: usize) -> Cohere2Decoder {
    tiny_decoder_with(max_length, make_linear)
}

#[cfg(any(
    feature = "wgpu",
    feature = "vulkan",
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "cubecl-cpu"
))]
fn tiny_decoder_bf16(max_length: usize) -> Cohere2Decoder {
    tiny_decoder_with(max_length, make_linear_bf16)
}

fn tiny_enc_proj(t_enc: usize, h_dec: usize) -> Vec<f32> {
    (0..t_enc * h_dec)
        .map(|i| 0.4 * ((i as f32) * 0.217).cos())
        .collect()
}

#[test]
fn speculative_verifier_matches_greedy_across_draft_modes() {
    let cpu = CpuSimdBackend::new();
    let dec = tiny_decoder(24);
    let t_enc = 10;
    let valid_enc = 8; // Exercise encoder padding mask too.
    let enc_proj = tiny_enc_proj(t_enc, dec.config.hidden_size);
    let prompt = vec![3, 4, 2, 5, 7, 9];
    let eos_id = 1;
    let cancel = CancelToken::new();

    let (greedy, _) = dec
        .decode_greedy(
            &cpu, &enc_proj, t_enc, valid_enc, &prompt, eos_id, false, &cancel,
        )
        .unwrap();
    assert!(!greedy.is_empty(), "greedy decoder must produce tokens");

    // 1. Perfect oracle draft: 100% acceptance, strictly fewer steps, bit-exact.
    {
        let mut propose = |prefix: &[i32], cap: usize| {
            let off = prefix.len().min(greedy.len());
            let n = cap.min(greedy.len() - off);
            greedy[off..off + n].to_vec()
        };
        let mut spec = SpeculativeOptions {
            max_draft: 4,
            propose: &mut propose,
        };
        let (out, stats) = dec
            .decode_speculative(
                &cpu, &enc_proj, t_enc, valid_enc, &prompt, eos_id, &mut spec, &cancel,
            )
            .unwrap();
        assert_eq!(out, greedy);
        assert!(stats.proposed > 0 && stats.accepted == stats.proposed);
        assert!(stats.verify_steps < greedy.len());
    }

    // 3. Corrupted draft (every 2nd token wrong): rejection + exact recovery.
    {
        let vocab = dec.config.vocab_size as i32;
        let mut propose = |prefix: &[i32], cap: usize| {
            let off = prefix.len().min(greedy.len());
            let n = cap.min(greedy.len() - off);
            let mut d = greedy[off..off + n].to_vec();
            if d.len() >= 2 {
                d[1] = (d[1] + 7) % vocab;
            }
            d
        };
        let mut spec = SpeculativeOptions {
            max_draft: 4,
            propose: &mut propose,
        };
        let (out, stats) = dec
            .decode_speculative(
                &cpu, &enc_proj, t_enc, valid_enc, &prompt, eos_id, &mut spec, &cancel,
            )
            .unwrap();
        assert_eq!(out, greedy);
        assert!(stats.accepted < stats.proposed);
    }

    // 4. Empty draft: falls back cleanly to single-token steps.
    {
        let mut propose = |_: &[i32], _: usize| Vec::new();
        let mut spec = SpeculativeOptions {
            max_draft: 4,
            propose: &mut propose,
        };
        let (out, stats) = dec
            .decode_speculative(
                &cpu, &enc_proj, t_enc, valid_enc, &prompt, eos_id, &mut spec, &cancel,
            )
            .unwrap();
        assert_eq!(out, greedy);
        assert_eq!(stats.verify_steps, 0);
        assert!(stats.single_steps > 0);
    }

    // 4. CopyDrafter with spurious inserted token re-syncs and matches greedy.
    {
        let mut ctc_source = greedy.clone();
        if ctc_source.len() > 3 {
            ctc_source.insert(2, 12);
        }
        let mut drafter = CopyDrafter::with_ctc_defaults(ctc_source);
        let mut propose = |prefix: &[i32], cap: usize| drafter.propose(prefix, cap);
        let mut spec = SpeculativeOptions {
            max_draft: 6,
            propose: &mut propose,
        };
        let (out, stats) = dec
            .decode_speculative(
                &cpu, &enc_proj, t_enc, valid_enc, &prompt, eos_id, &mut spec, &cancel,
            )
            .unwrap();
        assert_eq!(out, greedy);
        assert!(stats.accepted > 0);
    }

    // 6. Out-of-range draft IDs are filtered safely.
    {
        let mut propose = |_: &[i32], _: usize| vec![999_999, -5];
        let mut spec = SpeculativeOptions {
            max_draft: 4,
            propose: &mut propose,
        };
        let (out, _) = dec
            .decode_speculative(
                &cpu, &enc_proj, t_enc, valid_enc, &prompt, eos_id, &mut spec, &cancel,
            )
            .unwrap();
        assert_eq!(out, greedy);
    }

    // 7. Early EOS inside a speculative draft batch (both match and mismatch paths).
    if greedy.len() >= 4 {
        let mid_eos = greedy[2];
        // 7a. Draft proposes mid_eos inside batch (hits `hit_eos = true`).
        let mut propose = |prefix: &[i32], cap: usize| {
            let off = prefix.len().min(greedy.len());
            greedy[off..off + cap.min(greedy.len() - off)].to_vec()
        };
        let mut spec = SpeculativeOptions {
            max_draft: 4,
            propose: &mut propose,
        };
        let (out, stats) = dec
            .decode_speculative(
                &cpu, &enc_proj, t_enc, valid_enc, &prompt, mid_eos, &mut spec, &cancel,
            )
            .unwrap();
        assert_eq!(out, greedy[..2]);
        assert!(stats.verify_steps > 0);

        // 7b. Draft proposes wrong token where target is mid_eos (hits `next_tok = eos_id`).
        let vocab = dec.config.vocab_size as i32;
        let mut propose = |prefix: &[i32], cap: usize| {
            let off = prefix.len().min(greedy.len());
            let mut d = greedy[off..off + cap.min(greedy.len() - off)].to_vec();
            for tok in &mut d {
                if *tok == mid_eos {
                    *tok = (mid_eos + 1) % vocab;
                }
            }
            d
        };
        let mut spec = SpeculativeOptions {
            max_draft: 4,
            propose: &mut propose,
        };
        let (out, _) = dec
            .decode_speculative(
                &cpu, &enc_proj, t_enc, valid_enc, &prompt, mid_eos, &mut spec, &cancel,
            )
            .unwrap();
        assert_eq!(out, greedy[..2]);
    }

    // 8. Cancellation aborts cleanly.
    {
        let cancelled = CancelToken::new();
        cancelled.cancel();
        let mut propose = |_: &[i32], _: usize| Vec::new();
        let mut spec = SpeculativeOptions {
            max_draft: 4,
            propose: &mut propose,
        };
        let err = dec
            .decode_speculative(
                &cpu, &enc_proj, t_enc, valid_enc, &prompt, eos_id, &mut spec, &cancelled,
            )
            .unwrap_err();
        assert!(matches!(err, EngineError::Cancelled));
    }
}

#[test]
fn tokenizer_builds_align_to_decoder_mapping_from_gguf() {
    let bytes = GgufFile::encode_v3(
        &[
            (
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![
                    GgufValue::Str("<ctrl>".into()),
                    GgufValue::Str("▁hello".into()),
                    GgufValue::Str("world".into()),
                    GgufValue::Str("▁foo".into()),
                ]),
            ),
            (
                "tokenizer.ggml.token_type",
                GgufValue::Array(vec![
                    GgufValue::I64(3),
                    GgufValue::I64(1),
                    GgufValue::I64(1),
                    GgufValue::I64(1),
                ]),
            ),
            (
                "cohere2.align.tokens",
                GgufValue::Array(vec![
                    GgufValue::Str("▁".into()),
                    GgufValue::Str("<ctrl>".into()), // skipped control token
                    GgufValue::Str("▁hello".into()), // exact match -> 1
                    GgufValue::Str("foo".into()),    // fallback '▁' + foo -> 3
                    GgufValue::Str("world".into()),  // exact match -> 2
                    GgufValue::Str("missing".into()), // unmapped -> -1
                ]),
            ),
            ("cohere2.align.blank_id", GgufValue::U32(0)),
        ],
        &[("dummy", Dtype::F32, &[1], &[0, 0, 0, 0])],
    )
    .unwrap();
    let gguf = GgufFile::from_bytes(bytes).unwrap();
    let tok = Cohere2Tokenizer::from_gguf(&gguf, 4).unwrap();
    assert_eq!(tok.align_to_decoder, vec![-1, -1, 1, 3, 2, -1]);
}

#[test]
fn tokenizer_encode_for_draft_roundtrip_and_byte_fallback() {
    let tok = Cohere2Tokenizer {
        pieces: vec![
            "<ctrl>".into(),
            "▁hello".into(),
            "▁world".into(),
            ",".into(),
            "!".into(),
            "<0x3F>".into(), // '?'
        ],
        token_types: vec![3, 1, 1, 1, 1, 6],
        align_vocab: Default::default(),
        align_merge_rank: Default::default(),
        align_blank_id: 0,
        align_to_decoder: Vec::new(),
    };
    assert!(tok.encode_for_draft("   ").is_empty());
    let ids = tok.encode_for_draft("hello, world?!");
    assert_eq!(ids, vec![1, 3, 2, 5, 4]);
    let (decoded, _) = tok.decode_with_spans(&ids);
    assert_eq!(decoded, "hello, world?!");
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
fn gpu_speculative_verifier_matches_greedy_across_q8_and_q4() {
    use cubecl::prelude::CubeElement;
    use starling_engine::backend::gpu_session::{GpuCohere2Session, GpuWeight, GpuWeightKind};
    use starling_engine::backend::{GpuQuantPolicy, try_default_gpu};
    use starling_engine::conformer::{ConvSubsampler, FastConformerConfig, FastConformerEncoder};

    let Some(gpu) = try_default_gpu() else {
        eprintln!("SKIP: no GPU adapter available");
        return;
    };
    let client = gpu.cubecl_client().expect("cubecl client").clone();
    // Use BF16 weights (matching real checkpoints) so each GpuQuantPolicy actually uploads
    // PackedQ8_0, PackedQ4_0, PackedF16, and PackedBf16 rather than keeping F32.
    let dec = tiny_decoder_bf16(24);
    let h_dec = dec.config.hidden_size;
    let enc_cfg = FastConformerConfig {
        n_mels: 32,
        hidden_size: 32,
        num_layers: 0,
        num_heads: 4,
        head_dim: 8,
        intermediate_size: 64,
        conv_kernel_size: 5,
        subsampling_factor: 8,
        subsampling_conv_channels: 16,
        subsampling_conv_kernel_size: 3,
        subsampling_conv_stride: 2,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        ffn_residual_scale: 0.5,
    };
    let c = enc_cfg.subsampling_conv_channels;
    let dummy_sub = ConvSubsampler {
        channels: c,
        kernel: 3,
        stride: 2,
        conv0_w: vec![0.0; c * 9],
        conv0_b: vec![0.0; c],
        conv2_w: vec![0.0; c * 9],
        conv2_b: vec![0.0; c],
        conv3_w: vec![0.0; c * c],
        conv3_b: vec![0.0; c],
        conv5_w: vec![0.0; c * 9],
        conv5_b: vec![0.0; c],
        conv6_w: vec![0.0; c * c],
        conv6_b: vec![0.0; c],
        out: LinearWeight::from_f32(32, 32, vec![0.0; 32 * 32], None).unwrap(),
    };
    let dummy_enc = FastConformerEncoder {
        config: enc_cfg,
        subsampler: dummy_sub,
        layers: Vec::new(),
        final_norm: vec![1.0; 32],
    };
    let dummy_proj = LinearWeight::from_f32(h_dec, 32, vec![0.0; h_dec * 32], None).unwrap();

    let t_enc = 10usize;
    let valid_enc = 8usize;
    let enc_proj = tiny_enc_proj(t_enc, h_dec);
    let enc_proj_h = client.create_from_slice(f32::as_bytes(&enc_proj));
    let prompt = vec![3, 4, 2, 5, 7, 9];
    let eos_id = 1;
    let cancel = CancelToken::new();

    for policy in [
        GpuQuantPolicy::HybridF16EncQ8Dec,
        GpuQuantPolicy::HybridF16EncQ4Dec,
        GpuQuantPolicy::F16,
        GpuQuantPolicy::Bf16,
    ] {
        let probe = GpuWeight::upload_with_policy(&client, &dec.embed, policy, true)
            .expect("upload probe weight");
        match policy {
            GpuQuantPolicy::HybridF16EncQ8Dec => {
                assert!(matches!(probe.kind, GpuWeightKind::PackedQ8_0 { .. }))
            }
            GpuQuantPolicy::HybridF16EncQ4Dec => {
                assert!(matches!(probe.kind, GpuWeightKind::PackedQ4_0 { .. }))
            }
            GpuQuantPolicy::F16 => assert!(matches!(
                probe.kind,
                GpuWeightKind::PackedF16(_) | GpuWeightKind::PackedBf16(_)
            )),
            GpuQuantPolicy::Bf16 => assert!(matches!(probe.kind, GpuWeightKind::PackedBf16(_))),
            GpuQuantPolicy::AllQ8_0 => unreachable!(),
        }
        let session = GpuCohere2Session::upload(
            client.clone(),
            gpu.device_name().to_owned(),
            &dummy_enc,
            &dummy_proj,
            &dec,
            policy,
        )
        .expect("upload GPU session");

        let greedy = session
            .decode_greedy_dev(&enc_proj_h, t_enc, valid_enc, &prompt, eos_id, &cancel)
            .expect("gpu greedy");
        assert!(!greedy.is_empty());

        // 1. Perfect oracle draft: 100% accepted, strictly fewer steps, exact parity.
        // Use `max_draft = 20` (> 15) on `F16` too to verify batch clamping keeps
        // `PackedF16` on the `f32`-accumulating verification kernel.
        {
            let mut propose = |prefix: &[i32], cap: usize| {
                let off = prefix.len().min(greedy.len());
                greedy[off..off + cap.min(greedy.len() - off)].to_vec()
            };
            let mut spec = SpeculativeOptions {
                max_draft: if policy == GpuQuantPolicy::F16 { 20 } else { 6 },
                propose: &mut propose,
            };
            let (out, stats) = session
                .decode_speculative_dev(
                    &enc_proj_h,
                    t_enc,
                    valid_enc,
                    &prompt,
                    eos_id,
                    &mut spec,
                    &cancel,
                )
                .expect("gpu speculative oracle");
            assert_eq!(out, greedy, "oracle mismatch under {policy:?}");
            assert!(stats.proposed > 0 && stats.accepted == stats.proposed);
            assert!(stats.verify_steps < greedy.len());
        }

        // 2. Corrupted draft (every 2nd token wrong): O(1) KV rollback + exact parity.
        {
            let vocab = dec.config.vocab_size as i32;
            let mut propose = |prefix: &[i32], cap: usize| {
                let off = prefix.len().min(greedy.len());
                let mut d = greedy[off..off + cap.min(greedy.len() - off)].to_vec();
                if d.len() >= 2 {
                    d[1] = (d[1] + 11) % vocab;
                }
                d
            };
            let mut spec = SpeculativeOptions {
                max_draft: 5,
                propose: &mut propose,
            };
            let (out, stats) = session
                .decode_speculative_dev(
                    &enc_proj_h,
                    t_enc,
                    valid_enc,
                    &prompt,
                    eos_id,
                    &mut spec,
                    &cancel,
                )
                .expect("gpu speculative partial");
            assert_eq!(out, greedy, "partial draft mismatch under {policy:?}");
            assert!(stats.accepted < stats.proposed);
        }

        // 3. CopyDrafter with overlap defaults + wrong tail tokens.
        {
            let mut src = greedy.clone();
            if src.len() > 3 {
                src.insert(2, 19);
            }
            let mut drafter = CopyDrafter::with_overlap_defaults(src, 12);
            let mut propose = |prefix: &[i32], cap: usize| drafter.propose(prefix, cap);
            let mut spec = SpeculativeOptions {
                max_draft: 12,
                propose: &mut propose,
            };
            let (out, stats) = session
                .decode_speculative_dev(
                    &enc_proj_h,
                    t_enc,
                    valid_enc,
                    &prompt,
                    eos_id,
                    &mut spec,
                    &cancel,
                )
                .expect("gpu speculative overlap");
            assert_eq!(out, greedy, "overlap draft mismatch under {policy:?}");
            assert!(stats.accepted > 0);
        }

        // 4. Empty draft fallback matches greedy.
        {
            let mut propose = |_: &[i32], _: usize| Vec::new();
            let mut spec = SpeculativeOptions {
                max_draft: 4,
                propose: &mut propose,
            };
            let (out, stats) = session
                .decode_speculative_dev(
                    &enc_proj_h,
                    t_enc,
                    valid_enc,
                    &prompt,
                    eos_id,
                    &mut spec,
                    &cancel,
                )
                .expect("gpu speculative empty");
            assert_eq!(out, greedy, "empty draft mismatch under {policy:?}");
            assert_eq!(stats.verify_steps, 0);
            assert!(stats.single_steps > 0);
        }

        // 5. Early EOS inside draft batch.
        if greedy.len() >= 4 {
            let mid_eos = greedy[2];
            let mut propose = |prefix: &[i32], cap: usize| {
                let off = prefix.len().min(greedy.len());
                greedy[off..off + cap.min(greedy.len() - off)].to_vec()
            };
            let mut spec = SpeculativeOptions {
                max_draft: 6,
                propose: &mut propose,
            };
            let (out, _) = session
                .decode_speculative_dev(
                    &enc_proj_h,
                    t_enc,
                    valid_enc,
                    &prompt,
                    mid_eos,
                    &mut spec,
                    &cancel,
                )
                .expect("gpu speculative early eos");
            assert_eq!(out, greedy[..2], "early EOS mismatch under {policy:?}");
        }
    }
}
