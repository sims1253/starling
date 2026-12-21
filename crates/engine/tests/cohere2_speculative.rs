//! Parity tests for Cohere Transcribe 2 batched speculative verification
//! (`Cohere2Decoder::decode_speculative`) and CTC self-drafting
//! (`collapse_ctc_to_decoder_ids` + `CtcCopyDrafter`).
//! Mirrors `cpp/tests/cohere2_speculative_test.cpp`.

use starling_engine::backend::CpuSimdBackend;
use starling_engine::cohere2::ctc_draft::{CtcCopyDrafter, collapse_ctc_to_decoder_ids};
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

fn tiny_decoder(max_length: usize) -> Cohere2Decoder {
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
    let embed = make_linear(&mut seed, cfg.vocab_size, cfg.hidden_size, 0.3);
    let final_norm = make_vec(&mut seed, cfg.hidden_size, 0.1, 1.0);
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let layers = (0..cfg.num_layers)
        .map(|_| DecoderLayer {
            self_norm: make_vec(&mut seed, cfg.hidden_size, 0.1, 1.0),
            self_q: make_linear(&mut seed, cfg.hidden_size, cfg.hidden_size, 0.2),
            self_k: make_linear(&mut seed, kv_dim, cfg.hidden_size, 0.2),
            self_v: make_linear(&mut seed, kv_dim, cfg.hidden_size, 0.2),
            self_o: make_linear(&mut seed, cfg.hidden_size, cfg.hidden_size, 0.2),
            self_q_norm: make_vec(&mut seed, cfg.head_dim, 0.1, 1.0),
            self_k_norm: make_vec(&mut seed, cfg.head_dim, 0.1, 1.0),
            cross_norm: make_vec(&mut seed, cfg.hidden_size, 0.1, 1.0),
            cross_q: make_linear(&mut seed, cfg.hidden_size, cfg.hidden_size, 0.2),
            cross_k: make_linear(&mut seed, cfg.hidden_size, cfg.hidden_size, 0.2),
            cross_v: make_linear(&mut seed, cfg.hidden_size, cfg.hidden_size, 0.2),
            cross_o: make_linear(&mut seed, cfg.hidden_size, cfg.hidden_size, 0.2),
            cross_q_norm: make_vec(&mut seed, cfg.head_dim, 0.1, 1.0),
            cross_k_norm: make_vec(&mut seed, cfg.head_dim, 0.1, 1.0),
            ffn_norm: make_vec(&mut seed, cfg.hidden_size, 0.1, 1.0),
            ffn_gate: make_linear(&mut seed, cfg.intermediate_size, cfg.hidden_size, 0.2),
            ffn_up: make_linear(&mut seed, cfg.intermediate_size, cfg.hidden_size, 0.2),
            ffn_down: make_linear(&mut seed, cfg.hidden_size, cfg.intermediate_size, 0.2),
        })
        .collect();
    Cohere2Decoder {
        config: cfg,
        embed,
        layers,
        final_norm,
    }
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

    // 1. CTC collapse unit test.
    let align_to_dec = [-1, 10, 20, -1, 30];
    let frames = [0, 0, 1, 1, 0, 2, 2, 2, 3, 4, 4, 0, 1];
    assert_eq!(
        collapse_ctc_to_decoder_ids(&frames, 0, &align_to_dec),
        vec![10, 20, 30, 10]
    );

    // 2. Perfect oracle draft: 100% acceptance, strictly fewer steps, bit-exact.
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

    // 5. CtcCopyDrafter with spurious inserted token re-syncs and matches greedy.
    {
        let mut ctc_source = greedy.clone();
        if ctc_source.len() > 3 {
            ctc_source.insert(2, 12);
        }
        let mut drafter = CtcCopyDrafter::with_defaults(ctc_source);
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
