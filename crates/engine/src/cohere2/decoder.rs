//! Autoregressive GQA cross-attention Transformer decoder for Cohere Transcribe 2.
//!
//! Features:
//! - Precomputed cross-attention K (after `k_norm`) & V per utterance
//! - Persistent self-attention KV cache grown in-place with zero quadratic recomputation
//! - Reusable request-local scratch buffers (zero per-token heap churn)
//! - Per-head QK RMSNorm + NeoX RoPE (self-attention)
//! - Tied `lm_head = dec.embed.weight`
//! - Cooperative [`CancelToken`] checked on every decode step
//! - NaN-safe argmax detection

use crate::backend::ComputeBackend;
use crate::tensor::LinearWeight;
use crate::{CancelToken, EngineError, Result};

/// Hyperparameters for the Cohere2 decoder (4 layers in 450M-nano, 8 in 2B).
#[derive(Debug, Clone)]
pub struct DecoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_length: usize,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            vocab_size: 16_384,
            hidden_size: 1024,
            num_layers: 4,
            num_heads: 8,
            num_kv_heads: 4,
            head_dim: 128,
            intermediate_size: 3072,
            max_position_embeddings: 4096,
            rms_norm_eps: 2.441_406_3e-10,
            rope_theta: 10_000.0,
            max_length: 512,
        }
    }
}

/// One Cohere2 decoder Transformer layer (all projections bias-free).
pub struct DecoderLayer {
    pub self_norm: Vec<f32>,
    pub self_q: LinearWeight,
    pub self_k: LinearWeight,
    pub self_v: LinearWeight,
    pub self_o: LinearWeight,
    pub self_q_norm: Vec<f32>,
    pub self_k_norm: Vec<f32>,

    pub cross_norm: Vec<f32>,
    pub cross_q: LinearWeight,
    pub cross_k: LinearWeight,
    pub cross_v: LinearWeight,
    pub cross_o: LinearWeight,
    pub cross_q_norm: Vec<f32>,
    pub cross_k_norm: Vec<f32>,

    pub ffn_norm: Vec<f32>,
    pub ffn_gate: LinearWeight,
    pub ffn_up: LinearWeight,
    pub ffn_down: LinearWeight,
}

/// Complete Cohere2 autoregressive decoder stack.
pub struct Cohere2Decoder {
    pub config: DecoderConfig,
    /// Shared token embedding and tied `lm_head` `[vocab_size, hidden_size]`.
    pub embed: LinearWeight,
    pub layers: Vec<DecoderLayer>,
    pub final_norm: Vec<f32>,
}

struct KvPair {
    k: Vec<f32>,
    v: Vec<f32>,
}

struct DecoderScratch {
    dh: Vec<f32>,
    u: Vec<f32>,
    q: Vec<f32>,
    qn: Vec<f32>,
    k: Vec<f32>,
    kn: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    proj_o: Vec<f32>,
    g: Vec<f32>,
    fup: Vec<f32>,
    fact: Vec<f32>,
    last_normed: Vec<f32>,
    logits: Vec<f32>,
}

impl DecoderScratch {
    fn new(max_l: usize, h_dec: usize, kv_dim: usize, inter: usize, vocab: usize) -> Self {
        Self {
            dh: Vec::with_capacity(max_l * h_dec),
            u: Vec::with_capacity(max_l * h_dec),
            q: Vec::with_capacity(max_l * h_dec),
            qn: Vec::with_capacity(max_l * h_dec),
            k: Vec::with_capacity(max_l * kv_dim),
            kn: Vec::with_capacity(max_l * kv_dim),
            v: Vec::with_capacity(max_l * kv_dim),
            attn: Vec::with_capacity(max_l * h_dec),
            proj_o: Vec::with_capacity(max_l * h_dec),
            g: Vec::with_capacity(max_l * inter),
            fup: Vec::with_capacity(max_l * inter),
            fact: Vec::with_capacity(max_l * inter),
            last_normed: vec![0.0; h_dec],
            logits: vec![0.0; vocab],
        }
    }

    fn resize_for(&mut self, l: usize, h_dec: usize, kv_dim: usize, inter: usize) {
        self.dh.resize(l * h_dec, 0.0);
        self.u.resize(l * h_dec, 0.0);
        self.q.resize(l * h_dec, 0.0);
        self.qn.resize(l * h_dec, 0.0);
        self.k.resize(l * kv_dim, 0.0);
        self.kn.resize(l * kv_dim, 0.0);
        self.v.resize(l * kv_dim, 0.0);
        self.attn.resize(l * h_dec, 0.0);
        self.proj_o.resize(l * h_dec, 0.0);
        self.g.resize(l * inter, 0.0);
        self.fup.resize(l * inter, 0.0);
        self.fact.resize(l * inter, 0.0);
    }
}

impl Cohere2Decoder {
    /// Runs prompt prefill followed by greedy autoregressive decoding until `eos_id`
    /// or `max_length`. Set `capture_first_logits = true` only when verifying golden logits.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_greedy(
        &self,
        backend: &dyn ComputeBackend,
        enc_proj: &[f32],
        t_enc: usize,
        valid_enc: usize,
        prompt_ids: &[i32],
        eos_id: i32,
        capture_first_logits: bool,
        cancel: &CancelToken,
    ) -> Result<(Vec<i32>, Option<Vec<f32>>)> {
        let cfg = &self.config;
        if prompt_ids.is_empty() || t_enc == 0 {
            return Err(EngineError::InvalidInput(
                "decoder received empty prompt or encoder output".into(),
            ));
        }

        let h_dec = cfg.hidden_size;
        let n_heads = cfg.num_heads;
        let n_kv = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let kv_dim = n_kv * head_dim;
        let inter = cfg.intermediate_size;
        let eps = cfg.rms_norm_eps;
        let theta = cfg.rope_theta;

        // 1. Precompute cross-attention K (after k_norm) and V once per utterance.
        let mut cross_kv: Vec<KvPair> = Vec::with_capacity(cfg.num_layers);
        let mut ck_raw = vec![0.0f32; t_enc * h_dec];
        for layer in &self.layers {
            cancel.check()?;
            let mut ck = vec![0.0f32; t_enc * h_dec];
            let mut cv = vec![0.0f32; t_enc * h_dec];
            backend.linear(enc_proj, t_enc, &layer.cross_k, &mut ck_raw)?;
            backend.rms_norm(
                &ck_raw,
                t_enc * n_heads,
                head_dim,
                &layer.cross_k_norm,
                eps,
                &mut ck,
            )?;
            backend.linear(enc_proj, t_enc, &layer.cross_v, &mut cv)?;
            cross_kv.push(KvPair { k: ck, v: cv });
        }

        // 2. Preallocate persistent self-KV buffers and reusable scratch workspace.
        let max_len = cfg.max_length;
        let mut self_kv: Vec<KvPair> = (0..cfg.num_layers)
            .map(|_| KvPair {
                k: Vec::with_capacity(max_len * kv_dim),
                v: Vec::with_capacity(max_len * kv_dim),
            })
            .collect();
        let mut sc = DecoderScratch::new(prompt_ids.len(), h_dec, kv_dim, inter, cfg.vocab_size);

        let step = |token_ids: &[i32],
                    pos_offset: usize,
                    self_kv: &mut [KvPair],
                    sc: &mut DecoderScratch|
         -> Result<()> {
            let l = token_ids.len();
            sc.resize_for(l, h_dec, kv_dim, inter);
            for (ti, &id) in token_ids.iter().enumerate() {
                if id < 0 || id as usize >= cfg.vocab_size {
                    return Err(EngineError::InvalidInput(format!(
                        "token id {id} out of range (vocab {})",
                        cfg.vocab_size
                    )));
                }
                self.embed
                    .row_to_f32(id as usize, &mut sc.dh[ti * h_dec..(ti + 1) * h_dec])?;
            }

            for (li, layer) in self.layers.iter().enumerate() {
                // Self-attention (GQA + QK RMSNorm + NeoX RoPE + KV cache append)
                backend.rms_norm(&sc.dh, l, h_dec, &layer.self_norm, eps, &mut sc.u)?;
                backend.linear(&sc.u, l, &layer.self_q, &mut sc.q)?;
                backend.linear(&sc.u, l, &layer.self_k, &mut sc.k)?;
                backend.linear(&sc.u, l, &layer.self_v, &mut sc.v)?;
                backend.rms_norm(
                    &sc.q,
                    l * n_heads,
                    head_dim,
                    &layer.self_q_norm,
                    eps,
                    &mut sc.qn,
                )?;
                backend.rms_norm(
                    &sc.k,
                    l * n_kv,
                    head_dim,
                    &layer.self_k_norm,
                    eps,
                    &mut sc.kn,
                )?;
                backend.rope_neox(&mut sc.qn, l, n_heads, head_dim, pos_offset, theta)?;
                backend.rope_neox(&mut sc.kn, l, n_kv, head_dim, pos_offset, theta)?;

                self_kv[li].k.extend_from_slice(&sc.kn);
                self_kv[li].v.extend_from_slice(&sc.v);
                let s_tot = self_kv[li].k.len() / kv_dim;

                backend.attention_gqa(
                    &sc.qn,
                    &self_kv[li].k,
                    &self_kv[li].v,
                    l,
                    s_tot,
                    n_heads,
                    n_kv,
                    head_dim,
                    l > 1,
                    pos_offset,
                    None,
                    &mut sc.attn,
                )?;
                backend.linear(&sc.attn, l, &layer.self_o, &mut sc.proj_o)?;
                for (dst, &src) in sc.dh.iter_mut().zip(sc.proj_o.iter()) {
                    *dst += src;
                }

                // Cross-attention over precomputed encoder K/V
                backend.rms_norm(&sc.dh, l, h_dec, &layer.cross_norm, eps, &mut sc.u)?;
                backend.linear(&sc.u, l, &layer.cross_q, &mut sc.q)?;
                backend.rms_norm(
                    &sc.q,
                    l * n_heads,
                    head_dim,
                    &layer.cross_q_norm,
                    eps,
                    &mut sc.qn,
                )?;
                backend.attention_gqa(
                    &sc.qn,
                    &cross_kv[li].k,
                    &cross_kv[li].v,
                    l,
                    t_enc,
                    n_heads,
                    n_heads,
                    head_dim,
                    false,
                    0,
                    Some(valid_enc),
                    &mut sc.attn,
                )?;
                backend.linear(&sc.attn, l, &layer.cross_o, &mut sc.proj_o)?;
                for (dst, &src) in sc.dh.iter_mut().zip(sc.proj_o.iter()) {
                    *dst += src;
                }

                // SwiGLU MLP
                backend.rms_norm(&sc.dh, l, h_dec, &layer.ffn_norm, eps, &mut sc.u)?;
                backend.linear(&sc.u, l, &layer.ffn_gate, &mut sc.g)?;
                backend.linear(&sc.u, l, &layer.ffn_up, &mut sc.fup)?;
                backend.swiglu(&sc.g, &sc.fup, &mut sc.fact)?;
                backend.linear(&sc.fact, l, &layer.ffn_down, &mut sc.proj_o)?;
                for (dst, &src) in sc.dh.iter_mut().zip(sc.proj_o.iter()) {
                    *dst += src;
                }
            }

            let last_src = &sc.dh[(l - 1) * h_dec..l * h_dec];
            backend.rms_norm(
                last_src,
                1,
                h_dec,
                &self.final_norm,
                eps,
                &mut sc.last_normed,
            )?;
            backend.linear(&sc.last_normed, 1, &self.embed, &mut sc.logits)
        };

        cancel.check()?;
        step(prompt_ids, 0, &mut self_kv, &mut sc)?;
        let first_logits = capture_first_logits.then(|| sc.logits.clone());

        let mut generated = Vec::new();
        let mut pos = prompt_ids.len();
        let max_new = max_len.saturating_sub(pos);

        for _ in 0..max_new {
            cancel.check()?;
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &val) in sc.logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = i;
                }
            }
            if !best_val.is_finite() {
                return Err(EngineError::Backend {
                    backend: backend.device_name().into(),
                    message: "decoder produced non-finite logits".into(),
                });
            }
            if best_id as i32 == eos_id {
                break;
            }
            generated.push(best_id as i32);
            if pos + 1 >= max_len {
                break;
            }
            step(&[best_id as i32], pos, &mut self_kv, &mut sc)?;
            pos += 1;
        }

        Ok((generated, first_logits))
    }
}
