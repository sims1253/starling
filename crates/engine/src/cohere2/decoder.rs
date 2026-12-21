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

/// Options controlling batched K-token speculative verification in
/// [`Cohere2Decoder::decode_speculative`].
pub struct SpeculativeOptions<'a> {
    /// Maximum number of draft tokens proposed per verification step.
    pub max_draft: usize,
    /// Callback proposing draft token IDs from the verified output prefix and cap.
    pub propose: &'a mut dyn FnMut(&[i32], usize) -> Vec<i32>,
}

/// Acceptance telemetry returned by [`Cohere2Decoder::decode_speculative`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    pub proposed: usize,
    pub accepted: usize,
    pub verify_steps: usize,
    pub single_steps: usize,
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
    /// Precomputes cross-attention K (after `k_norm`) and V once per utterance.
    fn precompute_cross_kv(
        &self,
        backend: &dyn ComputeBackend,
        enc_proj: &[f32],
        t_enc: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<KvPair>> {
        let cfg = &self.config;
        let h_dec = cfg.hidden_size;
        let n_heads = cfg.num_heads;
        let head_dim = cfg.head_dim;
        let eps = cfg.rms_norm_eps;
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
        Ok(cross_kv)
    }

    /// Runs a forward step for `token_ids` starting at `pos_offset`, appending to
    /// `self_kv` and writing logits into `sc.logits`. When `all_positions` is true,
    /// writes `token_ids.len() * vocab_size` logits; otherwise only the last position.
    #[allow(clippy::too_many_arguments)]
    fn forward_step(
        &self,
        backend: &dyn ComputeBackend,
        cross_kv: &[KvPair],
        t_enc: usize,
        valid_enc: usize,
        token_ids: &[i32],
        pos_offset: usize,
        self_kv: &mut [KvPair],
        sc: &mut DecoderScratch,
        all_positions: bool,
    ) -> Result<usize> {
        let cfg = &self.config;
        let h_dec = cfg.hidden_size;
        let n_heads = cfg.num_heads;
        let n_kv = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let kv_dim = n_kv * head_dim;
        let inter = cfg.intermediate_size;
        let eps = cfg.rms_norm_eps;
        let theta = cfg.rope_theta;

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

        let n_out = if all_positions { l } else { 1 };
        sc.last_normed.resize(n_out * h_dec, 0.0);
        sc.logits.resize(n_out * cfg.vocab_size, 0.0);
        let src = if all_positions {
            &sc.dh[..l * h_dec]
        } else {
            &sc.dh[(l - 1) * h_dec..l * h_dec]
        };
        backend.rms_norm(
            src,
            n_out,
            h_dec,
            &self.final_norm,
            eps,
            &mut sc.last_normed,
        )?;
        backend.linear(&sc.last_normed, n_out, &self.embed, &mut sc.logits)?;
        Ok(n_out)
    }

    fn argmax_finite(logits: &[f32], device_name: &str) -> Result<i32> {
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &val) in logits.iter().enumerate() {
            if val.is_nan() {
                return Err(EngineError::Backend {
                    backend: device_name.into(),
                    message: "decoder produced NaN logits".into(),
                });
            }
            if val > best_val {
                best_val = val;
                best_id = i;
            }
        }
        if !best_val.is_finite() {
            return Err(EngineError::Backend {
                backend: device_name.into(),
                message: "decoder produced non-finite logits".into(),
            });
        }
        Ok(best_id as i32)
    }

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

        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let max_len = cfg.max_length;
        let cross_kv = self.precompute_cross_kv(backend, enc_proj, t_enc, cancel)?;
        let mut self_kv: Vec<KvPair> = (0..cfg.num_layers)
            .map(|_| KvPair {
                k: Vec::with_capacity(max_len * kv_dim),
                v: Vec::with_capacity(max_len * kv_dim),
            })
            .collect();
        let mut sc = DecoderScratch::new(
            prompt_ids.len(),
            cfg.hidden_size,
            kv_dim,
            cfg.intermediate_size,
            cfg.vocab_size,
        );

        cancel.check()?;
        self.forward_step(
            backend,
            &cross_kv,
            t_enc,
            valid_enc,
            prompt_ids,
            0,
            &mut self_kv,
            &mut sc,
            false,
        )?;
        let first_logits = capture_first_logits.then(|| sc.logits.clone());

        let mut generated = Vec::new();
        let mut pos = prompt_ids.len();
        let max_new = max_len.saturating_sub(pos);

        for _ in 0..max_new {
            cancel.check()?;
            let best_id = Self::argmax_finite(&sc.logits, backend.device_name())?;
            if best_id == eos_id {
                break;
            }
            generated.push(best_id);
            if pos + 1 >= max_len {
                break;
            }
            self.forward_step(
                backend,
                &cross_kv,
                t_enc,
                valid_enc,
                &[best_id],
                pos,
                &mut self_kv,
                &mut sc,
                false,
            )?;
            pos += 1;
        }

        Ok((generated, first_logits))
    }

    /// Runs batched K-token speculative verification: 100% bit-exact to greedy
    /// [`Self::decode_greedy`], verifying up to `spec.max_draft` proposed tokens per
    /// forward pass with O(1) in-place KV truncation rollback (zero KV copy).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_speculative(
        &self,
        backend: &dyn ComputeBackend,
        enc_proj: &[f32],
        t_enc: usize,
        valid_enc: usize,
        prompt_ids: &[i32],
        eos_id: i32,
        spec: &mut SpeculativeOptions<'_>,
        cancel: &CancelToken,
    ) -> Result<(Vec<i32>, SpeculativeStats)> {
        let cfg = &self.config;
        if prompt_ids.is_empty() || t_enc == 0 {
            return Err(EngineError::InvalidInput(
                "decoder received empty prompt or encoder output".into(),
            ));
        }

        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let max_len = cfg.max_length;
        let vocab = cfg.vocab_size;
        let cross_kv = self.precompute_cross_kv(backend, enc_proj, t_enc, cancel)?;
        let mut self_kv: Vec<KvPair> = (0..cfg.num_layers)
            .map(|_| KvPair {
                k: Vec::with_capacity(max_len * kv_dim),
                v: Vec::with_capacity(max_len * kv_dim),
            })
            .collect();
        let mut sc = DecoderScratch::new(
            prompt_ids.len().max(1 + spec.max_draft),
            cfg.hidden_size,
            kv_dim,
            cfg.intermediate_size,
            vocab,
        );

        cancel.check()?;
        self.forward_step(
            backend,
            &cross_kv,
            t_enc,
            valid_enc,
            prompt_ids,
            0,
            &mut self_kv,
            &mut sc,
            false,
        )?;

        let mut out_tokens = Vec::new();
        let mut stats = SpeculativeStats::default();
        let mut pos = prompt_ids.len();
        if pos >= max_len {
            return Ok((out_tokens, stats));
        }

        let mut cur_tok = Self::argmax_finite(&sc.logits, backend.device_name())?;
        let mut batch_ids = Vec::with_capacity(1 + spec.max_draft);

        while pos < max_len {
            cancel.check()?;
            if cur_tok == eos_id {
                break;
            }
            out_tokens.push(cur_tok);

            let remaining_kv = max_len - pos;
            if remaining_kv <= 1 {
                break;
            }

            let mut draft = if spec.max_draft > 0 {
                let cap = spec.max_draft.min(remaining_kv - 1);
                let mut d = (spec.propose)(&out_tokens, cap);
                if d.len() > cap {
                    d.truncate(cap);
                }
                // Filter invalid token IDs so embedding lookup never fails.
                if let Some(bad) = d.iter().position(|&id| id < 0 || id as usize >= vocab) {
                    d.truncate(bad);
                }
                d
            } else {
                Vec::new()
            };

            if draft.is_empty() {
                self.forward_step(
                    backend,
                    &cross_kv,
                    t_enc,
                    valid_enc,
                    &[cur_tok],
                    pos,
                    &mut self_kv,
                    &mut sc,
                    false,
                )?;
                cur_tok = Self::argmax_finite(&sc.logits, backend.device_name())?;
                pos += 1;
                stats.single_steps += 1;
                continue;
            }

            // Batched verification of [cur_tok, draft[0], ..., draft[k-1]].
            let k = draft.len();
            batch_ids.clear();
            batch_ids.push(cur_tok);
            batch_ids.append(&mut draft);
            let verified_draft = &batch_ids[1..];

            self.forward_step(
                backend,
                &cross_kv,
                t_enc,
                valid_enc,
                &batch_ids,
                pos,
                &mut self_kv,
                &mut sc,
                true,
            )?;

            let mut accepted = 0usize;
            let mut hit_eos = false;
            let mut next_tok = 0i32;
            while accepted < k {
                let row = &sc.logits[accepted * vocab..(accepted + 1) * vocab];
                let target = Self::argmax_finite(row, backend.device_name())?;
                if target == verified_draft[accepted] {
                    if target == eos_id {
                        hit_eos = true;
                        break;
                    }
                    out_tokens.push(target);
                    accepted += 1;
                } else {
                    next_tok = target;
                    break;
                }
            }
            if !hit_eos && accepted == k && pos + accepted + 1 < max_len {
                let row = &sc.logits[k * vocab..(k + 1) * vocab];
                next_tok = Self::argmax_finite(row, backend.device_name())?;
            }

            stats.proposed += k;
            stats.accepted += accepted;
            stats.verify_steps += 1;

            // O(1) rollback: truncate KV cache to exactly the accepted prefix + cur_tok.
            let keep_len = (pos + accepted + 1) * kv_dim;
            for kv in &mut self_kv {
                kv.k.truncate(keep_len);
                kv.v.truncate(keep_len);
            }
            pos += accepted + 1;
            if hit_eos {
                break;
            }
            cur_tok = next_tok;
        }

        Ok((out_tokens, stats))
    }
}
