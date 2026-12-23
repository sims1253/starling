//! Cohere Transcribe 2 (`2.0-nano` 450M & `2.0` 2B) unified pure-Rust engine.
//!
//! Loads both existing Starling GGUFs (`cohere2.*`) and native HuggingFace
//! safetensors snapshots (`config.json` + `model.safetensors`), folding encoder
//! BatchNorm1d into depthwise Conv1d and repacking weights at load time.

pub mod alignment;
pub mod ctc_draft;
pub mod decoder;
pub mod tokenizer;

use crate::audio::{FrontendConfig, MelFeatures, MelFrontend, split_audio_chunks_energy};
#[cfg(any(
    feature = "wgpu",
    feature = "vulkan",
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "cubecl-cpu"
))]
use crate::backend::gpu_session::GpuCohere2Session;
use crate::backend::{
    BackendKind, BackendPreference, ComputeBackend, GpuQuantPolicy, resolve_backend,
};
use crate::cohere2::alignment::{AlignmentConfig, align_chunk_words};
use crate::cohere2::ctc_draft::{
    CopyDrafter, collapse_ctc_to_decoder_ids, ctc_argmax_ids_from_logits,
};
use crate::cohere2::decoder::{Cohere2Decoder, DecoderConfig, DecoderLayer, SpeculativeOptions};
use crate::cohere2::tokenizer::Cohere2Tokenizer;
use crate::conformer::{
    ConformerConvModule, ConvSubsampler, FastConformerConfig, FastConformerEncoder,
    FastConformerLayer, MacaronFfn, QkNormSelfAttention,
};
use crate::loader::{GgufFile, SafetensorsFile, WeightSource};
use crate::tensor::{LinearWeight, TensorView};
use crate::traits::{AsrOptions, AsrProvider, Transcript, TranscriptMode, WordSpan};
use crate::{CancelToken, EngineError, Result};
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use std::path::Path;
use std::sync::Arc;

/// Special prompt/decoding token IDs read from GGUF metadata or HF configs.
#[derive(Debug, Clone)]
pub struct TokenConfig {
    pub pad_id: u32,
    pub eos_id: u32,
    pub bos_id: u32,
    pub decoder_start_id: u32,
    pub startofcontext_id: u32,
    pub pnc_id: u32,
    pub nopnc_id: u32,
    pub verbatim_id: u32,
    pub clean_id: u32,
    pub unklang_id: u32,
    pub lang_codes: Vec<String>,
    pub lang_ids: Vec<i32>,
}

impl Default for TokenConfig {
    fn default() -> Self {
        Self {
            pad_id: 2,
            eos_id: 3,
            bos_id: 4,
            decoder_start_id: 13_764,
            startofcontext_id: 7,
            pnc_id: 5,
            nopnc_id: 6,
            verbatim_id: 221,
            clean_id: 222,
            unklang_id: 21,
            lang_codes: Vec::new(),
            lang_ids: Vec::new(),
        }
    }
}

/// Complete architecture config serving both 450M-nano and 2B checkpoints.
#[derive(Debug, Clone, Default)]
pub struct Cohere2Config {
    pub model_name: String,
    pub frontend: FrontendConfig,
    pub encoder: FastConformerConfig,
    pub decoder: DecoderConfig,
    pub align: AlignmentConfig,
    pub tokens: TokenConfig,
}

impl Cohere2Config {
    /// Builds the 6-token decoder prompt matching `cpp/cohere2/decoder.cpp`.
    pub fn build_prompt(&self, opts: &AsrOptions) -> Vec<i32> {
        let tc = &self.tokens;
        let pnc_id = if opts.punctuation {
            tc.pnc_id as i32
        } else {
            tc.nopnc_id as i32
        };
        let mode_id = match opts.mode {
            TranscriptMode::Clean => tc.clean_id as i32,
            TranscriptMode::Verbatim => tc.verbatim_id as i32,
        };
        let mut lang_id = tc.unklang_id as i32;
        if let Some(ref lang) = opts.language {
            for (code, &id) in tc.lang_codes.iter().zip(tc.lang_ids.iter()) {
                if code == lang {
                    lang_id = id;
                    break;
                }
            }
        }
        vec![
            tc.decoder_start_id as i32,
            tc.startofcontext_id as i32,
            tc.bos_id as i32,
            pnc_id,
            mode_id,
            lang_id,
        ]
    }
}

/// Optional word-boundary refinement head (encoder proj + mel Conv1d + dilated residual blocks).
pub struct WordBoundaryHead {
    pub enc_proj: LinearWeight,
    pub sub_emb: Vec<f32>, // [subsampling_factor, H_aln]
    pub mel_proj_w: Vec<f32>,
    pub mel_proj_b: Vec<f32>,
    pub blocks: Vec<DilatedBlock>,
    pub out: LinearWeight,
}

pub struct DilatedBlock {
    pub norm_w: Vec<f32>,
    pub norm_b: Vec<f32>,
    pub conv_w: Vec<f32>,
    pub conv_b: Vec<f32>,
    pub dilation: usize,
    pub pw: LinearWeight,
}

/// Repacks Conv1d weights from PyTorch `[out_c, in_c, k]` to `[k, out_c, in_c]`
/// so each kernel tap can execute as a contiguous `faer` GEMM.
fn repack_conv1d_koi(w: &[f32], out_c: usize, in_c: usize, k: usize) -> Vec<f32> {
    let mut repacked = vec![0.0f32; k * out_c * in_c];
    for oc in 0..out_c {
        for ki in 0..k {
            for ic in 0..in_c {
                repacked[(ki * out_c + oc) * in_c + ic] = w[(oc * in_c + ic) * k + ki];
            }
        }
    }
    repacked
}

/// Computes dilated Conv1d over time-major `x: [t_len, in_c]` using one `faer` GEMM
/// per kernel tap (`w_koi: [k, out_c, in_c]`) and accumulates into `out: [t_len, out_c]`.
#[allow(clippy::too_many_arguments)]
fn conv1d_dilated_faer(
    x: &[f32],
    t_len: usize,
    in_c: usize,
    w_koi: &[f32],
    bias: &[f32],
    out_c: usize,
    k: usize,
    dilation: usize,
    out: &mut [f32],
) {
    let pad = dilation * (k / 2);
    for row in out.chunks_exact_mut(out_c) {
        row.copy_from_slice(bias);
    }
    let par = if t_len * out_c * in_c >= 128 * 1024 {
        Par::rayon(0)
    } else {
        Par::Seq
    };
    for ki in 0..k {
        let shift = (ki * dilation) as isize - pad as isize;
        let t_start = (-shift).max(0) as usize;
        let t_end = ((t_len as isize) - shift).clamp(0, t_len as isize) as usize;
        if t_start >= t_end {
            continue;
        }
        let x_start = (t_start as isize + shift) as usize;
        let rows = t_end - t_start;
        let wt = MatRef::from_column_major_slice(
            &w_koi[ki * out_c * in_c..(ki + 1) * out_c * in_c],
            in_c,
            out_c,
        );
        let a = MatRef::from_column_major_slice(
            &x[x_start * in_c..(x_start + rows) * in_c],
            in_c,
            rows,
        );
        let mut ct = MatMut::from_column_major_slice_mut(
            &mut out[t_start * out_c..(t_start + rows) * out_c],
            out_c,
            rows,
        );
        matmul(ct.as_mut(), Accum::Add, wt.transpose(), a, 1.0f32, par);
    }
}

impl WordBoundaryHead {
    fn forward(
        &self,
        backend: &dyn ComputeBackend,
        cfg: &AlignmentConfig,
        sub_factor: usize,
        enc_layer_out: &[f32],
        t_enc: usize,
        mel: &MelFeatures,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>> {
        let h_aln = cfg.hidden_size;
        let t_mel = mel.n_frames;
        let valid_t = mel.valid_frames.min(t_mel);
        let k = cfg.kernel_size;
        let m_dim = mel.n_mels;

        cancel.check()?;
        let mut ep = vec![0.0f32; t_enc * h_aln];
        backend.linear(enc_layer_out, t_enc, &self.enc_proj, &mut ep)?;
        let mut h = vec![0.0f32; t_mel * h_aln];
        for t in 0..t_enc {
            for s in 0..sub_factor {
                let dst_t = t * sub_factor + s;
                if dst_t >= t_mel {
                    break;
                }
                for c in 0..h_aln {
                    h[dst_t * h_aln + c] = ep[t * h_aln + c] + self.sub_emb[s * h_aln + c];
                }
            }
        }

        cancel.check()?;
        let mut mp = vec![0.0f32; t_mel * h_aln];
        conv1d_dilated_faer(
            &mel.data,
            t_mel,
            m_dim,
            &self.mel_proj_w,
            &self.mel_proj_b,
            h_aln,
            k,
            1,
            &mut mp,
        );
        for (dst, &src) in h.iter_mut().zip(mp.iter()) {
            *dst += src;
        }

        let mut normed = vec![0.0f32; t_mel * h_aln];
        let mut cv = vec![0.0f32; t_mel * h_aln];
        let mut pw_out = vec![0.0f32; t_mel * h_aln];
        for blk in &self.blocks {
            cancel.check()?;
            let count = (valid_t * h_aln) as f64;
            let mut sum = 0.0f64;
            for &v in &h[..valid_t * h_aln] {
                sum += v as f64;
            }
            let mean = if count > 0.0 { sum / count } else { 0.0 };
            let mut var_sum = 0.0f64;
            for &v in &h[..valid_t * h_aln] {
                let d = v as f64 - mean;
                var_sum += d * d;
            }
            let inv_std = if count > 0.0 {
                1.0 / (var_sum / count + 1e-5).sqrt()
            } else {
                0.0
            };
            normed.fill(0.0);
            for t in 0..valid_t {
                for c in 0..h_aln {
                    let v = (h[t * h_aln + c] as f64 - mean) * inv_std;
                    normed[t * h_aln + c] = v as f32 * blk.norm_w[c] + blk.norm_b[c];
                }
            }

            conv1d_dilated_faer(
                &normed,
                t_mel,
                h_aln,
                &blk.conv_w,
                &blk.conv_b,
                h_aln,
                k,
                blk.dilation,
                &mut cv,
            );
            backend.silu_inplace(&mut cv)?;
            backend.linear(&cv, t_mel, &blk.pw, &mut pw_out)?;
            for (dst, &src) in h.iter_mut().zip(pw_out.iter()) {
                *dst += src;
            }
        }

        cancel.check()?;
        let mut out_logits = vec![0.0f32; t_mel * 2];
        backend.linear(&h, t_mel, &self.out, &mut out_logits)?;
        if valid_t < t_mel {
            out_logits[valid_t * 2..].fill(0.0);
        }
        Ok(out_logits)
    }
}

/// Optional auxiliary alignment heads (CTC word-timestamp + word-boundary refinement).
pub struct AlignmentHeads {
    pub ctc: LinearWeight,
    pub boundary: WordBoundaryHead,
}

/// Ready-to-run pure-Rust Cohere Transcribe 2 model.
pub struct Cohere2Model {
    pub config: Cohere2Config,
    pub mel: MelFrontend,
    pub encoder: FastConformerEncoder,
    pub projector: LinearWeight,
    pub decoder: Cohere2Decoder,
    pub tokenizer: Cohere2Tokenizer,
    pub alignment: Option<AlignmentHeads>,
    backend: Arc<dyn ComputeBackend>,
    #[cfg(any(
        feature = "wgpu",
        feature = "vulkan",
        feature = "metal",
        feature = "cuda",
        feature = "rocm",
        feature = "cubecl-cpu"
    ))]
    gpu_session: Option<GpuCohere2Session>,
}

/// Maps HuggingFace `cohere_asr_v2` tensor names to Starling canonical GGUF names,
/// returning `(canonical_name, squeeze_last_dim_if_1)`. Mirrors `scripts/convert_cohere2_gguf.py`.
pub fn map_hf_tensor_name(name: &str, word_timestamp_layer: usize) -> Option<(String, bool)> {
    if matches!(
        name,
        "preprocessor.featurizer.fb" | "preprocessor.featurizer.window"
    ) || name.ends_with(".conv.batch_norm.num_batches_tracked")
    {
        return None;
    }

    let sub = match name {
        "encoder.pre_encode.conv.0.weight" => Some("enc.sub.conv0.weight"),
        "encoder.pre_encode.conv.0.bias" => Some("enc.sub.conv0.bias"),
        "encoder.pre_encode.conv.2.weight" => Some("enc.sub.conv2.weight"),
        "encoder.pre_encode.conv.2.bias" => Some("enc.sub.conv2.bias"),
        "encoder.pre_encode.conv.3.weight" => Some("enc.sub.conv3.weight"),
        "encoder.pre_encode.conv.3.bias" => Some("enc.sub.conv3.bias"),
        "encoder.pre_encode.conv.5.weight" => Some("enc.sub.conv5.weight"),
        "encoder.pre_encode.conv.5.bias" => Some("enc.sub.conv5.bias"),
        "encoder.pre_encode.conv.6.weight" => Some("enc.sub.conv6.weight"),
        "encoder.pre_encode.conv.6.bias" => Some("enc.sub.conv6.bias"),
        "encoder.pre_encode.out.weight" => Some("enc.sub.out.weight"),
        "encoder.pre_encode.out.bias" => Some("enc.sub.out.bias"),
        "encoder.final_norm.weight" => Some("enc.final_norm.weight"),
        "transf_decoder._decoder.embedding.token_embedding.weight" => Some("dec.embed.weight"),
        "transf_decoder._decoder.encoder_bridge.weight" => Some("proj.weight"),
        "transf_decoder._decoder.final_norm.weight" => Some("dec.final_norm.weight"),
        _ => None,
    };
    if let Some(s) = sub {
        return Some((s.to_owned(), false));
    }

    if let Some(rest) = name.strip_prefix("encoder.layers.")
        && let Some((idx, suffix)) = rest.split_once('.')
    {
        let mapped = match suffix {
            "norm_feed_forward1.weight" => ("ffn1_norm.weight", false),
            "feed_forward1.gate_proj.weight" => ("ffn1.gate.weight", false),
            "feed_forward1.gate_proj.bias" => ("ffn1.gate.bias", false),
            "feed_forward1.up_proj.weight" => ("ffn1.up.weight", false),
            "feed_forward1.up_proj.bias" => ("ffn1.up.bias", false),
            "feed_forward1.down_proj.weight" => ("ffn1.down.weight", false),
            "feed_forward1.down_proj.bias" => ("ffn1.down.bias", false),
            "norm_self_att.weight" => ("attn_norm.weight", false),
            "self_attn.linear_q.weight" => ("attn.q.weight", false),
            "self_attn.linear_k.weight" => ("attn.k.weight", false),
            "self_attn.linear_v.weight" => ("attn.v.weight", false),
            "self_attn.linear_out.weight" => ("attn.o.weight", false),
            "self_attn.linear_out.bias" => ("attn.o.bias", false),
            "self_attn.q_norm.weight" => ("attn.q_norm.weight", false),
            "self_attn.k_norm.weight" => ("attn.k_norm.weight", false),
            "norm_conv.weight" => ("conv_norm.weight", false),
            "conv.pointwise_conv1.weight" => ("conv.pw1.weight", true),
            "conv.pointwise_conv1.bias" => ("conv.pw1.bias", false),
            "conv.depthwise_conv.weight" => ("conv.dw.weight", false),
            "conv.depthwise_conv.bias" => ("conv.dw.bias", false),
            "conv.batch_norm.weight" => ("conv.bn.weight", false),
            "conv.batch_norm.bias" => ("conv.bn.bias", false),
            "conv.batch_norm.running_mean" => ("conv.bn.mean", false),
            "conv.batch_norm.running_var" => ("conv.bn.var", false),
            "conv.pointwise_conv2.weight" => ("conv.pw2.weight", true),
            "conv.pointwise_conv2.bias" => ("conv.pw2.bias", false),
            "norm_feed_forward2.weight" => ("ffn2_norm.weight", false),
            "feed_forward2.gate_proj.weight" => ("ffn2.gate.weight", false),
            "feed_forward2.gate_proj.bias" => ("ffn2.gate.bias", false),
            "feed_forward2.up_proj.weight" => ("ffn2.up.weight", false),
            "feed_forward2.up_proj.bias" => ("ffn2.up.bias", false),
            "feed_forward2.down_proj.weight" => ("ffn2.down.weight", false),
            "feed_forward2.down_proj.bias" => ("ffn2.down.bias", false),
            _ => return None,
        };
        return Some((format!("enc.blk.{idx}.{}", mapped.0), mapped.1));
    }

    if let Some(rest) = name.strip_prefix("transf_decoder._decoder.layers.")
        && let Some((idx, suffix)) = rest.split_once('.')
    {
        let mapped = match suffix {
            "self_norm.weight" => "self_norm.weight",
            "self_attention.q_proj.weight" => "self.q.weight",
            "self_attention.k_proj.weight" => "self.k.weight",
            "self_attention.v_proj.weight" => "self.v.weight",
            "self_attention.o_proj.weight" => "self.o.weight",
            "self_attention.q_norm.weight" => "self.q_norm.weight",
            "self_attention.k_norm.weight" => "self.k_norm.weight",
            "cross_norm.weight" => "cross_norm.weight",
            "cross_attention.q_proj.weight" => "cross.q.weight",
            "cross_attention.k_proj.weight" => "cross.k.weight",
            "cross_attention.v_proj.weight" => "cross.v.weight",
            "cross_attention.o_proj.weight" => "cross.o.weight",
            "cross_attention.q_norm.weight" => "cross.q_norm.weight",
            "cross_attention.k_norm.weight" => "cross.k_norm.weight",
            "ffn_norm.weight" => "ffn_norm.weight",
            "ffn.gate_proj.weight" => "ffn.gate.weight",
            "ffn.up_proj.weight" => "ffn.up.weight",
            "ffn.down_proj.weight" => "ffn.down.weight",
            _ => return None,
        };
        return Some((format!("dec.blk.{idx}.{mapped}"), false));
    }

    let ctc_prefix = format!("aux_ctc.heads.{word_timestamp_layer}.net.1.");
    if name == format!("{ctc_prefix}weight") {
        return Some(("align.ctc.weight".into(), true));
    }
    if name == format!("{ctc_prefix}bias") {
        return Some(("align.ctc.bias".into(), false));
    }

    let aln = match name {
        "aux_ctc.boundary_head.enc_proj.weight" => Some(("align.enc_proj.weight", false)),
        "aux_ctc.boundary_head.enc_proj.bias" => Some(("align.enc_proj.bias", false)),
        "aux_ctc.boundary_head.sub" => Some(("align.sub", false)),
        "aux_ctc.boundary_head.mel_proj.weight" => Some(("align.mel_proj.weight", false)),
        "aux_ctc.boundary_head.mel_proj.bias" => Some(("align.mel_proj.bias", false)),
        "aux_ctc.boundary_head.out.weight" => Some(("align.out.weight", true)),
        "aux_ctc.boundary_head.out.bias" => Some(("align.out.bias", false)),
        _ => None,
    };
    if let Some((s, sq)) = aln {
        return Some((s.to_owned(), sq));
    }

    if let Some(rest) = name.strip_prefix("aux_ctc.boundary_head.blocks.")
        && let Some((idx, suffix)) = rest.split_once('.')
    {
        let mapped = match suffix {
            "norm.weight" => ("norm.weight", false),
            "norm.bias" => ("norm.bias", false),
            "conv.weight" => ("conv.weight", false),
            "conv.bias" => ("conv.bias", false),
            "pw.weight" => ("pw.weight", true),
            "pw.bias" => ("pw.bias", false),
            _ => return None,
        };
        return Some((format!("align.blk.{idx}.{}", mapped.0), mapped.1));
    }

    None
}

/// Thin adapter presenting HF safetensors keys under Starling canonical GGUF names.
struct HfTensorAdapter<'a> {
    st: &'a SafetensorsFile,
    canonical_to_hf: std::collections::HashMap<String, (String, bool)>,
}

impl<'a> HfTensorAdapter<'a> {
    fn new(st: &'a SafetensorsFile, word_timestamp_layer: usize) -> Self {
        let mut map = std::collections::HashMap::new();
        for name in st.tensor_names() {
            if let Some((canon, sq)) = map_hf_tensor_name(name, word_timestamp_layer) {
                map.insert(canon, (name.to_owned(), sq));
            }
        }
        Self {
            st,
            canonical_to_hf: map,
        }
    }

    fn contains(&self, canon: &str) -> bool {
        self.canonical_to_hf.contains_key(canon)
    }

    fn get_view<'b>(&'b self, canon: &str) -> Result<(TensorView<'b>, bool)> {
        let (hf_name, squeeze) = self
            .canonical_to_hf
            .get(canon)
            .ok_or_else(|| EngineError::MissingTensor(canon.to_owned()))?;
        let view = self.st.get_tensor_view(hf_name)?;
        Ok((view, *squeeze))
    }
}

fn validate_config(cfg: &Cohere2Config) -> Result<()> {
    let fe = &cfg.frontend;
    let ec = &cfg.encoder;
    let dc = &cfg.decoder;
    if fe.n_fft == 0
        || !fe.n_fft.is_power_of_two()
        || fe.hop_length == 0
        || fe.win_length == 0
        || fe.win_length > fe.n_fft
        || fe.n_mels == 0
    {
        return Err(EngineError::Format(
            "COHERE2 invalid frontend config".into(),
        ));
    }
    if ec.hidden_size == 0
        || ec.num_layers == 0
        || ec.num_heads == 0
        || ec.head_dim == 0
        || !ec.head_dim.is_multiple_of(2)
        || ec.num_heads * ec.head_dim != ec.hidden_size
        || ec.conv_kernel_size == 0
        || ec.subsampling_factor != 8
        || ec.subsampling_conv_stride != 2
        || ec.subsampling_conv_kernel_size != 3
    {
        return Err(EngineError::Format("COHERE2 invalid encoder config".into()));
    }
    if dc.hidden_size == 0
        || dc.num_layers == 0
        || dc.num_heads == 0
        || dc.num_kv_heads == 0
        || dc.head_dim == 0
        || !dc.head_dim.is_multiple_of(2)
        || !dc.num_heads.is_multiple_of(dc.num_kv_heads)
        || dc.num_heads * dc.head_dim != dc.hidden_size
        || dc.vocab_size == 0
    {
        return Err(EngineError::Format("COHERE2 invalid decoder config".into()));
    }
    Ok(())
}

fn load_linear<'a>(
    get_view: &dyn Fn(&str) -> Result<(TensorView<'a>, bool)>,
    base: &str,
    with_bias: bool,
) -> Result<LinearWeight> {
    let (mut w, sq) = get_view(&format!("{base}.weight"))?;
    let squeezed_shape;
    if sq && w.shape.len() == 3 && w.shape[2] == 1 {
        squeezed_shape = [w.shape[0], w.shape[1]];
        w.shape = &squeezed_shape;
    }
    let b = if with_bias {
        Some(get_view(&format!("{base}.bias"))?.0.to_f32_vec()?)
    } else {
        None
    };
    LinearWeight::from_view(w, b)
}

fn assemble_model<'a>(
    config: Cohere2Config,
    mel: MelFrontend,
    tokenizer: Cohere2Tokenizer,
    has: &dyn Fn(&str) -> bool,
    get_view: &dyn Fn(&str) -> Result<(TensorView<'a>, bool)>,
    backend: Arc<dyn ComputeBackend>,
    quant_policy: GpuQuantPolicy,
    allow_cpu_fallback: bool,
    cache_source: Option<&Path>,
) -> Result<Cohere2Model> {
    validate_config(&config)?;
    let ec = &config.encoder;
    let dc = &config.decoder;
    let ac = &config.align;

    let subsampler = ConvSubsampler {
        channels: ec.subsampling_conv_channels,
        kernel: ec.subsampling_conv_kernel_size,
        stride: ec.subsampling_conv_stride,
        conv0_w: get_view("enc.sub.conv0.weight")?.0.to_f32_vec()?,
        conv0_b: get_view("enc.sub.conv0.bias")?.0.to_f32_vec()?,
        conv2_w: get_view("enc.sub.conv2.weight")?.0.to_f32_vec()?,
        conv2_b: get_view("enc.sub.conv2.bias")?.0.to_f32_vec()?,
        conv3_w: get_view("enc.sub.conv3.weight")?.0.to_f32_vec()?,
        conv3_b: get_view("enc.sub.conv3.bias")?.0.to_f32_vec()?,
        conv5_w: get_view("enc.sub.conv5.weight")?.0.to_f32_vec()?,
        conv5_b: get_view("enc.sub.conv5.bias")?.0.to_f32_vec()?,
        conv6_w: get_view("enc.sub.conv6.weight")?.0.to_f32_vec()?,
        conv6_b: get_view("enc.sub.conv6.bias")?.0.to_f32_vec()?,
        out: load_linear(get_view, "enc.sub.out", true)?,
    };

    let mut enc_layers = Vec::with_capacity(ec.num_layers);
    for i in 0..ec.num_layers {
        let p = format!("enc.blk.{i}");
        let dw_w = get_view(&format!("{p}.conv.dw.weight"))?.0.to_f32_vec()?;
        let dw_b = get_view(&format!("{p}.conv.dw.bias"))?.0.to_f32_vec()?;
        let bn_w = get_view(&format!("{p}.conv.bn.weight"))?.0.to_f32_vec()?;
        let bn_b = get_view(&format!("{p}.conv.bn.bias"))?.0.to_f32_vec()?;
        let bn_m = get_view(&format!("{p}.conv.bn.mean"))?.0.to_f32_vec()?;
        let bn_v = get_view(&format!("{p}.conv.bn.var"))?.0.to_f32_vec()?;
        if dw_w.len() != ec.hidden_size * ec.conv_kernel_size
            || dw_b.len() != ec.hidden_size
            || bn_w.len() != ec.hidden_size
            || bn_b.len() != ec.hidden_size
            || bn_m.len() != ec.hidden_size
            || bn_v.len() != ec.hidden_size
        {
            return Err(EngineError::Format(format!(
                "COHERE2 encoder layer {i} conv/BN shape mismatch"
            )));
        }
        let (folded_w, folded_b) = ConformerConvModule::fold_batch_norm(
            &dw_w,
            &dw_b,
            &bn_w,
            &bn_b,
            &bn_m,
            &bn_v,
            ec.hidden_size,
            ec.conv_kernel_size,
        );
        enc_layers.push(FastConformerLayer {
            ffn1: MacaronFfn {
                norm: get_view(&format!("{p}.ffn1_norm.weight"))?.0.to_f32_vec()?,
                gate: load_linear(get_view, &format!("{p}.ffn1.gate"), true)?,
                up: load_linear(get_view, &format!("{p}.ffn1.up"), true)?,
                down: load_linear(get_view, &format!("{p}.ffn1.down"), true)?,
            },
            attn: QkNormSelfAttention {
                norm: get_view(&format!("{p}.attn_norm.weight"))?.0.to_f32_vec()?,
                q: load_linear(get_view, &format!("{p}.attn.q"), false)?,
                k: load_linear(get_view, &format!("{p}.attn.k"), false)?,
                v: load_linear(get_view, &format!("{p}.attn.v"), false)?,
                o: load_linear(get_view, &format!("{p}.attn.o"), true)?,
                q_norm: get_view(&format!("{p}.attn.q_norm.weight"))?
                    .0
                    .to_f32_vec()?,
                k_norm: get_view(&format!("{p}.attn.k_norm.weight"))?
                    .0
                    .to_f32_vec()?,
            },
            conv: ConformerConvModule {
                norm: get_view(&format!("{p}.conv_norm.weight"))?.0.to_f32_vec()?,
                pw1: load_linear(get_view, &format!("{p}.conv.pw1"), true)?,
                dw_weight: folded_w,
                dw_bias: folded_b,
                kernel_size: ec.conv_kernel_size,
                pw2: load_linear(get_view, &format!("{p}.conv.pw2"), true)?,
            },
            ffn2: MacaronFfn {
                norm: get_view(&format!("{p}.ffn2_norm.weight"))?.0.to_f32_vec()?,
                gate: load_linear(get_view, &format!("{p}.ffn2.gate"), true)?,
                up: load_linear(get_view, &format!("{p}.ffn2.up"), true)?,
                down: load_linear(get_view, &format!("{p}.ffn2.down"), true)?,
            },
        });
    }

    let encoder = FastConformerEncoder {
        config: ec.clone(),
        subsampler,
        layers: enc_layers,
        final_norm: get_view("enc.final_norm.weight")?.0.to_f32_vec()?,
    };

    let projector = load_linear(get_view, "proj", false)?;

    let mut dec_layers = Vec::with_capacity(dc.num_layers);
    for i in 0..dc.num_layers {
        let p = format!("dec.blk.{i}");
        dec_layers.push(DecoderLayer {
            self_norm: get_view(&format!("{p}.self_norm.weight"))?.0.to_f32_vec()?,
            self_q: load_linear(get_view, &format!("{p}.self.q"), false)?,
            self_k: load_linear(get_view, &format!("{p}.self.k"), false)?,
            self_v: load_linear(get_view, &format!("{p}.self.v"), false)?,
            self_o: load_linear(get_view, &format!("{p}.self.o"), false)?,
            self_q_norm: get_view(&format!("{p}.self.q_norm.weight"))?
                .0
                .to_f32_vec()?,
            self_k_norm: get_view(&format!("{p}.self.k_norm.weight"))?
                .0
                .to_f32_vec()?,
            cross_norm: get_view(&format!("{p}.cross_norm.weight"))?
                .0
                .to_f32_vec()?,
            cross_q: load_linear(get_view, &format!("{p}.cross.q"), false)?,
            cross_k: load_linear(get_view, &format!("{p}.cross.k"), false)?,
            cross_v: load_linear(get_view, &format!("{p}.cross.v"), false)?,
            cross_o: load_linear(get_view, &format!("{p}.cross.o"), false)?,
            cross_q_norm: get_view(&format!("{p}.cross.q_norm.weight"))?
                .0
                .to_f32_vec()?,
            cross_k_norm: get_view(&format!("{p}.cross.k_norm.weight"))?
                .0
                .to_f32_vec()?,
            ffn_norm: get_view(&format!("{p}.ffn_norm.weight"))?.0.to_f32_vec()?,
            ffn_gate: load_linear(get_view, &format!("{p}.ffn.gate"), false)?,
            ffn_up: load_linear(get_view, &format!("{p}.ffn.up"), false)?,
            ffn_down: load_linear(get_view, &format!("{p}.ffn.down"), false)?,
        });
    }

    let decoder = Cohere2Decoder {
        config: dc.clone(),
        embed: load_linear(get_view, "dec.embed", false)?,
        layers: dec_layers,
        final_norm: get_view("dec.final_norm.weight")?.0.to_f32_vec()?,
    };

    let alignment = if has("align.ctc.weight") && has("align.out.weight") {
        let mut blocks = Vec::with_capacity(ac.dilations.len());
        for (bi, &dil) in ac.dilations.iter().enumerate() {
            let p = format!("align.blk.{bi}");
            let cw_raw = get_view(&format!("{p}.conv.weight"))?.0.to_f32_vec()?;
            let cw = repack_conv1d_koi(&cw_raw, ac.hidden_size, ac.hidden_size, ac.kernel_size);
            blocks.push(DilatedBlock {
                norm_w: get_view(&format!("{p}.norm.weight"))?.0.to_f32_vec()?,
                norm_b: get_view(&format!("{p}.norm.bias"))?.0.to_f32_vec()?,
                conv_w: cw,
                conv_b: get_view(&format!("{p}.conv.bias"))?.0.to_f32_vec()?,
                dilation: dil,
                pw: load_linear(get_view, &format!("{p}.pw"), true)?,
            });
        }
        let mp_raw = get_view("align.mel_proj.weight")?.0.to_f32_vec()?;
        let mp_repacked = repack_conv1d_koi(
            &mp_raw,
            ac.hidden_size,
            config.frontend.n_mels,
            ac.kernel_size,
        );
        Some(AlignmentHeads {
            ctc: load_linear(get_view, "align.ctc", true)?,
            boundary: WordBoundaryHead {
                enc_proj: load_linear(get_view, "align.enc_proj", true)?,
                sub_emb: get_view("align.sub")?.0.to_f32_vec()?,
                mel_proj_w: mp_repacked,
                mel_proj_b: get_view("align.mel_proj.bias")?.0.to_f32_vec()?,
                blocks,
                out: load_linear(get_view, "align.out", true)?,
            },
        })
    } else {
        None
    };

    #[cfg(any(
        feature = "wgpu",
        feature = "vulkan",
        feature = "metal",
        feature = "cuda",
        feature = "rocm",
        feature = "cubecl-cpu"
    ))]
    let (gpu_session, backend) = if let Some(client) = backend.cubecl_client() {
        match GpuCohere2Session::upload_cached(
            client.clone(),
            backend.device_name().to_owned(),
            &encoder,
            &projector,
            &decoder,
            quant_policy,
            cache_source,
        ) {
            Ok(s) => (Some(s), backend),
            Err(e) if allow_cpu_fallback => {
                eprintln!(
                    "starling-engine: GPU session upload failed ({e}); falling back to CPU SIMD"
                );
                (
                    None,
                    Arc::new(crate::backend::CpuSimdBackend::new()) as Arc<dyn ComputeBackend>,
                )
            }
            Err(e) => return Err(e),
        }
    } else {
        (None, backend)
    };

    #[cfg(not(any(
        feature = "wgpu",
        feature = "vulkan",
        feature = "metal",
        feature = "cuda",
        feature = "rocm",
        feature = "cubecl-cpu"
    )))]
    let _ = (quant_policy, allow_cpu_fallback, cache_source);

    Ok(Cohere2Model {
        config,
        mel,
        encoder,
        projector,
        decoder,
        tokenizer,
        alignment,
        backend,
        #[cfg(any(
            feature = "wgpu",
            feature = "vulkan",
            feature = "metal",
            feature = "cuda",
            feature = "rocm",
            feature = "cubecl-cpu"
        ))]
        gpu_session,
    })
}

impl Cohere2Model {
    /// Loads a Starling `cohere2` GGUF checkpoint (supports `bf16_exact`, `Q8_0`, `Q4_0`, `F16`, `F32`).
    ///
    /// When `backend` is `None`, resolves `STARLING_BACKEND` (defaulting to
    /// [`BackendPreference::Auto`], which prefers GPU with CPU-SIMD fallback).
    /// When a custom non-CubeCL [`ComputeBackend`] is passed, encoder/alignment
    /// fall back to [`CpuSimdBackend`] while decoding uses the supplied backend.
    pub fn load_gguf(
        path: impl AsRef<Path>,
        backend: Option<Arc<dyn ComputeBackend>>,
    ) -> Result<Self> {
        Self::load_gguf_inner(path, backend, GpuQuantPolicy::from_env()?)
    }

    fn load_gguf_inner(
        path: impl AsRef<Path>,
        backend: Option<Arc<dyn ComputeBackend>>,
        quant_policy: GpuQuantPolicy,
    ) -> Result<Self> {
        let gguf_path = path.as_ref().to_path_buf();
        let g = GgufFile::open(&gguf_path)?;
        let arch = g
            .meta_str("general.architecture")
            .ok_or_else(|| EngineError::Format("GGUF missing general.architecture".into()))?;
        if arch != "cohere2" {
            return Err(EngineError::Format(format!(
                "expected GGUF architecture 'cohere2', got '{arch}'"
            )));
        }

        let fe = FrontendConfig {
            sample_rate: g.meta_u32("cohere2.frontend.sample_rate").unwrap_or(16_000),
            n_fft: g.meta_u32("cohere2.frontend.n_fft").unwrap_or(512) as usize,
            win_length: g.meta_u32("cohere2.frontend.win_length").unwrap_or(400) as usize,
            hop_length: g.meta_u32("cohere2.frontend.hop_length").unwrap_or(160) as usize,
            n_mels: g.meta_u32("cohere2.frontend.n_mels").unwrap_or(128) as usize,
            preemphasis: g.meta_f32("cohere2.frontend.preemphasis").unwrap_or(0.97),
            log_zero_guard: g
                .meta_f32("cohere2.frontend.log_zero_guard")
                .unwrap_or(5.960_464_5e-8),
            dither: g.meta_f32("cohere2.frontend.dither").unwrap_or(0.0),
            max_audio_clip_s: g
                .meta_f32("cohere2.frontend.max_audio_clip_s")
                .unwrap_or(35.0),
            overlap_chunk_second: g
                .meta_f32("cohere2.frontend.overlap_chunk_second")
                .unwrap_or(5.0),
            min_energy_window_samples: g
                .meta_u32("cohere2.frontend.min_energy_window_samples")
                .unwrap_or(1600) as usize,
        };
        let ec = FastConformerConfig {
            n_mels: fe.n_mels,
            hidden_size: g.meta_u32("cohere2.enc.hidden_size").unwrap_or(768) as usize,
            num_layers: g.meta_u32("cohere2.enc.num_layers").unwrap_or(24) as usize,
            num_heads: g.meta_u32("cohere2.enc.num_heads").unwrap_or(8) as usize,
            head_dim: g.meta_u32("cohere2.enc.head_dim").unwrap_or(96) as usize,
            intermediate_size: g.meta_u32("cohere2.enc.intermediate_size").unwrap_or(2304) as usize,
            conv_kernel_size: g.meta_u32("cohere2.enc.conv_kernel_size").unwrap_or(9) as usize,
            subsampling_factor: g.meta_u32("cohere2.enc.subsampling_factor").unwrap_or(8) as usize,
            subsampling_conv_channels: g
                .meta_u32("cohere2.enc.subsampling_conv_channels")
                .unwrap_or(256) as usize,
            subsampling_conv_kernel_size: g
                .meta_u32("cohere2.enc.subsampling_conv_kernel_size")
                .unwrap_or(3) as usize,
            subsampling_conv_stride: g
                .meta_u32("cohere2.enc.subsampling_conv_stride")
                .unwrap_or(2) as usize,
            rms_norm_eps: g
                .meta_f32("cohere2.enc.rms_norm_eps")
                .unwrap_or(2.441_406_3e-10),
            rope_theta: g.meta_f32("cohere2.enc.rope_theta").unwrap_or(10_000.0),
            ffn_residual_scale: g.meta_f32("cohere2.enc.ffn_residual_scale").unwrap_or(0.5),
        };
        let dc = DecoderConfig {
            vocab_size: g.meta_u32("cohere2.dec.vocab_size").unwrap_or(16_384) as usize,
            hidden_size: g.meta_u32("cohere2.dec.hidden_size").unwrap_or(1024) as usize,
            num_layers: g.meta_u32("cohere2.dec.num_layers").unwrap_or(4) as usize,
            num_heads: g.meta_u32("cohere2.dec.num_heads").unwrap_or(8) as usize,
            num_kv_heads: g.meta_u32("cohere2.dec.num_kv_heads").unwrap_or(4) as usize,
            head_dim: g.meta_u32("cohere2.dec.head_dim").unwrap_or(128) as usize,
            intermediate_size: g.meta_u32("cohere2.dec.intermediate_size").unwrap_or(3072) as usize,
            max_position_embeddings: g
                .meta_u32("cohere2.dec.max_position_embeddings")
                .unwrap_or(4096) as usize,
            rms_norm_eps: g
                .meta_f32("cohere2.dec.rms_norm_eps")
                .unwrap_or(2.441_406_3e-10),
            rope_theta: g.meta_f32("cohere2.dec.rope_theta").unwrap_or(10_000.0),
            max_length: g.meta_u32("cohere2.dec.max_length").unwrap_or(512) as usize,
        };
        let ac = AlignmentConfig {
            word_timestamp_layer: g
                .meta_u32("cohere2.align.word_timestamp_layer")
                .unwrap_or(8) as usize,
            vocab_size: g.meta_u32("cohere2.align.vocab_size").unwrap_or(14_965) as usize,
            word_boundary_layer: g
                .meta_u32("cohere2.align.word_boundary_layer")
                .unwrap_or(18) as usize,
            hidden_size: g.meta_u32("cohere2.align.hidden_size").unwrap_or(256) as usize,
            kernel_size: g.meta_u32("cohere2.align.kernel_size").unwrap_or(5) as usize,
            dilations: g
                .meta_i64_array("cohere2.align.dilations")
                .map(|v| v.into_iter().map(|d| d as usize).collect())
                .unwrap_or_else(|| vec![1, 2, 4, 8]),
            boundary_window_frames: g
                .meta_u32("cohere2.align.boundary_window_frames")
                .unwrap_or(48) as usize,
            boundary_penalty: g.meta_f32("cohere2.align.boundary_penalty").unwrap_or(0.05),
            boundary_min_duration_frames: g
                .meta_u32("cohere2.align.boundary_min_duration_frames")
                .unwrap_or(6) as usize,
            blank_id: g.meta_u32("cohere2.align.blank_id").unwrap_or(0),
        };
        let tc = TokenConfig {
            pad_id: g.meta_u32("cohere2.token.pad_id").unwrap_or(2),
            eos_id: g.meta_u32("cohere2.token.eos_id").unwrap_or(3),
            bos_id: g.meta_u32("cohere2.token.bos_id").unwrap_or(4),
            decoder_start_id: g
                .meta_u32("cohere2.token.decoder_start_id")
                .unwrap_or(13_764),
            startofcontext_id: g.meta_u32("cohere2.token.startofcontext_id").unwrap_or(7),
            pnc_id: g.meta_u32("cohere2.token.pnc_id").unwrap_or(5),
            nopnc_id: g.meta_u32("cohere2.token.nopnc_id").unwrap_or(6),
            verbatim_id: g.meta_u32("cohere2.token.verbatim_id").unwrap_or(221),
            clean_id: g.meta_u32("cohere2.token.clean_id").unwrap_or(222),
            unklang_id: g.meta_u32("cohere2.token.unklang_id").unwrap_or(21),
            lang_codes: g.meta_str_array("cohere2.lang_codes").unwrap_or_default(),
            lang_ids: g
                .meta_i64_array("cohere2.lang_ids")
                .map(|v| v.into_iter().map(|x| x as i32).collect())
                .unwrap_or_default(),
        };

        let model_name = format!(
            "cohere-transcribe-2.0 ({}L/{}L)",
            ec.num_layers, dc.num_layers
        );
        let mel_filters = g.get_tensor_view("audio.mel_filters")?.to_f32_vec()?;
        let win_raw = g.get_tensor_view("audio.mel_window")?.to_f32_vec()?;
        let mel = MelFrontend::from_tensors(fe.clone(), mel_filters, &win_raw)?;
        let tokenizer = Cohere2Tokenizer::from_gguf(&g, dc.vocab_size)?;

        let config = Cohere2Config {
            model_name,
            frontend: fe,
            encoder: ec,
            decoder: dc,
            align: ac,
            tokens: tc,
        };
        let (backend, is_auto) = match backend {
            Some(b) => (b, false),
            None => {
                let pref = BackendPreference::from_env()?;
                (resolve_backend(pref)?, pref == BackendPreference::Auto)
            }
        };
        assemble_model(
            config,
            mel,
            tokenizer,
            &|name| g.contains(name),
            &|name| Ok((g.get_tensor_view(name)?, false)),
            backend,
            quant_policy,
            is_auto,
            Some(&gguf_path),
        )
    }

    /// Loads directly from a HuggingFace `CohereLabs/cohere-transcribe-2.0*` snapshot directory.
    pub fn load_hf_snapshot(
        dir: impl AsRef<Path>,
        backend: Option<Arc<dyn ComputeBackend>>,
    ) -> Result<Self> {
        Self::load_hf_snapshot_inner(dir, backend, GpuQuantPolicy::from_env()?)
    }

    fn load_hf_snapshot_inner(
        dir: impl AsRef<Path>,
        backend: Option<Arc<dyn ComputeBackend>>,
        quant_policy: GpuQuantPolicy,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg_j: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        let proc_j: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("processor_config.json"))?)?;
        let gen_path = dir.join("generation_config.json");
        let gen_j: serde_json::Value = if gen_path.exists() {
            serde_json::from_slice(&std::fs::read(gen_path)?)?
        } else {
            serde_json::json!({})
        };

        let fe_j = &proc_j["feature_extractor"];
        let enc_j = &cfg_j["encoder_config"];
        let dec_j = &cfg_j["decoder_config"];
        let aln_j = &cfg_j["alignment_head_config"];

        let fe = FrontendConfig {
            sample_rate: fe_j["sampling_rate"].as_u64().unwrap_or(16_000) as u32,
            n_fft: fe_j["n_fft"].as_u64().unwrap_or(512) as usize,
            win_length: fe_j["win_length"].as_u64().unwrap_or(400) as usize,
            hop_length: fe_j["hop_length"].as_u64().unwrap_or(160) as usize,
            n_mels: fe_j["feature_size"].as_u64().unwrap_or(128) as usize,
            preemphasis: fe_j["preemphasis"].as_f64().unwrap_or(0.97) as f32,
            log_zero_guard: 5.960_464_5e-8,
            dither: 0.0, // Deterministic inference parity by default.
            max_audio_clip_s: fe_j["max_audio_clip_s"].as_f64().unwrap_or(35.0) as f32,
            overlap_chunk_second: fe_j["overlap_chunk_second"].as_f64().unwrap_or(5.0) as f32,
            min_energy_window_samples: fe_j["min_energy_window_samples"].as_u64().unwrap_or(1600)
                as usize,
        };
        let enc_heads = enc_j["num_attention_heads"].as_u64().unwrap_or(8) as usize;
        let enc_hidden = enc_j["hidden_size"].as_u64().unwrap_or(768) as usize;
        let ec = FastConformerConfig {
            n_mels: fe.n_mels,
            hidden_size: enc_hidden,
            num_layers: enc_j["num_hidden_layers"].as_u64().unwrap_or(24) as usize,
            num_heads: enc_heads,
            head_dim: enc_j["head_dim"]
                .as_u64()
                .unwrap_or((enc_hidden / enc_heads) as u64) as usize,
            intermediate_size: enc_j["intermediate_size"].as_u64().unwrap_or(2304) as usize,
            conv_kernel_size: enc_j["conv_kernel_size"].as_u64().unwrap_or(9) as usize,
            subsampling_factor: enc_j["subsampling_factor"].as_u64().unwrap_or(8) as usize,
            subsampling_conv_channels: enc_j["subsampling_conv_channels"].as_u64().unwrap_or(256)
                as usize,
            subsampling_conv_kernel_size: enc_j["subsampling_conv_kernel_size"]
                .as_u64()
                .unwrap_or(3) as usize,
            subsampling_conv_stride: enc_j["subsampling_conv_stride"].as_u64().unwrap_or(2)
                as usize,
            rms_norm_eps: enc_j["rms_norm_eps"].as_f64().unwrap_or(2.441_406_25e-10) as f32,
            rope_theta: enc_j["rope_parameters"]["rope_theta"]
                .as_f64()
                .unwrap_or(10_000.0) as f32,
            ffn_residual_scale: enc_j["feed_forward_residual_scale"].as_f64().unwrap_or(0.5) as f32,
        };
        let dc = DecoderConfig {
            vocab_size: dec_j["vocab_size"].as_u64().unwrap_or(16_384) as usize,
            hidden_size: dec_j["hidden_size"].as_u64().unwrap_or(1024) as usize,
            num_layers: dec_j["num_hidden_layers"].as_u64().unwrap_or(4) as usize,
            num_heads: dec_j["num_attention_heads"].as_u64().unwrap_or(8) as usize,
            num_kv_heads: dec_j["num_key_value_heads"].as_u64().unwrap_or(4) as usize,
            head_dim: dec_j["head_dim"].as_u64().unwrap_or(128) as usize,
            intermediate_size: dec_j["intermediate_size"].as_u64().unwrap_or(3072) as usize,
            max_position_embeddings: dec_j["max_position_embeddings"].as_u64().unwrap_or(4096)
                as usize,
            rms_norm_eps: dec_j["rms_norm_eps"].as_f64().unwrap_or(2.441_406_25e-10) as f32,
            rope_theta: dec_j["rope_parameters"]["rope_theta"]
                .as_f64()
                .unwrap_or(10_000.0) as f32,
            max_length: gen_j["max_length"].as_u64().unwrap_or(512) as usize,
        };
        let ac = AlignmentConfig {
            word_timestamp_layer: aln_j["word_timestamp_layer"].as_u64().unwrap_or(8) as usize,
            vocab_size: aln_j["vocab_size"].as_u64().unwrap_or(14_965) as usize,
            word_boundary_layer: aln_j["word_boundary_layer"].as_u64().unwrap_or(18) as usize,
            hidden_size: aln_j["hidden_size"].as_u64().unwrap_or(256) as usize,
            kernel_size: aln_j["kernel_size"].as_u64().unwrap_or(5) as usize,
            dilations: aln_j["word_boundary_dilations"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_u64().map(|d| d as usize))
                        .collect()
                })
                .unwrap_or_else(|| vec![1, 2, 4, 8]),
            boundary_window_frames: proc_j["word_boundary_window_frames"].as_u64().unwrap_or(48)
                as usize,
            boundary_penalty: proc_j["word_boundary_penalty"].as_f64().unwrap_or(0.05) as f32,
            boundary_min_duration_frames: proc_j["word_boundary_min_duration_frames"]
                .as_u64()
                .unwrap_or(6) as usize,
            blank_id: 0,
        };

        let align_tok_path = dir.join("alignment_tokenizer").join("tokenizer.json");
        let tokenizer = Cohere2Tokenizer::from_hf_json(
            &dir.join("tokenizer.json"),
            align_tok_path.exists().then_some(align_tok_path.as_path()),
            dc.vocab_size,
        )?;
        let lookup_tok = |sym: &str, fallback: u32| -> u32 {
            tokenizer
                .pieces
                .iter()
                .position(|p| p == sym)
                .map(|i| i as u32)
                .unwrap_or(fallback)
        };
        let lang_codes: Vec<String> = proc_j
            .pointer("/prompt_slots/language/values")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let lang_ids: Vec<i32> = lang_codes
            .iter()
            .map(|l| lookup_tok(&format!("<|{l}|>"), 21) as i32)
            .collect();
        let tc = TokenConfig {
            pad_id: cfg_j["pad_token_id"].as_u64().unwrap_or(2) as u32,
            eos_id: cfg_j["eos_token_id"].as_u64().unwrap_or(3) as u32,
            bos_id: cfg_j["bos_token_id"].as_u64().unwrap_or(4) as u32,
            decoder_start_id: cfg_j["decoder_start_token_id"].as_u64().unwrap_or(13_764) as u32,
            startofcontext_id: lookup_tok("<|startofcontext|>", 7),
            pnc_id: lookup_tok("<|pnc|>", 5),
            nopnc_id: lookup_tok("<|nopnc|>", 6),
            verbatim_id: lookup_tok("<|verbatim|>", 221),
            clean_id: lookup_tok("<|clean|>", 222),
            unklang_id: lookup_tok("<|unklang|>", 21),
            lang_codes,
            lang_ids,
        };

        let mut ac = ac;
        ac.blank_id = tokenizer.align_blank_id;

        let st_path = dir.join("model.safetensors");
        if !st_path.exists() {
            if dir.join("model.safetensors.index.json").exists() {
                return Err(EngineError::Format(
                    "sharded safetensors snapshots (model.safetensors.index.json) are not yet supported; convert to single model.safetensors or GGUF".into(),
                ));
            }
            return Err(EngineError::Format(format!(
                "missing model.safetensors in {}",
                dir.display()
            )));
        }
        let st = SafetensorsFile::open(&st_path)?;
        let adapter = HfTensorAdapter::new(&st, ac.word_timestamp_layer);
        let mel = MelFrontend::from_config(fe.clone())?;
        let model_name = format!(
            "cohere-transcribe-2.0 ({}L/{}L)",
            ec.num_layers, dc.num_layers
        );
        let config = Cohere2Config {
            model_name,
            frontend: fe,
            encoder: ec,
            decoder: dc,
            align: ac,
            tokens: tc,
        };
        let (backend, is_auto) = match backend {
            Some(b) => (b, false),
            None => {
                let pref = BackendPreference::from_env()?;
                (resolve_backend(pref)?, pref == BackendPreference::Auto)
            }
        };
        assemble_model(
            config,
            mel,
            tokenizer,
            &|name| adapter.contains(name),
            &|name| adapter.get_view(name),
            backend,
            quant_policy,
            is_auto,
            Some(&st_path),
        )
    }

    /// Returns the active [`BackendKind`] selected for this model.
    pub fn active_backend_kind(&self) -> BackendKind {
        self.backend.kind()
    }

    /// Returns a human-readable description of the active execution device.
    pub fn active_device_name(&self) -> &str {
        self.backend.device_name()
    }

    /// Returns `true` if GPU weights were loaded from the validated mmap'd sidecar cache.
    pub fn loaded_gpu_cache(&self) -> bool {
        #[cfg(any(
            feature = "wgpu",
            feature = "vulkan",
            feature = "metal",
            feature = "cuda",
            feature = "rocm",
            feature = "cubecl-cpu"
        ))]
        {
            self.gpu_session
                .as_ref()
                .is_some_and(|g| g.loaded_from_cache())
        }
        #[cfg(not(any(
            feature = "wgpu",
            feature = "vulkan",
            feature = "metal",
            feature = "cuda",
            feature = "rocm",
            feature = "cubecl-cpu"
        )))]
        {
            false
        }
    }

    /// Loads a Starling `cohere2` GGUF checkpoint using a user-facing [`BackendPreference`].
    pub fn load_gguf_with_preference(
        path: impl AsRef<Path>,
        pref: BackendPreference,
    ) -> Result<Self> {
        Self::load_gguf_with_options(path, pref, GpuQuantPolicy::from_env()?)
    }

    /// Loads a Starling `cohere2` GGUF checkpoint using explicit backend and GPU quantization policies.
    pub fn load_gguf_with_options(
        path: impl AsRef<Path>,
        pref: BackendPreference,
        quant_policy: GpuQuantPolicy,
    ) -> Result<Self> {
        if pref == BackendPreference::Auto {
            Self::load_gguf_inner(path, None, quant_policy)
        } else {
            Self::load_gguf_inner(path, Some(resolve_backend(pref)?), quant_policy)
        }
    }

    /// Loads a HuggingFace `CohereLabs/cohere-transcribe-2.0*` snapshot using a
    /// user-facing [`BackendPreference`].
    pub fn load_hf_snapshot_with_preference(
        dir: impl AsRef<Path>,
        pref: BackendPreference,
    ) -> Result<Self> {
        Self::load_hf_snapshot_with_options(dir, pref, GpuQuantPolicy::from_env()?)
    }

    /// Loads a HuggingFace `CohereLabs/cohere-transcribe-2.0*` snapshot using explicit
    /// backend and GPU quantization policies.
    pub fn load_hf_snapshot_with_options(
        dir: impl AsRef<Path>,
        pref: BackendPreference,
        quant_policy: GpuQuantPolicy,
    ) -> Result<Self> {
        if pref == BackendPreference::Auto {
            Self::load_hf_snapshot_inner(dir, None, quant_policy)
        } else {
            Self::load_hf_snapshot_inner(dir, Some(resolve_backend(pref)?), quant_policy)
        }
    }

    /// Returns the active [`GpuQuantPolicy`] when running on a device-resident GPU session.
    pub fn active_gpu_quant_policy(&self) -> Option<GpuQuantPolicy> {
        #[cfg(any(
            feature = "wgpu",
            feature = "vulkan",
            feature = "metal",
            feature = "cuda",
            feature = "rocm",
            feature = "cubecl-cpu"
        ))]
        {
            self.gpu_session.as_ref().map(|g| g.quant_policy())
        }
        #[cfg(not(any(
            feature = "wgpu",
            feature = "vulkan",
            feature = "metal",
            feature = "cuda",
            feature = "rocm",
            feature = "cubecl-cpu"
        )))]
        {
            None
        }
    }

    #[allow(clippy::type_complexity)]
    fn run_alignment_heads(
        &self,
        mel: &MelFeatures,
        t_enc: usize,
        tapped: &[(usize, Vec<f32>)],
        want_ctc: bool,
        want_boundary: bool,
        cancel: &CancelToken,
    ) -> Result<(Option<Vec<f32>>, Option<Vec<f32>>)> {
        // Run host-resident alignment heads on CPU SIMD to avoid wasteful per-op
        // H2D/D2H GPU round-trips (e.g. 4x SiLU round-trips inside WordBoundaryHead).
        let cpu = crate::backend::CpuSimdBackend::new();
        let mut ctc_logits = None;
        let mut boundary_logits = None;
        if let Some(ref heads) = self.alignment {
            for (layer_idx, hidden) in tapped {
                if want_ctc && *layer_idx == self.config.align.word_timestamp_layer {
                    let mut ctc = vec![0.0f32; t_enc * heads.ctc.out_features()];
                    cpu.linear(hidden, t_enc, &heads.ctc, &mut ctc)?;
                    ctc_logits = Some(ctc);
                }
                if want_boundary && *layer_idx == self.config.align.word_boundary_layer {
                    boundary_logits = Some(heads.boundary.forward(
                        &cpu,
                        &self.config.align,
                        self.config.encoder.subsampling_factor,
                        hidden,
                        t_enc,
                        mel,
                        cancel,
                    )?);
                }
            }
        }
        Ok((ctc_logits, boundary_logits))
    }

    /// Runs encoder + multimodal projector with independent toggles for the CTC
    /// head (`word_timestamp_layer`) and the dilated word-boundary head
    /// (`word_boundary_layer`), so CTC self-speculative drafting skips the
    /// expensive boundary head when word timestamps are not requested.
    #[allow(clippy::type_complexity)]
    pub fn run_encoder_with_heads(
        &self,
        mel: &MelFeatures,
        want_ctc: bool,
        want_boundary: bool,
        cancel: &CancelToken,
    ) -> Result<(Vec<f32>, usize, usize, Option<Vec<f32>>, Option<Vec<f32>>)> {
        let do_ctc = want_ctc && self.alignment.is_some();
        let do_boundary = want_boundary && self.alignment.is_some();
        let mut taps = Vec::with_capacity(2);
        if do_ctc {
            taps.push(self.config.align.word_timestamp_layer);
        }
        if do_boundary {
            taps.push(self.config.align.word_boundary_layer);
        }
        #[cfg(any(
            feature = "wgpu",
            feature = "vulkan",
            feature = "metal",
            feature = "cuda",
            feature = "rocm",
            feature = "cubecl-cpu"
        ))]
        if let Some(ref gpu) = self.gpu_session {
            let (sub_h, t_enc, valid_enc) = gpu.run_subsampler_dev(
                &mel.data,
                mel.n_frames,
                self.config.encoder.n_mels,
                mel.valid_frames,
                cancel,
            )?;
            let ctc_head = do_ctc.then(|| {
                let heads = self.alignment.as_ref().expect("alignment present");
                (self.config.align.word_timestamp_layer, &heads.ctc)
            });
            let mut gpu_taps = Vec::with_capacity(1);
            if do_boundary {
                gpu_taps.push(self.config.align.word_boundary_layer);
            }
            let (enc_proj_h, tapped, gpu_ctc) = gpu.run_encoder_from_handle_with_ctc(
                sub_h, t_enc, valid_enc, &gpu_taps, ctc_head, cancel,
            )?;
            let proj = gpu.read_f32(enc_proj_h, t_enc * self.projector.out_features())?;
            let (cpu_ctc, boundary_logits) = if (do_ctc && gpu_ctc.is_none()) || do_boundary {
                self.run_alignment_heads(
                    mel,
                    t_enc,
                    &tapped,
                    do_ctc && gpu_ctc.is_none(),
                    do_boundary,
                    cancel,
                )?
            } else {
                (None, None)
            };
            let ctc_logits = gpu_ctc.or(cpu_ctc);
            return Ok((proj, t_enc, valid_enc, ctc_logits, boundary_logits));
        }
        let cpu = crate::backend::CpuSimdBackend::new();
        let enc = self.encoder.forward(
            &cpu,
            &mel.data,
            mel.n_frames,
            mel.valid_frames,
            &taps,
            cancel,
        )?;
        let mut proj = vec![0.0f32; enc.n_frames * self.projector.out_features()];
        cpu.linear(&enc.hidden, enc.n_frames, &self.projector, &mut proj)?;

        let (ctc_logits, boundary_logits) = if do_ctc || do_boundary {
            self.run_alignment_heads(mel, enc.n_frames, &enc.tapped, do_ctc, do_boundary, cancel)?
        } else {
            (None, None)
        };
        Ok((
            proj,
            enc.n_frames,
            enc.valid_frames,
            ctc_logits,
            boundary_logits,
        ))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn decode_chunk_cpu(
        &self,
        mel: &MelFeatures,
        prompt_ids: &[i32],
        want_ctc: bool,
        alignment_ok: bool,
        spec_max_k: Option<usize>,
        draft_ids: &[i32],
        draft_max_k: usize,
        profile: bool,
        mel_ms: f64,
        cancel: &CancelToken,
    ) -> Result<(Vec<i32>, usize, usize, Option<Vec<f32>>, Option<Vec<f32>>)> {
        let tp = std::time::Instant::now();
        let (enc_proj, t_enc, valid_enc, ctc_logits, boundary_logits) =
            self.run_encoder_with_heads(mel, want_ctc, alignment_ok, cancel)?;
        let enc_ms = tp.elapsed().as_secs_f64() * 1000.0;
        cancel.check()?;
        let tp = std::time::Instant::now();
        let tokens = if !draft_ids.is_empty() {
            let mut drafter = CopyDrafter::with_overlap_defaults(draft_ids.to_vec(), draft_max_k);
            let mut propose = |prefix: &[i32], cap: usize| drafter.propose(prefix, cap);
            let mut spec = SpeculativeOptions {
                max_draft: draft_max_k,
                propose: &mut propose,
            };
            let (toks, stats) = self.decoder.decode_speculative(
                self.backend.as_ref(),
                &enc_proj,
                t_enc,
                valid_enc,
                prompt_ids,
                self.config.tokens.eos_id as i32,
                &mut spec,
                cancel,
            )?;
            if profile {
                eprintln!(
                    "  [PROFILE CPU DRAFT-SPEC] proposed={} accepted={} verify_steps={} single_steps={}",
                    stats.proposed, stats.accepted, stats.verify_steps, stats.single_steps
                );
            }
            toks
        } else if let (Some(max_k), Some(ctc)) = (spec_max_k, ctc_logits.as_deref()) {
            let ctc_vocab = self
                .alignment
                .as_ref()
                .map_or(self.config.align.vocab_size, |a| a.ctc.out_features());
            let argmax = ctc_argmax_ids_from_logits(ctc, valid_enc, ctc_vocab);
            let draft_src = collapse_ctc_to_decoder_ids(
                &argmax,
                self.config.align.blank_id as i32,
                &self.tokenizer.align_to_decoder,
            );
            let mut drafter = CopyDrafter::new(draft_src, max_k, 16);
            let mut propose = |prefix: &[i32], cap: usize| drafter.propose(prefix, cap);
            let mut spec = SpeculativeOptions {
                max_draft: max_k,
                propose: &mut propose,
            };
            let (toks, stats) = self.decoder.decode_speculative(
                self.backend.as_ref(),
                &enc_proj,
                t_enc,
                valid_enc,
                prompt_ids,
                self.config.tokens.eos_id as i32,
                &mut spec,
                cancel,
            )?;
            if profile {
                eprintln!(
                    "  [PROFILE SPEC] proposed={} accepted={} verify_steps={} single_steps={}",
                    stats.proposed, stats.accepted, stats.verify_steps, stats.single_steps
                );
            }
            toks
        } else {
            self.decoder
                .decode_greedy(
                    self.backend.as_ref(),
                    &enc_proj,
                    t_enc,
                    valid_enc,
                    prompt_ids,
                    self.config.tokens.eos_id as i32,
                    false,
                    cancel,
                )?
                .0
        };
        let dec_ms = tp.elapsed().as_secs_f64() * 1000.0;
        if profile {
            eprintln!(
                "  [PROFILE CPU t_enc={t_enc} n_tok={}] mel={mel_ms:.1}ms enc+sub+align={enc_ms:.1}ms dec={dec_ms:.1}ms",
                tokens.len()
            );
        }
        Ok((tokens, t_enc, valid_enc, ctc_logits, boundary_logits))
    }
}

impl AsrProvider for Cohere2Model {
    fn model_name(&self) -> &str {
        &self.config.model_name
    }

    fn sample_rate(&self) -> u32 {
        self.config.frontend.sample_rate
    }

    fn supported_languages(&self) -> &[String] {
        &self.config.tokens.lang_codes
    }

    fn supports_word_timestamps(&self) -> bool {
        self.alignment.is_some()
    }

    fn transcribe(
        &self,
        pcm: &[f32],
        options: &AsrOptions,
        cancel: &CancelToken,
    ) -> Result<Transcript> {
        cancel.check()?;
        if pcm.len() < self.config.frontend.hop_length {
            return Ok(Transcript {
                text: String::new(),
                words: (options.word_timestamps && self.alignment.is_some()).then(Vec::new),
            });
        }

        let prompt_ids = self.config.build_prompt(options);
        let chunks = split_audio_chunks_energy(pcm, &self.config.frontend);

        let mut full_text = String::new();
        let mut all_words: Vec<WordSpan> = Vec::new();
        let mut alignment_ok = options.word_timestamps && self.alignment.is_some();
        let spec_max_k: Option<usize> =
            if self.alignment.is_some() && !self.tokenizer.align_to_decoder.is_empty() {
                std::env::var("STARLING_COHERE2_SPECULATIVE")
                    .ok()
                    .and_then(|v| {
                        let t = v.trim().to_ascii_lowercase();
                        if t.is_empty() || matches!(t.as_str(), "0" | "false" | "no") {
                            None
                        } else {
                            let k = std::env::var("STARLING_COHERE2_SPECULATIVE_K")
                                .ok()
                                .and_then(|kv| kv.trim().parse::<usize>().ok())
                                .filter(|&kv| (1..=16).contains(&kv))
                                .unwrap_or(6);
                            Some(k)
                        }
                    })
            } else {
                None
            };
        let draft_ids: Vec<i32> = options
            .draft_text
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| self.tokenizer.encode_for_draft(s))
            .unwrap_or_default();
        let draft_max_k: usize = std::env::var("STARLING_COHERE2_DRAFT_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&k| (1..=15).contains(&k))
            .unwrap_or(12);
        let want_ctc = alignment_ok || (draft_ids.is_empty() && spec_max_k.is_some());

        let _profile = std::env::var("STARLING_PROFILE")
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "" | "0" | "false" | "no"
                )
            })
            .unwrap_or(false);
        for (start_s, end_s) in chunks {
            let chunk_pcm = &pcm[start_s..end_s];
            if chunk_pcm.len() < self.config.frontend.hop_length {
                continue;
            }
            cancel.check()?;
            let tp = std::time::Instant::now();
            let mel = self.mel.compute(chunk_pcm);
            let _mel_ms = tp.elapsed().as_secs_f64() * 1000.0;
            if mel.valid_frames == 0 {
                continue;
            }
            let (tokens, _t_enc, valid_enc, ctc_logits, boundary_logits) = {
                #[cfg(any(
                    feature = "wgpu",
                    feature = "vulkan",
                    feature = "metal",
                    feature = "cuda",
                    feature = "rocm",
                    feature = "cubecl-cpu"
                ))]
                if let Some(ref gpu) = self.gpu_session {
                    let ctc_head = want_ctc.then(|| {
                        let heads = self.alignment.as_ref().expect("alignment present");
                        (self.config.align.word_timestamp_layer, &heads.ctc)
                    });
                    let taps = if alignment_ok {
                        vec![self.config.align.word_boundary_layer]
                    } else {
                        Vec::new()
                    };
                    // Run ConvSubsampler -> Encoder (+ optional GPU CTC) -> Decoder 100% resident on GPU.
                    let tp = std::time::Instant::now();
                    let (sub_h, t_enc, valid_enc) = gpu.run_subsampler_dev(
                        &mel.data,
                        mel.n_frames,
                        self.config.encoder.n_mels,
                        mel.valid_frames,
                        cancel,
                    )?;
                    if _profile {
                        let _ = cubecl::future::block_on(gpu.client().sync());
                    }
                    let sub_ms = tp.elapsed().as_secs_f64() * 1000.0;
                    let tp = std::time::Instant::now();
                    let (enc_proj_dev, tapped, gpu_ctc) = gpu.run_encoder_from_handle_with_ctc(
                        sub_h, t_enc, valid_enc, &taps, ctc_head, cancel,
                    )?;
                    if _profile {
                        let _ = cubecl::future::block_on(gpu.client().sync());
                    }
                    let enc_ms = tp.elapsed().as_secs_f64() * 1000.0;
                    cancel.check()?;
                    let tp = std::time::Instant::now();
                    let (tokens, spec_stats) = if !draft_ids.is_empty() {
                        let mut drafter =
                            CopyDrafter::with_overlap_defaults(draft_ids.clone(), draft_max_k);
                        let mut propose = |prefix: &[i32], cap: usize| drafter.propose(prefix, cap);
                        let mut spec = SpeculativeOptions {
                            max_draft: draft_max_k,
                            propose: &mut propose,
                        };
                        let (toks, stats) = gpu.decode_speculative_dev(
                            &enc_proj_dev,
                            t_enc,
                            valid_enc,
                            &prompt_ids,
                            self.config.tokens.eos_id as i32,
                            &mut spec,
                            cancel,
                        )?;
                        (toks, Some(stats))
                    } else if let (Some(max_k), Some(ctc)) = (spec_max_k, gpu_ctc.as_deref()) {
                        let ctc_vocab = self
                            .alignment
                            .as_ref()
                            .map_or(self.config.align.vocab_size, |a| a.ctc.out_features());
                        let argmax = ctc_argmax_ids_from_logits(ctc, valid_enc, ctc_vocab);
                        let draft_src = collapse_ctc_to_decoder_ids(
                            &argmax,
                            self.config.align.blank_id as i32,
                            &self.tokenizer.align_to_decoder,
                        );
                        let mut drafter = CopyDrafter::new(draft_src, max_k, 16);
                        let mut propose = |prefix: &[i32], cap: usize| drafter.propose(prefix, cap);
                        let mut spec = SpeculativeOptions {
                            max_draft: max_k,
                            propose: &mut propose,
                        };
                        let (toks, stats) = gpu.decode_speculative_dev(
                            &enc_proj_dev,
                            t_enc,
                            valid_enc,
                            &prompt_ids,
                            self.config.tokens.eos_id as i32,
                            &mut spec,
                            cancel,
                        )?;
                        (toks, Some(stats))
                    } else {
                        let toks = gpu.decode_greedy_dev(
                            &enc_proj_dev,
                            t_enc,
                            valid_enc,
                            &prompt_ids,
                            self.config.tokens.eos_id as i32,
                            cancel,
                        )?;
                        (toks, None)
                    };
                    let dec_ms = tp.elapsed().as_secs_f64() * 1000.0;
                    let tp = std::time::Instant::now();
                    let (ctc, bnd) = if alignment_ok {
                        let (cpu_ctc, bnd) = self.run_alignment_heads(
                            &mel,
                            t_enc,
                            &tapped,
                            gpu_ctc.is_none(),
                            true,
                            cancel,
                        )?;
                        (gpu_ctc.or(cpu_ctc), bnd)
                    } else {
                        (None, None)
                    };
                    let aln_ms = tp.elapsed().as_secs_f64() * 1000.0;
                    if _profile {
                        if let Some(st) = spec_stats {
                            eprintln!(
                                "  [PROFILE GPU SPEC] proposed={} accepted={} verify_steps={} single_steps={}",
                                st.proposed, st.accepted, st.verify_steps, st.single_steps
                            );
                        }
                        eprintln!(
                            "  [PROFILE GPU t_enc={t_enc} n_tok={}] mel={_mel_ms:.1}ms sub={sub_ms:.1}ms enc={enc_ms:.1}ms dec={dec_ms:.1}ms align={aln_ms:.1}ms",
                            tokens.len()
                        );
                    }
                    (tokens, t_enc, valid_enc, ctc, bnd)
                } else {
                    self.decode_chunk_cpu(
                        &mel,
                        &prompt_ids,
                        want_ctc,
                        alignment_ok,
                        spec_max_k,
                        &draft_ids,
                        draft_max_k,
                        _profile,
                        _mel_ms,
                        cancel,
                    )?
                }
                #[cfg(not(any(
                    feature = "wgpu",
                    feature = "vulkan",
                    feature = "metal",
                    feature = "cuda",
                    feature = "rocm",
                    feature = "cubecl-cpu"
                )))]
                {
                    self.decode_chunk_cpu(
                        &mel,
                        &prompt_ids,
                        want_ctc,
                        alignment_ok,
                        spec_max_k,
                        &draft_ids,
                        draft_max_k,
                        _profile,
                        _mel_ms,
                        cancel,
                    )?
                }
            };

            let (chunk_text, piece_spans) = self.tokenizer.decode_with_spans(&tokens);
            if chunk_text.is_empty() {
                continue;
            }
            if !full_text.is_empty() {
                full_text.push(' ');
            }
            let text_offset = full_text.len();
            full_text.push_str(&chunk_text);

            if alignment_ok {
                cancel.check()?;
                let chunk_off_s = start_s as f32 / self.config.frontend.sample_rate as f32;
                let chunk_dur_s = chunk_pcm.len() as f32 / self.config.frontend.sample_rate as f32;
                let ok = align_chunk_words(
                    &self.config.align,
                    self.config.encoder.subsampling_factor,
                    self.config.frontend.hop_length,
                    self.config.frontend.sample_rate,
                    &self.tokenizer,
                    ctc_logits.as_deref().unwrap_or(&[]),
                    valid_enc,
                    boundary_logits.as_deref(),
                    mel.n_frames,
                    &chunk_text,
                    &piece_spans,
                    options.language.as_deref(),
                    text_offset,
                    chunk_off_s,
                    chunk_dur_s,
                    &mut all_words,
                );
                if !ok {
                    alignment_ok = false;
                    all_words.clear();
                }
            }
        }

        cancel.check()?;
        Ok(Transcript {
            text: full_text,
            words: (options.word_timestamps && alignment_ok).then_some(all_words),
        })
    }
}
