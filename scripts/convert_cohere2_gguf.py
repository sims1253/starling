#!/usr/bin/env python3
"""Convert Cohere Transcribe 2 (2.0 or 2.0-nano) safetensors to Starling GGUF.

Supports both ``CohereLabs/cohere-transcribe-2.0`` (2B, 48 enc / 8 dec layers)
and ``CohereLabs/cohere-transcribe-2.0-nano`` (450M, 24 enc / 4 dec layers):
every dimension is read from ``config.json`` and stored as ``cohere2.*`` GGUF
metadata so one native engine serves both models.

All learned weights stay BF16 (the checkpoint dtype). 1x1 convolutions
(encoder pointwise convs, alignment CTC/pointwise/out heads) are squeezed from
[out, in, 1] to [out, in] so they run as standard 2D linear matmuls and remain
quantizable by starling-quantize.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors import safe_open


DEFAULT_MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"


def _resolve_snapshot(model_id: str, snapshot: Path | None) -> Path:
    if snapshot is not None:
        return snapshot
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            model_id,
            ignore_patterns=["assets/*", "tests/*", "fp8_scales.safetensors"],
        )
    )


def map_tensor_name(
    name: str, *, word_timestamp_layer: int
) -> tuple[str | None, bool]:
    """Map checkpoint tensor name -> (gguf_name, squeeze_last_dim_if_1).

    Returns ``(None, False)`` for intentionally skipped non-weight buffers.
    Raises ``KeyError`` on any unexpected tensor name so checkpoint additions
    never silently drop weights.
    """
    # Preprocessor buffers: we compute exact F32 mel_filters + hann window
    # matching CohereAsrFeatureExtractor (the checkpoint buffers are BF16).
    if name in ("preprocessor.featurizer.fb", "preprocessor.featurizer.window"):
        return None, False
    # BatchNorm tracking counter (int64 scalar, unused at inference).
    if name.endswith(".conv.batch_norm.num_batches_tracked"):
        return None, False

    # ---- Encoder subsampler ----
    sub_map = {
        "encoder.pre_encode.conv.0.weight": "enc.sub.conv0.weight",
        "encoder.pre_encode.conv.0.bias": "enc.sub.conv0.bias",
        "encoder.pre_encode.conv.2.weight": "enc.sub.conv2.weight",
        "encoder.pre_encode.conv.2.bias": "enc.sub.conv2.bias",
        "encoder.pre_encode.conv.3.weight": "enc.sub.conv3.weight",
        "encoder.pre_encode.conv.3.bias": "enc.sub.conv3.bias",
        "encoder.pre_encode.conv.5.weight": "enc.sub.conv5.weight",
        "encoder.pre_encode.conv.5.bias": "enc.sub.conv5.bias",
        "encoder.pre_encode.conv.6.weight": "enc.sub.conv6.weight",
        "encoder.pre_encode.conv.6.bias": "enc.sub.conv6.bias",
        "encoder.pre_encode.out.weight": "enc.sub.out.weight",
        "encoder.pre_encode.out.bias": "enc.sub.out.bias",
        "encoder.final_norm.weight": "enc.final_norm.weight",
    }
    if name in sub_map:
        return sub_map[name], False

    # ---- Encoder layers ----
    m = re.match(r"^encoder\.layers\.(\d+)\.(.+)$", name)
    if m:
        idx, rest = m.group(1), m.group(2)
        enc_repl = {
            "norm_feed_forward1.weight": ("ffn1_norm.weight", False),
            "feed_forward1.gate_proj.weight": ("ffn1.gate.weight", False),
            "feed_forward1.gate_proj.bias": ("ffn1.gate.bias", False),
            "feed_forward1.up_proj.weight": ("ffn1.up.weight", False),
            "feed_forward1.up_proj.bias": ("ffn1.up.bias", False),
            "feed_forward1.down_proj.weight": ("ffn1.down.weight", False),
            "feed_forward1.down_proj.bias": ("ffn1.down.bias", False),
            "norm_self_att.weight": ("attn_norm.weight", False),
            "self_attn.linear_q.weight": ("attn.q.weight", False),
            "self_attn.linear_k.weight": ("attn.k.weight", False),
            "self_attn.linear_v.weight": ("attn.v.weight", False),
            "self_attn.linear_out.weight": ("attn.o.weight", False),
            "self_attn.linear_out.bias": ("attn.o.bias", False),
            "self_attn.q_norm.weight": ("attn.q_norm.weight", False),
            "self_attn.k_norm.weight": ("attn.k_norm.weight", False),
            "norm_conv.weight": ("conv_norm.weight", False),
            "conv.pointwise_conv1.weight": ("conv.pw1.weight", True),
            "conv.pointwise_conv1.bias": ("conv.pw1.bias", False),
            "conv.depthwise_conv.weight": ("conv.dw.weight", False),
            "conv.depthwise_conv.bias": ("conv.dw.bias", False),
            "conv.batch_norm.weight": ("conv.bn.weight", False),
            "conv.batch_norm.bias": ("conv.bn.bias", False),
            "conv.batch_norm.running_mean": ("conv.bn.mean", False),
            "conv.batch_norm.running_var": ("conv.bn.var", False),
            "conv.pointwise_conv2.weight": ("conv.pw2.weight", True),
            "conv.pointwise_conv2.bias": ("conv.pw2.bias", False),
            "norm_feed_forward2.weight": ("ffn2_norm.weight", False),
            "feed_forward2.gate_proj.weight": ("ffn2.gate.weight", False),
            "feed_forward2.gate_proj.bias": ("ffn2.gate.bias", False),
            "feed_forward2.up_proj.weight": ("ffn2.up.weight", False),
            "feed_forward2.up_proj.bias": ("ffn2.up.bias", False),
            "feed_forward2.down_proj.weight": ("ffn2.down.weight", False),
            "feed_forward2.down_proj.bias": ("ffn2.down.bias", False),
        }
        if rest in enc_repl:
            suffix, sq = enc_repl[rest]
            return f"enc.blk.{idx}.{suffix}", sq

    # ---- Decoder + projector ----
    dec_top = {
        "transf_decoder._decoder.embedding.token_embedding.weight": "dec.embed.weight",
        "transf_decoder._decoder.encoder_bridge.weight": "proj.weight",
        "transf_decoder._decoder.final_norm.weight": "dec.final_norm.weight",
    }
    if name in dec_top:
        return dec_top[name], False

    m = re.match(r"^transf_decoder\._decoder\.layers\.(\d+)\.(.+)$", name)
    if m:
        idx, rest = m.group(1), m.group(2)
        dec_repl = {
            "self_norm.weight": "self_norm.weight",
            "self_attention.q_proj.weight": "self.q.weight",
            "self_attention.k_proj.weight": "self.k.weight",
            "self_attention.v_proj.weight": "self.v.weight",
            "self_attention.o_proj.weight": "self.o.weight",
            "self_attention.q_norm.weight": "self.q_norm.weight",
            "self_attention.k_norm.weight": "self.k_norm.weight",
            "cross_norm.weight": "cross_norm.weight",
            "cross_attention.q_proj.weight": "cross.q.weight",
            "cross_attention.k_proj.weight": "cross.k.weight",
            "cross_attention.v_proj.weight": "cross.v.weight",
            "cross_attention.o_proj.weight": "cross.o.weight",
            "cross_attention.q_norm.weight": "cross.q_norm.weight",
            "cross_attention.k_norm.weight": "cross.k_norm.weight",
            "ffn_norm.weight": "ffn_norm.weight",
            "ffn.gate_proj.weight": "ffn.gate.weight",
            "ffn.up_proj.weight": "ffn.up.weight",
            "ffn.down_proj.weight": "ffn.down.weight",
        }
        if rest in dec_repl:
            return f"dec.blk.{idx}.{dec_repl[rest]}", False

    # ---- Alignment heads (word timestamps + word boundaries) ----
    ctc_prefix = f"aux_ctc.heads.{word_timestamp_layer}.net.1."
    if name == ctc_prefix + "weight":
        return "align.ctc.weight", True
    if name == ctc_prefix + "bias":
        return "align.ctc.bias", False

    align_top = {
        "aux_ctc.boundary_head.enc_proj.weight": ("align.enc_proj.weight", False),
        "aux_ctc.boundary_head.enc_proj.bias": ("align.enc_proj.bias", False),
        "aux_ctc.boundary_head.sub": ("align.sub", False),
        "aux_ctc.boundary_head.mel_proj.weight": ("align.mel_proj.weight", False),
        "aux_ctc.boundary_head.mel_proj.bias": ("align.mel_proj.bias", False),
        "aux_ctc.boundary_head.out.weight": ("align.out.weight", True),
        "aux_ctc.boundary_head.out.bias": ("align.out.bias", False),
    }
    if name in align_top:
        return align_top[name]

    m = re.match(r"^aux_ctc\.boundary_head\.blocks\.(\d+)\.(.+)$", name)
    if m:
        idx, rest = m.group(1), m.group(2)
        blk_repl = {
            "norm.weight": ("norm.weight", False),
            "norm.bias": ("norm.bias", False),
            "conv.weight": ("conv.weight", False),
            "conv.bias": ("conv.bias", False),
            "pw.weight": ("pw.weight", True),
            "pw.bias": ("pw.bias", False),
        }
        if rest in blk_repl:
            suffix, sq = blk_repl[rest]
            return f"align.blk.{idx}.{suffix}", sq

    raise KeyError(f"unmapped Cohere Transcribe 2 tensor: {name!r}")


def add_metadata(
    w: gguf.GGUFWriter,
    cfg: dict,
    proc_cfg: dict,
    gen_cfg: dict,
    tok_data: dict,
    align_tok_data: dict,
) -> None:
    V = gguf.GGUFValueType
    w.add_key_value("starling.format_version", 1, V.UINT32)
    w.add_string("starling.numeric_profile", "bf16_exact")

    enc = cfg["encoder_config"]
    dec = cfg["decoder_config"]
    aln = cfg["alignment_head_config"]
    fe = proc_cfg["feature_extractor"]

    def u32(k: str, v: int) -> None:
        w.add_key_value("cohere2." + k, int(v), V.UINT32)

    def f32(k: str, v: float) -> None:
        w.add_key_value("cohere2." + k, float(v), V.FLOAT32)

    # Frontend
    u32("frontend.sample_rate", fe["sampling_rate"])
    u32("frontend.n_fft", fe["n_fft"])
    u32("frontend.win_length", fe["win_length"])
    u32("frontend.hop_length", fe["hop_length"])
    u32("frontend.n_mels", fe["feature_size"])
    f32("frontend.preemphasis", fe["preemphasis"])
    f32("frontend.log_zero_guard", float(2**-24))
    f32("frontend.dither", fe.get("dither", 1e-5))
    f32("frontend.max_audio_clip_s", fe.get("max_audio_clip_s", 35.0))
    f32("frontend.overlap_chunk_second", fe.get("overlap_chunk_second", 5.0))
    u32("frontend.min_energy_window_samples", fe.get("min_energy_window_samples", 1600))

    # Encoder
    enc_heads = enc["num_attention_heads"]
    enc_head_dim = enc.get("head_dim", enc["hidden_size"] // enc_heads)
    u32("enc.hidden_size", enc["hidden_size"])
    u32("enc.num_layers", enc["num_hidden_layers"])
    u32("enc.num_heads", enc_heads)
    u32("enc.head_dim", enc_head_dim)
    u32("enc.intermediate_size", enc["intermediate_size"])
    u32("enc.conv_kernel_size", enc["conv_kernel_size"])
    u32("enc.subsampling_factor", enc["subsampling_factor"])
    u32("enc.subsampling_conv_channels", enc["subsampling_conv_channels"])
    u32("enc.subsampling_conv_kernel_size", enc["subsampling_conv_kernel_size"])
    u32("enc.subsampling_conv_stride", enc["subsampling_conv_stride"])
    f32("enc.rms_norm_eps", enc["rms_norm_eps"])
    f32("enc.rope_theta", enc["rope_parameters"]["rope_theta"])
    f32("enc.ffn_residual_scale", enc.get("feed_forward_residual_scale", 0.5))

    # Decoder
    u32("dec.vocab_size", dec["vocab_size"])
    u32("dec.hidden_size", dec["hidden_size"])
    u32("dec.num_layers", dec["num_hidden_layers"])
    u32("dec.num_heads", dec["num_attention_heads"])
    u32("dec.num_kv_heads", dec["num_key_value_heads"])
    u32("dec.head_dim", dec["head_dim"])
    u32("dec.intermediate_size", dec["intermediate_size"])
    u32("dec.max_position_embeddings", dec["max_position_embeddings"])
    f32("dec.rms_norm_eps", dec["rms_norm_eps"])
    f32("dec.rope_theta", dec["rope_parameters"]["rope_theta"])
    u32("dec.max_length", gen_cfg.get("max_length", 512))

    # Alignment heads
    u32("align.word_timestamp_layer", aln["word_timestamp_layer"])
    u32("align.vocab_size", aln["vocab_size"])
    u32("align.word_boundary_layer", aln["word_boundary_layer"])
    u32("align.hidden_size", aln["hidden_size"])
    u32("align.kernel_size", aln["kernel_size"])
    w.add_key_value(
        "cohere2.align.dilations",
        [int(d) for d in aln["word_boundary_dilations"]],
        V.ARRAY,
        V.INT32,
    )
    u32("align.boundary_window_frames", proc_cfg.get("word_boundary_window_frames", 48))
    f32("align.boundary_penalty", proc_cfg.get("word_boundary_penalty", 0.05))
    u32(
        "align.boundary_min_duration_frames",
        proc_cfg.get("word_boundary_min_duration_frames", 6),
    )

    # Tokenizer + prompt special IDs
    vocab = tok_data["model"]["vocab"]
    added = {t["content"]: t["id"] for t in tok_data.get("added_tokens", [])}

    def tid(sym: str) -> int:
        if sym in added:
            return int(added[sym])
        if sym in vocab:
            return int(vocab[sym])
        raise KeyError(f"missing required token {sym!r} in tokenizer.json")

    u32("token.pad_id", cfg["pad_token_id"])
    u32("token.eos_id", cfg["eos_token_id"])
    u32("token.bos_id", cfg["bos_token_id"])
    u32("token.decoder_start_id", cfg["decoder_start_token_id"])
    u32("token.startofcontext_id", tid("<|startofcontext|>"))
    u32("token.pnc_id", tid("<|pnc|>"))
    u32("token.nopnc_id", tid("<|nopnc|>"))
    u32("token.verbatim_id", tid("<|verbatim|>"))
    u32("token.clean_id", tid("<|clean|>"))
    u32("token.unklang_id", tid("<|unklang|>"))

    default_prompt = [
        cfg["decoder_start_token_id"],
        tid("<|startofcontext|>"),
        tid("<|startoftranscript|>"),
        tid("<|pnc|>"),
        tid("<|verbatim|>"),
        tid("<|unklang|>"),
    ]
    w.add_key_value("cohere2.prompt_default", default_prompt, V.ARRAY, V.INT32)

    langs = proc_cfg["prompt_slots"]["language"]["values"]
    lang_ids = [tid(f"<|{lang}|>") for lang in langs]
    w.add_array("cohere2.lang_codes", langs)
    w.add_key_value("cohere2.lang_ids", lang_ids, V.ARRAY, V.INT32)

    # Main tokenizer table
    vocab_size = dec["vocab_size"]
    tokens: list[str | None] = [None] * vocab_size
    for sym, i in vocab.items():
        if i < vocab_size:
            tokens[i] = sym
    special: set[int] = set()
    for item in tok_data.get("added_tokens", []):
        i = item["id"]
        if i < vocab_size:
            tokens[i] = item["content"]
            if item.get("special", False):
                special.add(i)
    for i, sym in enumerate(tokens):
        if sym is None:
            tokens[i] = f"[PAD{i}]"
    w.add_tokenizer_model("spm")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * len(tokens))
    w.add_token_types(
        [
            gguf.TokenType.CONTROL if i in special else gguf.TokenType.NORMAL
            for i in range(len(tokens))
        ]
    )
    w.add_eos_token_id(cfg["eos_token_id"])
    w.add_pad_token_id(cfg["pad_token_id"])

    # Alignment tokenizer vocabulary (used by C++ forced aligner)
    aln_vocab = align_tok_data["model"]["vocab"]
    aln_size = aln["vocab_size"]
    aln_tokens: list[str | None] = [None] * aln_size
    for sym, i in aln_vocab.items():
        if i < aln_size:
            aln_tokens[i] = sym
    for item in align_tok_data.get("added_tokens", []):
        i = item["id"]
        if i < aln_size:
            aln_tokens[i] = item["content"]
    for i, sym in enumerate(aln_tokens):
        if sym is None:
            aln_tokens[i] = f"[ALN{i}]"
    aln_blank_id = aln_vocab.get("▁", 0)
    u32("align.blank_id", aln_blank_id)
    w.add_array("cohere2.align.tokens", aln_tokens)
    aln_merges = align_tok_data["model"].get("merges", [])
    aln_merges = [" ".join(x) if isinstance(x, list) else x for x in aln_merges]
    if aln_merges:
        w.add_array("cohere2.align.merges", aln_merges)


def build_frontend_tensors(fe: dict) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact F32 mel filterbank [n_mels, n_fft//2+1] + non-periodic Hann window."""
    from transformers.audio_utils import mel_filter_bank

    n_fft = fe["n_fft"]
    win_length = fe["win_length"]
    n_mels = fe["feature_size"]
    sr = fe["sampling_rate"]
    mel = mel_filter_bank(
        num_frequency_bins=n_fft // 2 + 1,
        num_mel_filters=n_mels,
        min_frequency=0.0,
        max_frequency=sr / 2.0,
        sampling_rate=sr,
        norm="slaney",
        mel_scale="slaney",
    )
    # mel is (n_bins, n_mels); transpose to (n_mels, n_bins) so ggml ne = [n_bins, n_mels].
    mel_t = np.ascontiguousarray(mel.T, dtype=np.float32)
    window = torch.hann_window(win_length, periodic=False).numpy().astype(np.float32)
    return mel_t, np.ascontiguousarray(window)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--snapshot", type=Path, default=None)
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output GGUF path (default: models/<model-name>-bf16-exact.gguf)",
    )
    args = ap.parse_args()
    if args.output is None:
        slug = args.model_id.rstrip("/").split("/")[-1].lower()
        args.output = Path("models") / f"{slug}-bf16-exact.gguf"

    snapshot = _resolve_snapshot(args.model_id, args.snapshot)
    cfg = json.loads((snapshot / "config.json").read_text())
    proc_cfg = json.loads((snapshot / "processor_config.json").read_text())
    gen_cfg = json.loads((snapshot / "generation_config.json").read_text())
    tok_data = json.loads((snapshot / "tokenizer.json").read_text())
    align_tok_data = json.loads(
        (snapshot / "alignment_tokenizer" / "tokenizer.json").read_text()
    )

    if cfg.get("model_type") != "cohere_asr_v2":
        raise SystemExit(f"expected model_type=cohere_asr_v2, got {cfg.get('model_type')!r}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(args.output, "cohere2", use_temp_file=True)
    add_metadata(w, cfg, proc_cfg, gen_cfg, tok_data, align_tok_data)

    wt_layer = int(cfg["alignment_head_config"]["word_timestamp_layer"])
    learned = 0
    skipped = []
    dtypes = set()
    with safe_open(snapshot / "model.safetensors", framework="pt", device="cpu") as f:
        for source in sorted(f.keys()):
            target, squeeze_last = map_tensor_name(source, word_timestamp_layer=wt_layer)
            if target is None:
                skipped.append(source)
                continue
            t = f.get_tensor(source)
            dtypes.add(str(t.dtype))
            if t.dtype is not torch.bfloat16:
                raise TypeError(f"{source}: expected BF16, found {t.dtype}")
            if squeeze_last:
                assert t.ndim == 3 and t.shape[-1] == 1, f"{source}: bad 1x1 shape {tuple(t.shape)}"
                t = t.squeeze(-1)
            shape = tuple(t.shape)
            a = np.ascontiguousarray(t.view(torch.uint16).numpy()).reshape(shape)
            w.add_tensor(
                target, a, raw_shape=shape, raw_dtype=gguf.GGMLQuantizationType.BF16
            )
            learned += 1

    mel_fb, window = build_frontend_tensors(proc_cfg["feature_extractor"])
    w.add_tensor("audio.mel_filters", mel_fb)
    w.add_tensor("audio.mel_window", window)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(
        f"wrote {args.output}: {learned + 2} tensors ({learned} learned + mel/window), "
        f"skipped {len(skipped)}, source dtypes={sorted(dtypes)}"
    )


if __name__ == "__main__":
    main()
