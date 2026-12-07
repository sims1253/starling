#!/usr/bin/env python3
"""Standalone PyTorch reference + golden capture for Cohere Transcribe 2.

Implements the exact math of HuggingFace transformers' ``cohere_asr_v2``
(``CohereAsrFeatureExtractor`` + ``CohereAsrV2ForConditionalGeneration``)
directly against the safetensors checkpoint so goldens can be captured without
requiring an unreleased transformers main checkout.
"""
from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.audio_utils import mel_filter_bank


DEFAULT_MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
EPSILON = 1e-5
LOG_ZERO_GUARD = 2**-24


def read_wav_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported wav sample width {sw}")
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=-1)
    return pcm, sr


def extract_mel(
    pcm: np.ndarray,
    fe: dict,
    *,
    dither: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror CohereAsrFeatureExtractor exactly for a single clip (<= 30s)."""
    n_fft = fe["n_fft"]
    win_length = fe["win_length"]
    hop_length = fe["hop_length"]
    n_mels = fe["feature_size"]
    sr = fe["sampling_rate"]
    preemph = fe["preemphasis"]
    dither_val = fe.get("dither", 1e-5) if dither is None else dither

    wav = torch.from_numpy(pcm.astype(np.float32)).unsqueeze(0)  # (1, S)
    audio_len = wav.shape[1]

    if dither_val > 0:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(audio_len)
        wav = wav + dither_val * torch.randn(audio_len, dtype=torch.float32, generator=gen).unsqueeze(0)

    if preemph:
        wav = torch.cat([wav[:, :1], wav[:, 1:] - preemph * wav[:, :-1]], dim=1)

    window = torch.hann_window(win_length, periodic=False)
    stft = torch.stft(
        wav,
        n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        return_complex=True,
        pad_mode="constant",
    )
    mags = torch.view_as_real(stft)
    mags = torch.sqrt(mags.pow(2).sum(-1)).pow(2)

    mel_fb = mel_filter_bank(
        num_frequency_bins=n_fft // 2 + 1,
        num_mel_filters=n_mels,
        min_frequency=0.0,
        max_frequency=sr / 2.0,
        sampling_rate=sr,
        norm="slaney",
        mel_scale="slaney",
    )
    mel_fb = torch.from_numpy(np.ascontiguousarray(mel_fb.T, dtype=np.float32))
    mel = torch.log(mel_fb @ mags + LOG_ZERO_GUARD).permute(0, 2, 1)  # (1, T, M)

    feat_len = (audio_len + (n_fft // 2) * 2 - n_fft) // hop_length
    attn_mask = torch.arange(mel.shape[1]).unsqueeze(0) < feat_len  # (1, T)
    mask = attn_mask.unsqueeze(-1)
    mel_masked = mel * mask
    mean = (mel_masked.sum(dim=1) / feat_len).unsqueeze(1)
    var = ((mel_masked - mean) ** 2 * mask).sum(dim=1) / (feat_len - 1)
    std = torch.sqrt(var).unsqueeze(1)
    mel = ((mel - mean) / (std + EPSILON)) * mask
    return mel, attn_mask


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(dt)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def rope_cos_sin(seq_len: int, head_dim: int, theta: float, dtype: torch.dtype, offset: int = 0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(offset, offset + seq_len, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype)[None, None, :, :], emb.sin().to(dtype)[None, None, :, :]


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def subsampling_out_len(length: int, kernel_size: int = 3, stride: int = 2, num_layers: int = 3) -> int:
    pad2 = ((kernel_size - 1) // 2) * 2
    add_pad = pad2 - kernel_size
    out = float(length)
    for _ in range(num_layers):
        out = math.floor((out + add_pad) / stride + 1.0)
    return int(out)


@torch.no_grad()
def run_reference(
    snapshot: Path,
    wav_path: Path,
    *,
    dither: float | None = None,
    language: str | None = None,
    transcript_mode: str = "verbatim",
    dump_components: Path | None = None,
) -> dict:
    cfg = json.loads((snapshot / "config.json").read_text())
    proc_cfg = json.loads((snapshot / "processor_config.json").read_text())
    enc_cfg = cfg["encoder_config"]
    dec_cfg = cfg["decoder_config"]
    fe = proc_cfg["feature_extractor"]

    tok = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    pcm, sr = read_wav_f32(wav_path)
    assert sr == 16000, f"expected 16kHz wav, got {sr}"

    mel_f32, attn_mask = extract_mel(pcm, fe, dither=dither)
    dtype = torch.bfloat16
    x = mel_f32.to(dtype)

    weights: dict[str, torch.Tensor] = {}
    with safe_open(snapshot / "model.safetensors", framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("preprocessor.") or k.startswith("aux_ctc."):
                continue
            weights[k] = f.get_tensor(k)

    def W(name: str) -> torch.Tensor:
        return weights[name]

    # ---- Subsampler ----
    h = (x * attn_mask[:, :, None].to(dtype)).unsqueeze(1)  # (1, 1, T, 128)
    cur_len = int(attn_mask.sum().item())

    def mask_conv(t: torch.Tensor, cl: int) -> torch.Tensor:
        m = torch.arange(t.shape[2]) < cl
        return t * m[None, None, :, None]

    # conv.0 (full 1->256, k=3, s=2, p=1) + silu
    h = F.conv2d(h, W("encoder.pre_encode.conv.0.weight"), W("encoder.pre_encode.conv.0.bias"), stride=2, padding=1)
    cur_len = (cur_len + 2 - 3) // 2 + 1
    h = mask_conv(h, cur_len)
    h = F.silu(h)

    for dw_i, pw_i in [(2, 3), (5, 6)]:
        c = enc_cfg["subsampling_conv_channels"]
        h = F.conv2d(
            h,
            W(f"encoder.pre_encode.conv.{dw_i}.weight"),
            W(f"encoder.pre_encode.conv.{dw_i}.bias"),
            stride=2,
            padding=1,
            groups=c,
        )
        cur_len = (cur_len + 2 - 3) // 2 + 1
        h = mask_conv(h, cur_len)
        h = F.conv2d(
            h,
            W(f"encoder.pre_encode.conv.{pw_i}.weight"),
            W(f"encoder.pre_encode.conv.{pw_i}.bias"),
            stride=1,
            padding=0,
        )
        h = mask_conv(h, cur_len)
        h = F.silu(h)

    h = h.transpose(1, 2).reshape(1, h.shape[2], -1)
    h = F.linear(h, W("encoder.pre_encode.out.weight"), W("encoder.pre_encode.out.bias"))
    sub_out = h.clone()

    # ---- Encoder blocks ----
    T_enc = h.shape[1]
    enc_eps = enc_cfg["rms_norm_eps"]
    enc_heads = enc_cfg["num_attention_heads"]
    enc_head_dim = enc_cfg["hidden_size"] // enc_heads
    enc_theta = enc_cfg["rope_parameters"]["rope_theta"]
    cos_e, sin_e = rope_cos_sin(T_enc, enc_head_dim, enc_theta, dtype)

    out_len = subsampling_out_len(int(attn_mask.sum().item()))
    enc_mask = torch.arange(T_enc)[None, :] < out_len  # (1, T_enc)
    # Bidirectional additive mask: 0 for valid, -inf for masked
    attn_mask_e = torch.where(enc_mask[:, None, None, :], 0.0, float("-inf")).to(dtype)

    for i in range(enc_cfg["num_hidden_layers"]):
        p = f"encoder.layers.{i}."
        # FFN1
        r = h
        u = rms_norm(h, W(p + "norm_feed_forward1.weight"), enc_eps)
        g = F.silu(F.linear(u, W(p + "feed_forward1.gate_proj.weight"), W(p + "feed_forward1.gate_proj.bias")))
        v = F.linear(u, W(p + "feed_forward1.up_proj.weight"), W(p + "feed_forward1.up_proj.bias"))
        h = r + 0.5 * F.linear(g * v, W(p + "feed_forward1.down_proj.weight"), W(p + "feed_forward1.down_proj.bias"))

        # Self-Attn
        r = h
        u = rms_norm(h, W(p + "norm_self_att.weight"), enc_eps)
        q = rms_norm(F.linear(u, W(p + "self_attn.linear_q.weight")).view(1, T_enc, enc_heads, enc_head_dim), W(p + "self_attn.q_norm.weight"), enc_eps).transpose(1, 2)
        k = rms_norm(F.linear(u, W(p + "self_attn.linear_k.weight")).view(1, T_enc, enc_heads, enc_head_dim), W(p + "self_attn.k_norm.weight"), enc_eps).transpose(1, 2)
        v = F.linear(u, W(p + "self_attn.linear_v.weight")).view(1, T_enc, enc_heads, enc_head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos_e, sin_e)
        scores = torch.matmul(q, k.transpose(2, 3)) * (enc_head_dim**-0.5)
        scores = scores + attn_mask_e
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(dtype)
        ao = torch.matmul(probs, v).transpose(1, 2).contiguous().view(1, T_enc, -1)
        h = r + F.linear(ao, W(p + "self_attn.linear_out.weight"), W(p + "self_attn.linear_out.bias"))

        # Conv
        r = h
        u = rms_norm(h, W(p + "norm_conv.weight"), enc_eps).transpose(1, 2)  # (1, C, T)
        u = F.conv1d(u, W(p + "conv.pointwise_conv1.weight"), W(p + "conv.pointwise_conv1.bias"))
        u = F.glu(u, dim=1)
        u = u * enc_mask[:, None, :].to(dtype)
        u = F.conv1d(
            u,
            W(p + "conv.depthwise_conv.weight"),
            W(p + "conv.depthwise_conv.bias"),
            padding=enc_cfg["conv_kernel_size"] // 2,
            groups=enc_cfg["hidden_size"],
        )
        u = F.batch_norm(
            u,
            W(p + "conv.batch_norm.running_mean"),
            W(p + "conv.batch_norm.running_var"),
            W(p + "conv.batch_norm.weight"),
            W(p + "conv.batch_norm.bias"),
            training=False,
            eps=1e-5,
        )
        u = F.silu(u)
        u = F.conv1d(u, W(p + "conv.pointwise_conv2.weight"), W(p + "conv.pointwise_conv2.bias"))
        h = r + u.transpose(1, 2)

        # FFN2
        r = h
        u = rms_norm(h, W(p + "norm_feed_forward2.weight"), enc_eps)
        g = F.silu(F.linear(u, W(p + "feed_forward2.gate_proj.weight"), W(p + "feed_forward2.gate_proj.bias")))
        v = F.linear(u, W(p + "feed_forward2.up_proj.weight"), W(p + "feed_forward2.up_proj.bias"))
        h = r + 0.5 * F.linear(g * v, W(p + "feed_forward2.down_proj.weight"), W(p + "feed_forward2.down_proj.bias"))

    enc_out = rms_norm(h, W("encoder.final_norm.weight"), enc_eps)
    enc_proj = F.linear(enc_out, W("transf_decoder._decoder.encoder_bridge.weight"))

    # ---- Decoder greedy loop ----
    dec_eps = dec_cfg["rms_norm_eps"]
    dec_heads = dec_cfg["num_attention_heads"]
    dec_kv_heads = dec_cfg["num_key_value_heads"]
    dec_head_dim = dec_cfg["head_dim"]
    dec_n_rep = dec_heads // dec_kv_heads
    dec_theta = dec_cfg["rope_parameters"]["rope_theta"]
    embed_w = W("transf_decoder._decoder.embedding.token_embedding.weight")

    # Precompute cross-attn K, V per layer
    cross_kv = []
    for i in range(dec_cfg["num_hidden_layers"]):
        p = f"transf_decoder._decoder.layers.{i}.cross_attention."
        ck = rms_norm(F.linear(enc_proj, W(p + "k_proj.weight")).view(1, T_enc, dec_heads, dec_head_dim), W(p + "k_norm.weight"), dec_eps).transpose(1, 2)
        cv = F.linear(enc_proj, W(p + "v_proj.weight")).view(1, T_enc, dec_heads, dec_head_dim).transpose(1, 2)
        cross_kv.append((ck, cv))

    lang_tok = "<|unklang|>" if language is None else f"<|{language}|>"
    prompt_syms = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", f"<|{transcript_mode}|>", lang_tok]
    prompt_ids = [tok.token_to_id(s) for s in prompt_syms]
    eos_id = cfg["eos_token_id"]

    self_k_cache = [None] * dec_cfg["num_hidden_layers"]
    self_v_cache = [None] * dec_cfg["num_hidden_layers"]

    def dec_step(token_ids: list[int], pos_offset: int) -> torch.Tensor:
        L = len(token_ids)
        ids_t = torch.tensor([token_ids], dtype=torch.long)
        dh = F.embedding(ids_t, embed_w)
        cos_d, sin_d = rope_cos_sin(L, dec_head_dim, dec_theta, dtype, offset=pos_offset)
        for i in range(dec_cfg["num_hidden_layers"]):
            p = f"transf_decoder._decoder.layers.{i}."
            # Self-attn
            r = dh
            u = rms_norm(dh, W(p + "self_norm.weight"), dec_eps)
            q = rms_norm(F.linear(u, W(p + "self_attention.q_proj.weight")).view(1, L, dec_heads, dec_head_dim), W(p + "self_attention.q_norm.weight"), dec_eps).transpose(1, 2)
            k = rms_norm(F.linear(u, W(p + "self_attention.k_proj.weight")).view(1, L, dec_kv_heads, dec_head_dim), W(p + "self_attention.k_norm.weight"), dec_eps).transpose(1, 2)
            v = F.linear(u, W(p + "self_attention.v_proj.weight")).view(1, L, dec_kv_heads, dec_head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos_d, sin_d)
            if self_k_cache[i] is not None:
                k = torch.cat([self_k_cache[i], k], dim=2)
                v = torch.cat([self_v_cache[i], v], dim=2)
            self_k_cache[i], self_v_cache[i] = k, v
            kr = k[:, :, None, :, :].expand(1, dec_kv_heads, dec_n_rep, k.shape[2], dec_head_dim).reshape(1, dec_heads, k.shape[2], dec_head_dim)
            vr = v[:, :, None, :, :].expand(1, dec_kv_heads, dec_n_rep, v.shape[2], dec_head_dim).reshape(1, dec_heads, v.shape[2], dec_head_dim)
            scores = torch.matmul(q, kr.transpose(2, 3)) * (dec_head_dim**-0.5)
            if L > 1:
                S_tot = k.shape[2]
                cm = torch.triu(torch.full((L, S_tot), float("-inf"), dtype=dtype), diagonal=S_tot - L + 1)
                scores = scores + cm[None, None, :, :]
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(dtype)
            ao = torch.matmul(probs, vr).transpose(1, 2).contiguous().view(1, L, -1)
            dh = r + F.linear(ao, W(p + "self_attention.o_proj.weight"))

            # Cross-attn
            r = dh
            u = rms_norm(dh, W(p + "cross_norm.weight"), dec_eps)
            cq = rms_norm(F.linear(u, W(p + "cross_attention.q_proj.weight")).view(1, L, dec_heads, dec_head_dim), W(p + "cross_attention.q_norm.weight"), dec_eps).transpose(1, 2)
            ck, cv = cross_kv[i]
            cscores = torch.matmul(cq, ck.transpose(2, 3)) * (dec_head_dim**-0.5) + attn_mask_e
            cprobs = F.softmax(cscores, dim=-1, dtype=torch.float32).to(dtype)
            cao = torch.matmul(cprobs, cv).transpose(1, 2).contiguous().view(1, L, -1)
            dh = r + F.linear(cao, W(p + "cross_attention.o_proj.weight"))

            # MLP
            r = dh
            u = rms_norm(dh, W(p + "ffn_norm.weight"), dec_eps)
            g = F.silu(F.linear(u, W(p + "ffn.gate_proj.weight")))
            v_ff = F.linear(u, W(p + "ffn.up_proj.weight"))
            dh = r + F.linear(g * v_ff, W(p + "ffn.down_proj.weight"))

        dh = rms_norm(dh, W("transf_decoder._decoder.final_norm.weight"), dec_eps)
        return F.linear(dh[:, -1:, :], embed_w)[0, 0]  # (V,)

    logits = dec_step(prompt_ids, 0)
    first_logits = logits.float().numpy().copy()
    generated: list[int] = []
    pos = len(prompt_ids)
    max_new = 512 - len(prompt_ids)
    for _ in range(max_new):
        nxt = int(torch.argmax(logits).item())
        if nxt == eos_id:
            break
        generated.append(nxt)
        logits = dec_step([nxt], pos)
        pos += 1

    text = tok.decode(generated, skip_special_tokens=True)
    if dump_components is not None:
        dump_components.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            dump_components,
            mel=mel_f32[0].numpy(),
            sub=sub_out[0].float().numpy(),
            enc=enc_out[0].float().numpy(),
            enc_proj=enc_proj[0].float().numpy(),
            first_logits=first_logits,
            generated=np.array(generated, dtype=np.int32),
        )
    return {"prompt_ids": prompt_ids, "generated": generated, "text": text}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--snapshot", type=Path, default=None)
    ap.add_argument("--wav", type=Path, default=Path("tests/fixtures/2086-149220-0033.wav"))
    ap.add_argument("--dither", type=float, default=0.0)
    ap.add_argument("--language", default=None)
    ap.add_argument("--mode", default="verbatim", choices=["verbatim", "clean"])
    ap.add_argument("--dump", type=Path, default=None)
    args = ap.parse_args()

    if args.snapshot is None:
        from huggingface_hub import snapshot_download

        snapshot = Path(
            snapshot_download(
                args.model_id,
                local_files_only=True,
                ignore_patterns=["assets/*", "tests/*", "fp8_scales.safetensors"],
            )
        )
    else:
        snapshot = args.snapshot

    res = run_reference(
        snapshot,
        args.wav,
        dither=args.dither,
        language=args.language,
        transcript_mode=args.mode,
        dump_components=args.dump,
    )
    print("TEXT:", repr(res["text"]))
    print("TOKENS:", len(res["generated"]), res["generated"][:20])


if __name__ == "__main__":
    main()
