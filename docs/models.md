# Models

Starling focuses its pure-Rust engine on the **Cohere Transcribe 2** family and
**Silero VAD v5**. The standalone C++/GGML server (`starling-serve`) also loads
older GGUF engines for self-hosted and benchmark use.

## Pure-Rust `starling-engine` (`starlingd` and Android)

`crates/engine/` runs these models with zero C++ or ONNX Runtime dependencies,
on CubeCL GPU (Vulkan, Metal, CUDA, ROCm, WGPU) or AVX2/NEON CPU SIMD:

| Model | Size / Format | Notes |
| --- | --- | --- |
| [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 450M · GGUF or HuggingFace safetensors | Default everyday dictation model on desktop and Android (`scholzmx/cohere-transcribe-2.0-nano-gguf`, `cohere2-nano-q4pw-q8.gguf`, 371 MB). 14 languages with auto-detect, Verbatim/Clean modes, punctuation toggle, word-level timestamps, and opt-in CTC self-speculative CPU decoding. Apache-2.0. |
| [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2B · GGUF or HuggingFace safetensors | Higher-capacity sibling running on the same unified `Cohere2Model` implementation. Apache-2.0. |
| Silero VAD v5 | Pure-Rust (`crates/engine/src/vad/`) | 16 kHz / 512-sample voice activity detection loading safetensors or GGUF weights. |

`starling-engine` supports `F32`, `F16`, `BF16`, `Q8_0`, and `Q4_0` weights,
and folds BatchNorm1d into depthwise Conv1d at load time.

## Standalone C++/GGML server (`libstarling_ggml` / `starling-serve`)

`starling-serve` loads GGUF checkpoints by `--model <slug>` (converted with
`scripts/convert_*_gguf.py`):

- **`cohere2`** — `CohereLabs/cohere-transcribe-2.0` (2B) and
  `cohere-transcribe-2.0-nano` (450M): FastConformer + GQA/cross-attention
  decoder with native word-level timestamps (`starling_ggml_transcribe_pcm_words`).
  Converter: `scripts/convert_cohere2_gguf.py`.
- **`parakeet`** — [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
  (FastConformer + TDT transducer) and the English
  [Underdog Bark 3.0](https://huggingface.co/ConwayResearch) fine-tunes
  (`Pro`, `3.0`, `Plus`, `Clean`, CC-BY-4.0). Converter:
  `scripts/convert_parakeet_gguf.py` (`--bark` for `.bark` checkpoints).
- **`granite`** — [`ibm-granite/granite-speech-4.1-2b`](https://huggingface.co/ibm-granite/granite-speech-4.1-2b):
  CTC conformer + Q-Former + Granite 4.0 1B decoder. Converter:
  `scripts/convert_granite_gguf.py`.
- **`moss`** — [`OpenMOSS-Team/MOSS-Transcribe-preview-2B`](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-preview-2B):
  Qwen3-omni MoE encoder + Qwen3 decoder. Converter:
  `scripts/convert_moss_gguf.py`.
- **`qwen3` / `qwen3_06`** — [`Qwen/Qwen3-ASR-1.7B`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
  and [`Qwen/Qwen3-ASR-0.6B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf):
  windowed-attention audio tower + Qwen3 decoder. Converters:
  `scripts/convert_qwen3_gguf.py`, `scripts/convert_qwen3_06_gguf.py`.
- **`ark` / `ark06`** — [`AutoArk-AI/ARK-ASR-3B`](https://huggingface.co/AutoArk-AI/ARK-ASR-3B)
  and [`Audio8/ARK-ASR-0.6B`](https://huggingface.co/Audio8/ARK-ASR-0.6B):
  Whisper encoder + MLP adapter + Qwen2.5 decoder. Converters:
  `scripts/convert_ark_gguf.py`, `scripts/convert_ark06_gguf.py`.
- **`s1`** — [`superwhisper/s1-mini`](https://huggingface.co/superwhisper/s1-mini):
  0.6B Qwen3 text-to-text transcript normalizer served at `POST /normalize`
  (no audio front-end). Apache-2.0 with naming clause ("S1-mini by
  Superwhisper"). Converter: `scripts/convert_s1_gguf.py`.

`nvidia/parakeet-unified-en-0.6b` is not ported yet (issue #358); its PyTorch
reference and golden capture script live in
`scripts/goldens/parakeet_unified_ref/`.

## GGUF filenames and metadata

GGUF filenames follow `<model>-<quant>.gguf` (for example
`cohere2-nano-q4pw-q8.gguf`, `parakeet-tdt-0.6b-v3-q8_0.gguf`, or
`*-bf16-exact.gguf` for unquantized reference checkpoints). Every file carries
`general.architecture` (such as `cohere2`, `parakeet`, `moss_transcribe`,
`ark`, `granite`, `qwen3`, `s1`) so loaders validate the checkpoint before
allocating weights.

For calibrated quantization recipes, see [`quants/README.md`](../quants/README.md)
and [`docs/quantization.md`](quantization.md). For GGML parity goldens, see
[`docs/ggml-engine.md`](ggml-engine.md#goldens).
