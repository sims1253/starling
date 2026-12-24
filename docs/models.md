# Models

Starling runs the **Cohere Transcribe 2** family and **Silero VAD v5** in its
pure-Rust engine (`crates/engine/`), with zero C++ or ONNX Runtime
dependencies, on CubeCL GPU (Vulkan, Metal, CUDA, ROCm, WGPU) or AVX2/NEON CPU
SIMD:

| Model | Size / Format | Notes |
| --- | --- | --- |
| [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 450M · GGUF or HuggingFace safetensors | Default everyday dictation model on desktop and Android (`scholzmx/cohere-transcribe-2.0-nano-gguf`, `cohere2-nano-q4pw-q8.gguf`, 371 MB). 14 languages with auto-detect, Verbatim/Clean modes, punctuation toggle, word-level timestamps, and opt-in CTC self-speculative CPU decoding. Apache-2.0. |
| [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2B · GGUF or HuggingFace safetensors | Higher-capacity sibling running on the same unified `Cohere2Model` implementation. Apache-2.0. |
| Silero VAD v5 | Pure-Rust (`crates/engine/src/vad/`) | 16 kHz / 512-sample voice activity detection loading safetensors or GGUF weights. |

`starling-engine` supports `F32`, `F16`, `BF16`, `Q8_0`, and `Q4_0` weights,
and folds BatchNorm1d into depthwise Conv1d at load time. HuggingFace
checkpoints can be converted to GGUF with `scripts/convert_cohere2_gguf.py`.

## GGUF filenames and metadata

GGUF filenames follow `<model>-<quant>.gguf` (for example
`cohere2-nano-q4pw-q8.gguf`). Files carry `general.architecture = "cohere2"` so
loaders validate the checkpoint before allocating weights.
