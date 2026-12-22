# Benchmarks

Starling benchmarks both the pure-Rust engine (`crates/engine`) and the
C++/GGML engine (`libstarling_ggml`, `starling-serve`).

## Tools

- **`crates/engine` Criterion benches (`crates/engine/benches/engine_benches.rs`):**
  measures pure-Rust CPU SIMD and CubeCL GPU kernels directly:
  ```bash
  cd crates/engine
  cargo bench
  ```
- **`starling-bench` (`cpp/tools/starling_bench.cpp`):** transcribes WAV files
  through the C API and prints wall time, RTFx (`audio_seconds / transcribe_seconds`),
  and transcript text. `STARLING_ENGINE=ggml|fast` selects the C++ engine family.
  ```bash
  cmake --build build -j --target starling-bench
  build/starling-bench --model cohere2 --gguf models/cohere2-nano-q4pw-q8.gguf \
    --warmup tests/fixtures/medium.wav
  ```
- **`benchmarks/experiments/`:** paired baseline-vs-candidate comparator for
  `starling-serve`. Runs interleaved arms in fresh processes with cold/warm
  separation, checks corpus/model/hardware hashes, and evaluates a paired
  bootstrap so noisy or inconclusive runs are never promoted as wins. See
  [`benchmarks/experiments/README.md`](../benchmarks/experiments/README.md).
- **`benchmarks/fast_engine/wer_engines.py` and `export_fleurs.py`:** corpus
  WER, total runtime, and transcript diffs for `libstarling_ggml` variants
  (`uv sync --locked --group eval`).
- **`tests/test_ggml_parity.py`:** exactness checks against recorded reference
  goldens ([`docs/ggml-engine.md`](ggml-engine.md#correctness-contract)).

## Speed check helper (`starling-dictation`)

The `speedcheck` module in `apps/desktop-gpui/crates/dictation/` measures any
installed `starling-serve` model offline using a read-only sidecar without
touching active recordings:

- Reports seconds per minute of audio (`60 / RTFx`) alongside the active
  backend name (`Vulkan` or `CPU`).
- Warms the sidecar before timing so model load time is excluded.
- Uses a synthetic modulated tone as an upper-bound smoke check and the bundled
  LibriSpeech clip for representative speech speed.

In-app energy-per-minute reporting was investigated and dropped for v1 (issue
#476): desktop and mobile power counters are inconsistent or privileged across
devices, so Starling reports wall time and peak RSS instead.

## Paired experiment smoke check

You can verify the paired comparator with zero model weights using the contract
fixture binary (identical arms must never return `pass`):

```bash
cmake -B build-exp -DSTARLING_SERVE=ON -DSTARLING_GGML_TESTS=ON \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_LLAMAFILE=OFF
cmake --build build-exp -j --target starling-serve-contract-fixture
python benchmarks/experiments/run_experiment.py demo \
  --binary build-exp/starling-serve-contract-fixture --out-dir build-exp/experiments/demo
```

## Historical GGML baseline (RTX 5090, bf16)

Recorded on a single RTX 5090 (bf16, load time excluded) against stock
`transformers` using the archived harness at git tag `python-research-final`.

### Synthetic fixtures (batch 1, median ± std)

| model | length | stock transformers | starling-ggml |
| --- | --- | --- | --- |
| parakeet-tdt-0.6b-v3 | short | 163±40ms (46x) | 14±0ms (550x) |
| parakeet-tdt-0.6b-v3 | medium | 472±80ms (47x) | 30±1ms (753x) |
| parakeet-tdt-0.6b-v3 | long | 1411±273ms (53x) | 86±2ms (861x) |
| moss-transcribe-preview-2b | short | 1774±389ms (4x) | 214±4ms (35x) |
| moss-transcribe-preview-2b | medium | 5630±851ms (4x) | 535±3ms (42x) |
| moss-transcribe-preview-2b | long | 12307±1126ms (6x) | 1180±10ms (63x) |
| ark-asr-3b | short | 2367±353ms (3x) | 310±20ms (24x) |
| ark-asr-3b | medium | 6531±659ms (3x) | 836±26ms (27x) |
| ark-asr-3b | long | 6467±433ms (12x) | 941±40ms (79x) |

### Accuracy (Open ASR Leaderboard, 50 clips per dataset)

| model | engine | voxpopuli | ami | earnings22 | gigaspeech | librispeech_clean | librispeech_other | spgispeech | avg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| parakeet-tdt-0.6b-v3 | stock transformers | 6.28% | 7.21% | 7.71% | 4.36% | 1.68% | 3.31% | 3.56% | 4.87% |
| parakeet-tdt-0.6b-v3 | starling-ggml | 7.22% | 8.30% | 8.41% | 5.55% | 1.83% | 3.60% | 4.01% | 5.56% |
| moss-transcribe-preview-2b | stock transformers | 3.81% | 6.17% | 6.68% | 4.28% | 1.62% | 2.66% | 2.10% | 3.90% |
| moss-transcribe-preview-2b | starling-ggml | 3.81% | 6.21% | 6.75% | 4.32% | 1.56% | 2.56% | 2.00% | 3.89% |
| ark-asr-3b | stock transformers | 11.38% | 6.21% | 8.15% | 3.77% | 2.63% | 3.81% | 2.25% | 5.46% |
| ark-asr-3b | starling-ggml | 11.53% | 6.45% | 8.26% | 3.86% | 2.60% | 4.00% | 2.35% | 5.58% |

Real-audio RTFx on the same clips:

| model | engine | voxpopuli | ami | earnings22 | gigaspeech | librispeech_clean | librispeech_other | spgispeech |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| parakeet-tdt-0.6b-v3 | stock transformers | 54x | 54x | 66x | 48x | 56x | 52x | 48x |
| parakeet-tdt-0.6b-v3 | starling-ggml | 260x | 178x | 265x | 234x | 301x | 266x | 682x |
| moss-transcribe-preview-2b | stock transformers | 6x | 6x | 6x | 5x | 6x | 5x | 5x |
| moss-transcribe-preview-2b | starling-ggml | 52x | 43x | 47x | 40x | 47x | 42x | 49x |
| ark-asr-3b | stock transformers | 7x | 6x | 6x | 5x | 6x | 6x | 5x |
| ark-asr-3b | starling-ggml | 12x | 12x | 15x | 14x | 17x | 16x | 30x |

### s1-mini normalization

| tier | engine | ms | words/s | vs stock greedy |
| --- | --- | --- | --- | --- |
| short | stock transformers | 533±15ms | 34 | reference |
| short | starling-ggml | 102±16ms | 176 | byte-exact |
| medium | stock transformers | 4065±388ms | 19 | reference |
| medium | starling-ggml | 411±8ms | 185 | byte-exact |
| long | stock transformers | 17017±1376ms | 15 | reference |
| long | starling-ggml | 1253±22ms | 198 | byte-exact |

Control matrix (4 styling × 2 structure × 2 context): 15/16 cells exact
against stock greedy (the remaining cell is a bf16 tie). For quantization
methodology and calibrated phone recipes, see [`docs/quantization.md`](quantization.md).
