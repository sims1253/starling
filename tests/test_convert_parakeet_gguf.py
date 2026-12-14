"""Parakeet tensor and CLI contracts, without downloading a checkpoint."""

import pytest

from scripts.convert_parakeet_gguf import map_key, parse_args


NVIDIA = "nvidia/parakeet-tdt-0.6b-v3"
ULTRA = "moondream/parakeet-ultra"


@pytest.mark.parametrize(("argv", "processor", "dtype"), [
    ([], NVIDIA, "bf16"),
    (["--model-id", ULTRA], NVIDIA, "f16"),
    (["--model-id", ULTRA, "--dtype", "bf16", "--processor-id", "custom"], "custom", "bf16"),
    (["--model-id", "other/tdt"], "other/tdt", "bf16"),
    (["--model-id", "other/tdt", "--processor-id", "custom"], "custom", "bf16"),
    (["--model-id", "ConwayResearch/Underdog-Bark-3.0-Pro"], NVIDIA, "bf16"),
    (["--bark", "model.bark"], NVIDIA, "f16"),
    (["--bark", "model.bark", "--processor-id", "custom", "--dtype", "f32"], "custom", "f32"),
])
def test_checkpoint_defaults_and_overrides(argv, processor, dtype):
    args = parse_args(argv)
    assert (args.processor_id, args.dtype) == (processor, dtype)


@pytest.mark.parametrize("prefix", ["encoder.layers", "encoder.encoder.layers",
                                    "encoder.conformer_encoder.layers"])
def test_batch_norm_keeps_inference_statistics_only(prefix):
    for layer in range(24):
        src = f"model.{prefix}.{layer}.conv.norm"
        assert map_key(f"{src}.num_batches_tracked") is None
        for stat in ("running_mean", "running_var"):
            assert map_key(f"{src}.{stat}") == f"encoder.layers.{layer}.conv.batch_norm.{stat}"


@pytest.mark.parametrize(("key", "expected"), [
    ("vad_head.weight", None),
    ("model.vad_head.bias", None),
    ("model.encoder.layers.2.self_attn.q_proj.weight", "encoder.layers.2.self_attn.linear_q.weight"),
    ("decoder.embedding.weight", "decoder.prediction.embed.weight"),
    ("joint.head.weight", "joint.joint_net.2.weight"),
])
def test_map_key(key, expected):
    assert map_key(key) == expected
