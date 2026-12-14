"""Per-architecture opt-in tensors of starling-quantize (CPU only).

Embeddings and conv-named tensors stay at the source dtype unless an explicit
recipe rule selects them, and only for the architectures and types the
engines read them with (kOptIns in cpp/tools/starling_quantize.cpp).
Build starling-quantize first, or set STARLING_QUANTIZE_BIN to its location.
"""

import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
ROOT = Path(__file__).resolve().parents[1]
TYPES = gguf.GGMLQuantizationType
PW1 = "encoder.layers.0.conv.pointwise_conv1.weight"


def imatrix_entry(name: str, width: int, values=None, n_obs: int = 1) -> bytes:
    raw = name.encode()
    values = np.ones(width) if values is None else values
    return (struct.pack("<I", len(raw)) + raw + struct.pack("<IQ", width, n_obs)
            + np.asarray(values, dtype="<f4").tobytes())


def imatrix_file(path: Path, *entries: bytes) -> Path:
    path.write_bytes(b"STLGIMX1" + struct.pack("<II", 1, len(entries)) + b"".join(entries))
    return path


@pytest.fixture
def quantize(tmp_path):
    binary = Path(os.environ.get("STARLING_QUANTIZE_BIN", ROOT / "build-cpu/starling-quantize"))
    if not binary.is_file():
        if "STARLING_QUANTIZE_BIN" in os.environ:
            pytest.fail(f"STARLING_QUANTIZE_BIN does not exist: {binary}")
        pytest.skip("build starling-quantize or set STARLING_QUANTIZE_BIN")
    # The collector records a weight the engine casts/reshapes first under
    # ggml's derived name; the quantizer must use it for the weight itself.
    default_imatrix = imatrix_file(tmp_path / "imatrix.imx", imatrix_entry(PW1 + " (copy) (reshaped)", 256))
    calls = 0

    def run(arch, tensors, recipe, imatrix=None, payload=False):
        nonlocal calls
        calls += 1
        source, output = tmp_path / f"in{calls}.gguf", tmp_path / f"out{calls}.gguf"
        writer = gguf.GGUFWriter(str(source), arch)
        rng = np.random.default_rng(7)
        for name, shape in tensors.items():
            writer.add_tensor(name, rng.standard_normal(shape).astype(np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        recipe_path = tmp_path / f"recipe{calls}"
        recipe_path.write_text(recipe)
        done = subprocess.run([str(binary), "--input", str(source), "--output", str(output),
                               "--recipe", str(recipe_path), "--imatrix", str(imatrix or default_imatrix)],
                              check=True, capture_output=True, text=True)
        reader = gguf.GGUFReader(str(output))
        if payload:
            return {t.name: bytes(t.data.tobytes()) for t in reader.tensors}, done.stderr
        return {t.name: (t.tensor_type, tuple(int(x) for x in t.shape)) for t in reader.tensors}, done.stderr

    return run


LLM = {"llm.embed.weight": (64, 256), "enc.pos_embed": (64, 256), "llm.blk.0.ffn.up.weight": (64, 256)}


@pytest.mark.parametrize("arch", ["qwen3", "moss_transcribe", "granite", "ark", "voxtral"])
def test_llm_embedding_needs_an_explicit_rule(quantize, arch):
    implicit, _ = quantize(arch, LLM, "default q4_0\n")
    explicit, _ = quantize(arch, LLM, "default q4_0\n^llm\\.embed\\.weight$ q4_0\n")
    broad, _ = quantize(arch, LLM, "default q4_0\n.* q8_0\n")
    assert implicit["llm.embed.weight"][0] == TYPES.F32
    assert implicit["llm.blk.0.ffn.up.weight"][0] == TYPES.Q4_0
    assert explicit["llm.embed.weight"][0] == TYPES.Q4_0
    assert broad["llm.embed.weight"][0] == TYPES.Q8_0
    # Positional tables are never opt-in, whatever a rule says.
    for result in (implicit, explicit, broad):
        assert result["enc.pos_embed"][0] == TYPES.F32


@pytest.mark.parametrize("arch", ["s1", "parakeet_tdt", ""])
def test_llm_embedding_stays_for_other_architectures(quantize, arch):
    result, _ = quantize(arch, LLM, "default q4_0\n^llm\\.embed\\.weight$ q4_0\n")
    assert result["llm.embed.weight"][0] == TYPES.F32


def test_llm_embedding_rejects_unlisted_types(quantize):
    with pytest.raises(subprocess.CalledProcessError) as error:
        quantize("qwen3", LLM, "default q4_0\n^llm\\.embed\\.weight$ iq4_nl\n")
    assert "embedding recipe supports only" in error.value.stderr


def test_cohere2_nano_recipe(quantize):
    q4 = ["enc.blk.0.conv.pw1.weight", "enc.blk.23.conv.pw2.weight", "enc.blk.0.ffn1.up.weight"]
    q8 = ["enc.sub.out.weight", "proj.weight", "dec.embed.weight", "dec.blk.1.ffn.up.weight",
          "align.ctc.weight"]
    tensors = {name: (64, 256) for name in q4 + q8}
    tensors["enc.blk.0.conv.dw.weight"] = (256, 1, 9)

    implicit, _ = quantize("cohere2", tensors, "default q4_0\n")
    recipe = (ROOT / "quants/recipes/cohere2-nano-q4pw-q8.recipe").read_text()
    explicit, _ = quantize("cohere2", tensors, recipe)
    other, _ = quantize("qwen3", tensors, recipe)
    for name in ("dec.embed.weight", "enc.blk.0.conv.pw1.weight", "enc.blk.23.conv.pw2.weight"):
        assert implicit[name][0] == other[name][0] == TYPES.F32
    for name in q4:
        assert explicit[name] == (TYPES.Q4_0, (256, 64))
    for name in q8:
        assert explicit[name] == (TYPES.Q8_0, (256, 64))
    assert explicit["enc.blk.0.conv.dw.weight"] == (TYPES.F32, (9, 1, 256))


PARAKEET = {PW1: (512, 256, 1), "encoder.layers.0.feed_forward1.linear1.weight": (64, 256)}


def test_pointwise_conv_is_flattened_only_when_quantized(quantize):
    kept, _ = quantize("parakeet_tdt", PARAKEET, "default q4_0\n")
    f16, _ = quantize("parakeet_tdt", PARAKEET, f"default q4_0\n{PW1}$ f16\n")
    q4, stderr = quantize("parakeet_tdt", PARAKEET, f"default q4_0\n{PW1}$ q4_0\n")
    assert kept[PW1] == (TYPES.F32, (1, 256, 512))
    assert f16[PW1] == (TYPES.F16, (1, 256, 512))
    assert q4[PW1] == (TYPES.Q4_0, (256, 512))
    assert "(1 by derived name)" in stderr


def test_pointwise_conv_without_a_fitting_block_stays_3d(quantize):
    # Rows of 100 fit neither Q4_0 nor the Q8_0 fallback: kept at the source
    # dtype in its conv shape, not flattened.
    result, _ = quantize("parakeet_tdt", {PW1: (512, 100, 1)}, f"default q4_0\n{PW1}$ q4_0\n")
    assert result[PW1] == (TYPES.F32, (1, 100, 512))


def test_derived_name_imatrix_entries_of_one_weight_merge(quantize, tmp_path):
    # Two derived entries of the same weight (sums of squared activations)
    # add up to the entry the weight would have had under its own name.
    rng = np.random.default_rng(5)
    # Powers of two: the f32 sum the quantizer forms is exact.
    a, b = 2.0 ** rng.integers(-8, 9, 256), 2.0 ** rng.integers(-8, 9, 256)
    recipe = f"default q4_0\n{PW1}$ q4_0\n"
    split = imatrix_file(tmp_path / "split.imx", imatrix_entry(PW1 + " (copy)", 256, a),
                         imatrix_entry(PW1 + " (copy) (reshaped)", 256, b))
    whole = imatrix_file(tmp_path / "whole.imx", imatrix_entry(PW1, 256, a + b, n_obs=2))
    by_split, stderr = quantize("parakeet_tdt", PARAKEET, recipe, imatrix=split, payload=True)
    by_whole, _ = quantize("parakeet_tdt", PARAKEET, recipe, imatrix=whole, payload=True)
    assert "(1 by derived name)" in stderr
    assert by_split[PW1] == by_whole[PW1]


def test_imatrix_views_of_anonymous_activations_are_ignored(quantize, tmp_path):
    # Older collectors recorded attention matmuls on anonymous activations
    # under derived names with an empty base, at different widths; those name
    # no weight and must not abort the build ("disagree on width").
    rng = np.random.default_rng(7)
    values = np.exp(rng.normal(0.0, 3.0, 256))
    recipe = f"default q4_0\n{PW1}$ q4_0\n"
    noisy = imatrix_file(tmp_path / "noisy.imx", imatrix_entry(PW1 + " (copy)", 256, values),
                         imatrix_entry(" (reshaped) (permuted) (cont)", 128, values[:128]),
                         imatrix_entry(" (reshaped) (permuted) (cont) (permuted) (cont)", 93, values[:93]))
    clean = imatrix_file(tmp_path / "clean.imx", imatrix_entry(PW1, 256, values))
    by_noisy, _ = quantize("parakeet_tdt", PARAKEET, recipe, imatrix=noisy, payload=True)
    by_clean, _ = quantize("parakeet_tdt", PARAKEET, recipe, imatrix=clean, payload=True)
    assert by_noisy[PW1] == by_clean[PW1]


def test_derived_name_imatrix_weights_the_quantization(quantize, tmp_path):
    # A strongly non-uniform matrix under the derived name must change the
    # Q4_0 payload compared with the same matrix filed under another name
    # (which leaves the tensor unweighted), and an identical matrix under the
    # derived and the plain name must give the same bytes.
    rng = np.random.default_rng(3)
    values = np.exp(rng.normal(0.0, 3.0, 256))
    recipe = f"default q4_0\n{PW1}$ q4_0\n"
    derived = imatrix_file(tmp_path / "derived.imx", imatrix_entry(PW1 + " (copy) (reshaped)", 256, values))
    plain = imatrix_file(tmp_path / "plain.imx", imatrix_entry(PW1, 256, values))
    other = imatrix_file(tmp_path / "other.imx", imatrix_entry("unrelated.weight", 256, values))
    by_derived, stderr = quantize("parakeet_tdt", PARAKEET, recipe, imatrix=derived, payload=True)
    by_plain, _ = quantize("parakeet_tdt", PARAKEET, recipe, imatrix=plain, payload=True)
    unweighted, _ = quantize("parakeet_tdt", PARAKEET, recipe, imatrix=other, payload=True)
    assert "(1 by derived name)" in stderr
    assert by_derived[PW1] == by_plain[PW1]
    assert by_derived[PW1] != unweighted[PW1]


def test_conv_named_linears_opt_in_per_architecture(quantize):
    tensors = {"enc.blk.3.conv_up.weight": (64, 256), "enc.conv_out.weight": (64, 256)}
    recipe = "default q4_0\nconv_up q8_0\nconv_out q8_0\n"
    granite, _ = quantize("granite", tensors, recipe)
    moss, _ = quantize("moss_transcribe", tensors, recipe)
    assert granite["enc.blk.3.conv_up.weight"][0] == TYPES.Q8_0
    assert granite["enc.conv_out.weight"][0] == TYPES.F32
    assert moss["enc.conv_out.weight"][0] == TYPES.Q8_0
    assert moss["enc.blk.3.conv_up.weight"][0] == TYPES.F32
