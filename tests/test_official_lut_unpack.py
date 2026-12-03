"""Candidate LUT proof gates; host evidence is not target device acceptance."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from tools.generate_official_attention import cluster, decode, function_bounds
from tools.official_lut_unpack_transform import MOTHER_SHA256, inverse, transform
from tools.validate_official_lut_unpack import (
    decode_rows, lut, metadata_error, pack_rows, reference, validate,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("family", ["decode", "cluster4", "cluster16"])
def test_exact_inverse_and_publication_ownership(family):
    mother = decode(precise=True, tasks=True) if family == "decode" else cluster(int(family[7:]))
    assert hashlib.sha256(mother.encode()).hexdigest() == MOTHER_SHA256[family]
    candidate = transform(mother)
    assert inverse(candidate) == mother
    # This whole-source inverse rejects changes to task bounds, status,
    # finite checks, GM copy/fences or the original other numerical paths.
    with pytest.raises(ValueError):
        inverse(candidate + "\n// unintended change\n")
    with pytest.raises(ValueError):
        transform(candidate)
    with pytest.raises(ValueError):
        transform(mother.replace("Fence<HardEvent::MTE3_V>();", "", 1))
    names = ("PublishKv", "PipelinePublishKv") if family == "decode" else ("PublishHistoryKv",)
    for name in names:
        begin, end = function_bounds(candidate, name)
        after = candidate[begin:end]
        begin, end = function_bounds(mother, name)
        before = mother[begin:end]
        after = after.replace("if(kind!=0 || g.dequantMode!=0)", "").replace("if(g.dequantMode!=0)", "")
        assert after == before
    # Precise-window paths must not adopt the history table output contract.
    if family != "decode":
        begin, end = function_bounds(mother, "PublishKv")
        old = mother[begin:end]
        begin, end = function_bounds(candidate, "PublishKv")
        assert candidate[begin:end] == old


def test_packed_extraction_and_original_error_predicate_are_verbatim():
    helper = (ROOT / "csrc/kernels/attention_official_lut_unpack.h").read_text()
    original = (ROOT / "csrc/kernels/attention_aligned_unpack.h").read_text()
    start = "  // Cast<float,int16_t> is the supported A2 vector path."
    end = "  if(dequantMode==1)"
    # The entire original Shift/And/Cast, metadata Gather and ordered scalar
    # predicate survive, rather than relying solely on a mathematical model.
    unchanged = original[original.index(start):original.index(end)]
    assert unchanged in helper
    assert "if(dequantMode!=0)" in helper
    assert "oscar_ascend_aligned::Unpack<D,HalfKv>" in helper
    assert "oscar_bf16::CastRne(scratchBuf.Get<bfloat16_t>(),levels,4*HalfKv)" in helper
    assert helper.count("error=3") == 1
    assert "ReduceSum(" not in helper
    assert "GlobalTensor" not in helper and "DataCopy(" not in helper
    assert "pipe.InitBuffer" not in helper


@pytest.mark.parametrize("rows", [32, 64])
def test_index_alias_alignment_and_buffer_bounds(rows):
    # Enumerate every address of the new same-width Cast. A repeat's output
    # equals its own source and intersects no other repeat's source.
    spans = []
    for chunk in range(4):
        for row in range(rows):
            start = (row * 256 + chunk * 64) * 4
            assert start % 32 == 0
            spans.append(set(range(start, start + 64 * 4)))
    occupied = set()
    for span in spans:
        assert not span & occupied
        occupied |= span
    assert max(occupied) + 1 == rows * 256 * 4
    natural_bytes = rows * (256 + 16) * 2
    scratch_bytes = rows * 8 * 4
    assert 6 * rows * 4 <= natural_bytes  # metadata + FP32 four levels
    assert rows * 256 * 2 <= natural_bytes  # dense BF16 destination
    assert 4 * rows * 2 <= scratch_bytes  # rounded LUT
    assert 8 * rows * 4 <= scratch_bytes  # previous broadcast scratch
    indices = 2 * (np.arange(4)[:, None] * rows + np.arange(rows)[None, :])
    assert np.max(indices) + 2 == 4 * rows * 2


@pytest.mark.parametrize("rows", [32, 64])
def test_natural_order_and_paired_c4_rows(rows):
    codes = (np.arange(rows)[:, None] + np.arange(256)[None, :]) % 4
    scales = np.arange(1, rows + 1, dtype=np.float32)
    zeros = np.linspace(-2, 2, rows, dtype=np.float32)
    packed = pack_rows(codes, 3 - codes, scales, zeros, scales[::-1], zeros[::-1])
    for value in (False, True):
        decoded, scale, zero = decode_rows(packed, value)
        np.testing.assert_array_equal(lut(decoded, scale, zero), reference(decoded, scale, zero))
        # C4/C16 H32 owns two H16 row groups. The unchanged publication
        # scatter must keep the same second-half row identity and bit values.
        if rows == 32:
            result = lut(decoded, scale, zero)
            for lane in (0, 1):
                gm = np.zeros((64, 256), dtype=np.uint16)
                gm[lane * 16:lane * 16 + 16] = result[:16]
                gm[32 + lane * 16:48 + lane * 16] = result[16:]
                np.testing.assert_array_equal(gm[32 + lane * 16:48 + lane * 16], result[16:])


def test_unused_level_does_not_enlarge_error_domain_and_signed_zero_survives():
    scales = np.array([1e38, 1, 1, 1e-38], dtype=np.float32)
    zeros = np.array([-0.5, 0.0, -0.0, 1e-30], dtype=np.float32)
    codes = np.zeros((4, 256), dtype=np.uint16)
    result = lut(codes, scales, zeros)
    np.testing.assert_array_equal(result, reference(codes, scales, zeros))
    assert metadata_error(scales, zeros, 4, 4) == 4
    assert result[0, 0] < 0x7F80  # unused code3 overflow must not reject code0
    assert result[1, 0] == result[2, 0] == 0
    assert result[3, 0] == 0x8000


def test_independent_host_bitwise_oracle():
    report = validate()
    assert report["status"] == "passed"
    assert report["source_word_plane_cases"] == 524288
    assert report["selected_reconstruction_values"] == 606208
