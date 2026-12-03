"""Host-only ABI/address proofs for the bounded UINT16 LUT Gather.

Archive #126/#145/#164/#172/#186 and startup D.4: no SDK, AscendC
instruction execution, NPU, graph or performance evidence is produced here.
The independent model copies raw bytes; it does not reimplement quantization.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "csrc/kernels/attention_official_lut_unpack.h"
# Exact helper at bca8799, before the bounded-Gather-only change.
BASELINE_SHA256 = "69599730a0abd3b348cbdc4f7fdba30d58556ac08cf21e807c4b5ba2ab1187f0"
NEW_HEADER = """// Archive #186: target q1 PC mapped to PipelineUnpack, not a particular
// instruction. Bound the final UINT16 Gather to normal-mask single repeats;
// this candidate preserves LUT bits but still requires target verification.
"""
OLD_GATHER = """  Gather(naturalBuf.Get<uint16_t>(),scratchBuf.Get<uint16_t>(),
      dequantBuf.Get<uint32_t>(),static_cast<uint32_t>(0),elements);
"""
NEW_GATHER = """  // Archive #186/#164: do not issue one H*D counter-mode Gather. Each
  // normal-mask repeat reads 128 UINT32 offsets and writes 128 UINT16 bits.
  // Source table/base stay fixed; only destination and index windows move.
  // H32/H64 tables contain 128/256 entries, all addressed by even byte offsets.
  constexpr int32_t kGatherElements=128;
  static_assert(elements%kGatherElements==0 && 4*HalfKv>=kGatherElements);
  auto gathered=naturalBuf.Get<uint16_t>();
  auto table=scratchBuf.Get<uint16_t>();
  auto offsets=dequantBuf.Get<uint32_t>();
  SetMaskNorm();
  for(int32_t offset=0;offset<elements;offset+=kGatherElements)
    Gather(gathered[offset],table,offsets[offset],static_cast<uint32_t>(0),
        static_cast<uint64_t>(kGatherElements),static_cast<uint8_t>(1),
        static_cast<uint16_t>(8));
  ResetMask();
"""

# Public Gather ABI: UINT16 destination/source, UINT32 byte offsets,
# normal mask128, repeat1. dstRepStride8 is in 32-byte blocks.
DIM = 256
MASK_ELEMENTS = 128
GUARD = 32
CANARY = 0xA5


def _baseline_source(source: str) -> str:
    assert source.count(NEW_HEADER) == 1
    assert source.count(NEW_GATHER) == 1
    return source.replace(NEW_HEADER, "").replace(NEW_GATHER, OLD_GATHER)


def _byte_offsets(rows: int) -> np.ndarray:
    # Every row selects all four table levels. The last output selects code3
    # in the final row, exercising the largest legal byte address exactly.
    row = np.arange(rows, dtype=np.uint32)[:, None]
    code = np.arange(DIM, dtype=np.uint32)[None, :] % 4
    return (2 * (code * rows + row)).reshape(-1)


def _guarded(payload_bytes: int) -> np.ndarray:
    return np.full(GUARD + payload_bytes + GUARD, CANARY, dtype=np.uint8)


def _host_byte_gather(rows: int, table: np.ndarray,
                      byte_offsets: np.ndarray) -> np.ndarray:
    """Check each declared instruction's accesses before copying its bytes.

    This models the documented ABI, not the compiler or device instruction.
    The source table is unchanged across instructions; index/dst bases move.
    """
    elements = rows * DIM
    natural_bytes = rows * (DIM + 16) * 2
    index_bytes = elements * 4
    scratch_bytes = rows * 8 * 4
    lut_bytes = 4 * rows * 2
    assert table.dtype == np.uint16 and table.size == 4 * rows
    assert byte_offsets.dtype == np.uint32 and byte_offsets.size == elements
    source = _guarded(scratch_bytes)
    source[GUARD:GUARD + lut_bytes] = table.astype("<u2").view(np.uint8)
    indices = _guarded(index_bytes)
    indices[GUARD:GUARD + index_bytes] = byte_offsets.astype("<u4").view(np.uint8)
    destination = _guarded(natural_bytes)
    source_before, indices_before = source.copy(), indices.copy()
    for begin in range(0, elements, MASK_ELEMENTS):
        index_start, index_end = begin * 4, (begin + MASK_ELEMENTS) * 4
        dst_start, dst_end = begin * 2, (begin + MASK_ELEMENTS) * 2
        assert index_start % 32 == dst_start % 32 == 0
        assert index_end <= index_bytes and dst_end <= elements * 2 <= natural_bytes
        offsets = np.frombuffer(indices, dtype="<u4", count=MASK_ELEMENTS,
                                offset=GUARD + index_start).astype(np.uint64)
        assert np.all(offsets % 2 == 0), "unaligned source offset"
        assert np.all(offsets + 2 <= lut_bytes), "source outside rounded LUT"
        addresses = GUARD + offsets[:, None] + np.arange(2, dtype=np.uint64)
        destination[GUARD + dst_start:GUARD + dst_end] = source[addresses].reshape(-1)
    # Every untouched physical byte, including natural's padded tail, keeps
    # its canary. Inputs and their guards remain read-only.
    np.testing.assert_array_equal(source, source_before)
    np.testing.assert_array_equal(indices, indices_before)
    assert np.all(destination[:GUARD] == CANARY)
    assert np.all(destination[GUARD + elements * 2:] == CANARY)
    return destination[GUARD:GUARD + elements * 2].copy().view("<u2")


def test_host_only_helper_inverse_preserves_all_other_bytes():
    restored = _baseline_source(HELPER.read_text())
    assert hashlib.sha256(restored.encode()).hexdigest() == BASELINE_SHA256
    # The full-source identity includes the original final PIPE_V, metadata
    # error order, index generation, Sub/Mul/RNE and explicit legacy mode1.
    assert OLD_GATHER + "  PipeBarrier<PIPE_V>();\n" in restored


@pytest.mark.parametrize("rows", [32, 64])
def test_host_only_instruction_coverage_alignment_and_physical_bounds(rows):
    elements = rows * DIM
    coverage = np.zeros(elements, dtype=np.uint8)
    offsets = _byte_offsets(rows)
    assert np.all(offsets % 2 == 0)
    assert int(offsets.min()) == 0 and int(offsets.max()) + 2 == rows * 8
    instructions = list(range(0, elements, MASK_ELEMENTS))
    assert len(instructions) == 2 * rows
    for start in instructions:
        assert (start * 2) % 32 == (start * 4) % 32 == 0
        assert (start + MASK_ELEMENTS) * 2 <= rows * (DIM + 16) * 2
        assert (start + MASK_ELEMENTS) * 4 <= rows * DIM * 4
        coverage[start:start + MASK_ELEMENTS] += 1
    np.testing.assert_array_equal(coverage, np.ones(elements, dtype=np.uint8))
    # Last repeat reaches the exact index/output bound without crossing it.
    assert (instructions[-1] + MASK_ELEMENTS) * 4 == rows * DIM * 4
    assert (instructions[-1] + MASK_ELEMENTS) * 2 == rows * DIM * 2


@pytest.mark.parametrize("rows", [32, 64])
def test_host_only_gather_preserves_every_uint16_pattern_and_guards(rows):
    offsets = _byte_offsets(rows)
    row = np.arange(rows)[:, None]
    code = np.arange(DIM)[None, :] % 4
    # Exhaust all raw UINT16 values, including both zero signs, subnormals,
    # infinities, quiet/signaling NaN payloads. Never cast them to FP values.
    for start in range(0, 65536, 4 * rows):
        table = np.arange(start, start + 4 * rows, dtype=np.uint32).astype(np.uint16)
        expected = table.reshape(4, rows)[code, row].reshape(-1)
        actual = _host_byte_gather(rows, table, offsets)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("rows", [32, 64])
@pytest.mark.parametrize("bad_offset,reason", [(1, "unaligned"), ("past_end", "outside")])
def test_host_only_address_model_rejects_invalid_source_offsets(rows, bad_offset, reason):
    offsets = _byte_offsets(rows)
    offsets[-1] = rows * 8 if bad_offset == "past_end" else bad_offset
    table = np.arange(4 * rows, dtype=np.uint16)
    with pytest.raises(AssertionError, match=reason):
        _host_byte_gather(rows, table, offsets)
