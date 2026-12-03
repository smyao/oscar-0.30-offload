"""Host-only, independent bit-level oracle for the official four-level LUT.

No NPU, SDK import, timing or inference. The scalar reference rounds each
FP32 Sub/Mul with Python struct; the LUT uses NumPy FP32 vector arithmetic.
Finite/Inf/zero BF16 output bits are compared exactly. NaN payloads are not
a device certificate: the device keeps the existing CastRne for both paths.
"""
from __future__ import annotations

import json
import math
import struct

import numpy as np


def _f32(value):
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def scalar_bf16(value):
    """Independent scalar RNE; explicit retained-bit and discarded-bit rule."""
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    upper, discarded = bits >> 16, bits & 0xFFFF
    if bits & 0x7FFFFFFF > 0x7F800000:
        return 0x7FC0
    if discarded > 0x8000 or (discarded == 0x8000 and upper & 1):
        upper += 1
    return upper & 0xFFFF


def vector_bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where((bits & 0x7FFFFFFF) > 0x7F800000,
                    np.uint16(0x7FC0), rounded).astype(np.uint16)


def reference(codes, scales, zeros):
    """Per selected code, preserving two FP32 rounds and zero signs."""
    result = np.empty(codes.shape, dtype=np.uint16)
    for row, (scale, zero) in enumerate(zip(scales, zeros)):
        for column, code in enumerate(codes[row]):
            difference = _f32(float(int(code)) - float(zero))
            value = _f32(difference * float(scale))
            result[row, column] = scalar_bf16(value)
    return result


def lut(codes, scales, zeros):
    rows = len(scales)
    with np.errstate(all="ignore"):
        levels = np.arange(4, dtype=np.float32)[:, None] - zeros[None, :]
        levels = np.multiply(levels, scales[None, :], dtype=np.float32)
    table = vector_bf16(levels).reshape(-1)
    # Match the device's exact integer-valued FP32 indices, then byte Gather.
    indices_float = codes.astype(np.float32) * np.float32(2 * rows)
    indices_float += 2 * np.arange(rows, dtype=np.float32)[:, None]
    byte_indices = indices_float.astype(np.int32)
    assert np.all(byte_indices % 2 == 0)
    assert np.all((byte_indices >= 0) & (byte_indices < 8 * rows))
    return table[byte_indices // 2]


def metadata_error(scales, zeros, live_rows, initial=0):
    result = initial
    for scale, zero in zip(scales[:live_rows], zeros[:live_rows]):
        if not (scale > 0 and np.isfinite(scale) and np.isfinite(zero)):
            result = 3
    return result


def pack_rows(k, v, scales_k, zeros_k, scales_v, zeros_v):
    """Independent bit-by-bit encoder for padded 160-byte UB source rows."""
    rows = len(k)
    packed = np.zeros((rows, 160), dtype=np.uint8)
    words = packed[:, :128].copy().view("<u2").reshape(rows, 64)
    for kind, codes in enumerate((k, v)):
        for dim in range(256):
            word, plane = dim % 32, dim // 32
            words[:, kind * 32 + word] |= codes[:, dim].astype(np.uint16) << (2 * plane)
    packed[:, :128] = words.view(np.uint8).reshape(rows, 128)
    metadata = np.stack((scales_k, zeros_k, scales_v, zeros_v), axis=1).astype("<f4")
    packed[:, 128:144] = metadata.view(np.uint8).reshape(rows, 16)
    return packed


def decode_rows(packed, value=False):
    rows = len(packed)
    # Emulate the signed ShiftRight/And source independently of the encoder.
    words = packed[:, :128].copy().view("<i2").reshape(rows, 64)
    source = words[:, 32:64] if value else words[:, :32]
    codes = np.concatenate([(source >> (2 * bit)) & 3 for bit in range(8)], axis=1)
    metadata = packed[:, 128:144].copy().view("<f4").reshape(rows, 4)
    return codes, metadata[:, 2 if value else 0], metadata[:, 3 if value else 1]


def validate(seed=172):
    rng = np.random.default_rng(seed)
    comparisons = 0
    # Every 16-bit raw word, every plane: arithmetic signed shifts preserve
    # exactly the original unsigned 2-bit fields, including half NaN words.
    raw = np.arange(65536, dtype=np.uint16)
    for bit in range(8):
        np.testing.assert_array_equal((raw.view(np.int16) >> (2 * bit)) & 3,
                                      (raw >> (2 * bit)) & 3)
    # Explicit BF16 ties, signed zero, subnormal boundaries and infinities.
    upper = np.arange(65536, dtype=np.uint32)
    for low in (0, 0x7FFF, 0x8000, 0x8001, 0xFFFF):
        values = ((upper << 16) | low).view(np.float32)
        expected = np.array([scalar_bf16(float(x)) for x in values], dtype=np.uint16)
        np.testing.assert_array_equal(vector_bf16(values), expected)
    special = np.array([0, 0x80000000, 1, 0x80000001, 0x007FFFFF,
                        0x00800000, 0x3F7FFFFF, 0x3F800000, 0x3F808000,
                        0x40000000, 0x40400000, 0x7F7FFFFF, 0xFF7FFFFF,
                        0x7F800000, 0xFF800000, 0x7FC00001], dtype=np.uint32).view(np.float32)
    for rows in (32, 64):
        for case in range(12):
            scales = rng.integers(0, 2**32, rows, dtype=np.uint32).view(np.float32)
            zeros = rng.integers(0, 2**32, rows, dtype=np.uint32).view(np.float32)
            if case == 0:
                scales = np.resize(special, rows).copy()
                zeros = np.resize(special[::-1], rows).copy()
            codes = rng.integers(0, 4, (rows, 256), dtype=np.uint16)
            v = (3 - codes).astype(np.uint16)
            packed = pack_rows(codes, v, scales, zeros, zeros, scales)
            for value, expected_codes in ((False, codes), (True, v)):
                decoded, s, z = decode_rows(packed, value)
                np.testing.assert_array_equal(decoded, expected_codes)
                np.testing.assert_array_equal(lut(decoded, s, z), reference(decoded, s, z))
                comparisons += decoded.size
            # A padded invalid metadata row remains outside the error domain.
            for live in range(rows + 1):
                s = np.ones(rows, np.float32)
                z = np.zeros(rows, np.float32)
                s[live:] = np.nan
                assert metadata_error(s, z, live, 4) == 4
                if live:
                    z[live - 1] = np.inf
                    assert metadata_error(s, z, live, 4) == 3
    # Unused overflowing levels must neither reject a row nor poison code0.
    s = np.full(64, 1e38, dtype=np.float32)
    z = np.full(64, -0.5, dtype=np.float32)
    codes = np.zeros((64, 256), dtype=np.uint16)
    assert metadata_error(s, z, 64) == 0
    np.testing.assert_array_equal(lut(codes, s, z), reference(codes, s, z))
    assert np.all(lut(codes, s, z) < 0x7F80)
    return {"status": "passed", "source_word_plane_cases": 65536 * 8,
            "bf16_rounding_cases": 65536 * 5, "selected_reconstruction_values": comparisons + codes.size,
            "half_kv": [32, 64], "extra_ub_bytes": 0, "extra_gm_bytes": 0,
            "scope": "host bitwise/layout/error-domain proof; not CANN/NPU/graph/quality/performance evidence"}


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2))
