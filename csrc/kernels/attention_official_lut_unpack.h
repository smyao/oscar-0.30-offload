// SPDX-License-Identifier: Apache-2.0
// Independent candidate helper; the original aligned unpack stays frozen.
// Archive #126/#145/#148/#164/#172; complete startup D.4 log reviewed.
// D.4(1): bounded fused history dequant, never offload restoration.
// D.4(2): rejected full-history restore6499.8-6655.1ms is not a current ratio.
// D.4(3): keep FP32 Sub then Mul then original BF16 RNE. Compute four levels
// per row and gather their bits; no affine rewrite, metadata rounding, new
// finite predicate, context dispatch or full-history tensor. Mode1 is legacy.
// D.4(4): existing UB buffers only; packed/GM/task/flags unchanged. BF16
// conversion shrinks, Gather/index work grows; net performance unmeasured.
// Archive #186: target q1 PC mapped to PipelineUnpack, not a particular
// instruction. Bound the final UINT16 Gather to normal-mask single repeats;
// this candidate preserves LUT bits but still requires target verification.
// API evidence (A2, UINT16 Gather/byte offsets, FP32->INT32 CAST_TRUNC):
// https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0092.html
// https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0073.html
// https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0856.html
// Cast full-overlap rule (equal width; no cross-repeat dependency):
// https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha002/API/ascendcopapi/atlasascendc_api_07_0073.html
#pragma once
#include "attention_aligned_unpack.h"

namespace oscar_official_lut {
using namespace AscendC;
using oscar_ascend_device::Fence;
using oscar_ascend_device::Finite;

template<int32_t D,int32_t HalfKv=16>
__aicore__ inline void Unpack(bool value,int32_t liveKvRows,int32_t& error,
    TBuf<TPosition::VECCALC>& packedBuf,
    TBuf<TPosition::VECCALC>& wordBuf,
    TBuf<TPosition::VECCALC>& planeBuf,
    TBuf<TPosition::VECCALC>& naturalBuf,
    TBuf<TPosition::VECCALC>& maskBuf,
    TBuf<TPosition::VECCALC>& wordIndexBuf,
    TBuf<TPosition::VECCALC>& laneIndexBuf,
    TBuf<TPosition::VECCALC>& metadataIndexBuf,
    TBuf<TPosition::VECCALC>& metadataHalfBuf,
    TBuf<TPosition::VECCALC>& dequantBuf,
    TBuf<TPosition::VECCALC>& scratchBuf,int32_t dequantMode) {
  static_assert(HalfKv==32 || HalfKv==64,"official LUT is H32/H64 only");
  if(dequantMode!=0) {
    // Explicit legacy mode1/invalid-mode path, including its own error order.
    oscar_ascend_aligned::Unpack<D,HalfKv>(value,liveKvRows,error,
        packedBuf,wordBuf,planeBuf,naturalBuf,maskBuf,wordIndexBuf,laneIndexBuf,
        metadataIndexBuf,metadataHalfBuf,dequantBuf,scratchBuf,dequantMode);
    return;
  }
  constexpr int32_t rowStride=oscar_ascend_aligned::Geometry<D,HalfKv>::packedStride;
  constexpr int32_t wordCount=D/8;
  constexpr int32_t elements=oscar_ascend_aligned::Geometry<D,HalfKv>::elements;
  constexpr int32_t naturalStride=D+16;
  static_assert(rowStride%32==0 && D%16==0 && wordCount==32);
  // Cast<float,int16_t> is the supported A2 vector path. Arithmetic right
  // shift of signed raw words is safe here: the following &3 retains only
  // the selected two low bits, independent of sign extension.
  auto packed=packedBuf.Get<int16_t>();
  auto natural=naturalBuf.Get<int16_t>();
  auto mask=maskBuf.Get<int16_t>();
  auto values=dequantBuf.Get<float>();
  // K/V code arrays start at byte 0 and D/4 (64B), both 32B aligned.
  const int32_t wordOffset=value?wordCount:0;
  // A full 128-element vector repeat spans eight rows x sixteen words.
  // Intrarepeat block strides jump between padded packed rows and natural
  // D256 rows; interrepeat strides advance eight rows. Compared with one
  // 32-element repeat per row, this uses all 8 blocks of each A2 vector op.
  const UnaryRepeatParams shiftStride{static_cast<uint16_t>(naturalStride/16),
      static_cast<uint16_t>(rowStride/32),static_cast<uint8_t>(8*naturalStride/16),
      static_cast<uint8_t>(8*rowStride/32)};
  for(int32_t bit=0;bit<8;++bit)
    for(int32_t wordBlock=0;wordBlock<2;++wordBlock)
      ShiftRight(natural[bit*wordCount+wordBlock*16],
          packed[wordOffset+wordBlock*16],static_cast<int16_t>(bit*2),
          static_cast<uint64_t>(128),static_cast<uint8_t>(HalfKv/8),shiftStride);
  PipeBarrier<PIPE_V>();
  // One all-3 block is broadcast across eight row blocks and all repeats.
  const BinaryRepeatParams andStride{static_cast<uint8_t>(naturalStride/16),
      static_cast<uint8_t>(naturalStride/16),0,
      static_cast<uint8_t>(8*naturalStride/16),
      static_cast<uint8_t>(8*naturalStride/16),0};
  for(int32_t bit=0;bit<8;++bit)
    for(int32_t wordBlock=0;wordBlock<2;++wordBlock)
      And(natural[bit*wordCount+wordBlock*16],
          natural[bit*wordCount+wordBlock*16],mask,
          static_cast<uint64_t>(128),static_cast<uint8_t>(HalfKv/8),andStride);
  PipeBarrier<PIPE_V>();
  const UnaryRepeatParams castStride{1,1,static_cast<uint8_t>(D/8),
      static_cast<uint8_t>(naturalStride/16)};
  for(int32_t chunk=0;chunk<D/64;++chunk)
    Cast(values[chunk*64],natural[chunk*64],RoundMode::CAST_NONE,
        static_cast<uint64_t>(64),static_cast<uint8_t>(HalfKv),castStride);
  Fence<HardEvent::V_S>();

  // FP32 metadata follows both code arrays. Gather uses byte offsets.
  // Both136B and144B slots pad to160B in UB; physical GM slots differ.
  auto metadata=naturalBuf.Get<float>(); // natural INT2 codes are dead.
  Gather(metadata,packedBuf.Get<float>(),metadataIndexBuf.Get<uint32_t>(),
      value?8:0,2*HalfKv);
  Fence<HardEvent::V_S>();
  for(int32_t row=0;row<liveKvRows;++row) {
    const float scale=metadata.GetValue(row),zero=metadata.GetValue(HalfKv+row);
    if(!(scale>0.0F) || !Finite(scale) || !Finite(zero))error=3;
  }
  Fence<HardEvent::S_V>();
  // Index arithmetic uses only exact small nonnegative integers. A table is
  // code-major [4,H], so its UINT16 byte offset is 2*(code*H+row). metadata
  // occupies [0,2H); the row-base temporary at [2H,3H) is dead before levels.
  auto rowBase=metadata[2*HalfKv];
  ArithProgression<float>(rowBase,0.0F,2.0F,HalfKv);
  PipeBarrier<PIPE_V>();
  auto rowBlocks=scratchBuf.Get<float>();
  Brcb(rowBlocks,rowBase,static_cast<uint8_t>(HalfKv/8),{1,8});
  PipeBarrier<PIPE_V>();
  const UnaryRepeatParams indexUnary{1,1,static_cast<uint8_t>(D/8),
      static_cast<uint8_t>(D/8)};
  const BinaryRepeatParams rowParams{1,1,0,static_cast<uint8_t>(D/8),
      static_cast<uint8_t>(D/8),1};
  for(int32_t chunk=0;chunk<D/64;++chunk)
    Muls(values[chunk*64],values[chunk*64],static_cast<float>(2*HalfKv),
        static_cast<uint64_t>(64),static_cast<uint8_t>(HalfKv),indexUnary);
  PipeBarrier<PIPE_V>();
  for(int32_t chunk=0;chunk<D/64;++chunk)
    Add(values[chunk*64],values[chunk*64],rowBlocks,static_cast<uint64_t>(64),
        static_cast<uint8_t>(HalfKv),rowParams);
  PipeBarrier<PIPE_V>();
  // Same-width full alias only; no cross-repeat source/destination overlap.
  // Every index is even and in [0,8H-2], and every vector base is 32B aligned.
  // These four FP32->INT32 indexing instructions are NEW work. They neither
  // expand element width nor revive the prohibited multi-repeat BF16 Cast.
  auto indices=dequantBuf.Get<int32_t>();
  for(int32_t chunk=0;chunk<D/64;++chunk)
    Cast(indices[chunk*64],values[chunk*64],RoundMode::CAST_TRUNC,
        static_cast<uint64_t>(64),static_cast<uint8_t>(HalfKv),indexUnary);
  PipeBarrier<PIPE_V>();

  // Preserve the exact two arithmetic instructions. In particular c==0
  // and zero==+/-0 must not be replaced by multiplication/addition of bias.
  // No check of all four levels: an unused code may overflow while every
  // actually consumed value stays finite. The original metadata check above
  // remains the sole unpack error predicate, in the same row order/domain.
  auto levels=metadata[2*HalfKv];
  for(int32_t code=0;code<4;++code) {
    Duplicate(levels[code*HalfKv],static_cast<float>(code),HalfKv);
    PipeBarrier<PIPE_V>();
    Sub(levels[code*HalfKv],levels[code*HalfKv],metadata[HalfKv],HalfKv);
    PipeBarrier<PIPE_V>();
    Mul(levels[code*HalfKv],levels[code*HalfKv],metadata,HalfKv);
    PipeBarrier<PIPE_V>();
  }
  // The old H*D per-element BF16 Cast is replaced by 4H Cast elements with
  // the SAME normal-mask64/repeat1 helper (#164/#172). rowBlocks is dead.
  oscar_bf16::CastRne(scratchBuf.Get<bfloat16_t>(),levels,4*HalfKv);
  PipeBarrier<PIPE_V>();
  // Separate src/index/dst allocations, raw bits (not half interpretation).
  // [0,H*D) UINT16 output is the unchanged dense natural [row,D] order.
  // Archive #186/#164: do not issue one H*D counter-mode Gather. Each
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
  PipeBarrier<PIPE_V>();
  // Mode0 now returns already rounded BF16 in naturalBuf. The generated
  // publisher retains its ownership events and skips only its old CastRne.
}
} // namespace oscar_official_lut
