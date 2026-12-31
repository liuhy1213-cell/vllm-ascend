// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "../qkv_rotate_quant_cache_common_arch35.h"

namespace vllm_ascend::mxkv::vf {
using namespace AscendC::Reg;

// Register model on arch35: one RegTensor<T> is a single physical register of
// 256 bytes, i.e. 128 BF16 lanes, 64 FP32 lanes or 256 bytes. BF16/uint16 math
// covers a whole 128-lane half row; E4M3 needs an FP32 intermediate and is
// therefore produced in 64-lane chunks reloaded from UB, like the FP8 epilogues
// in kv_compress_epilog_v2.
constexpr uint32_t kVectorLanes = 128;
constexpr uint32_t kFloatLanes = 64;
constexpr uint32_t kGroupsPerVector = kVectorLanes / kGroupSize;

constexpr CastTrait kE2M1 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// The E8M0 exponent is ceil(log2(amax / dst_type_max)), computed on the BF16
// bits of amax: adding the carry bias to the 7-bit mantissa overflows it iff
// ceil() increments the exponent. CANN's E2M1 path (scale_alg=2) skips that
// carry once amax / 7.25 is an FP32 subnormal and saturates the scale at 2^-127;
// the E4M3 path (scale_alg=1) has no such quirk and merely clamps the byte at 0.
template <KvMode Mode>
struct DstFormatTraits;
// 7.25 = 2^2 * (1 + 104 / 128).
template <>
struct DstFormatTraits<KvMode::C4> {
  static constexpr uint16_t kDivisorExponent = 2;
  static constexpr uint16_t kCarryBias = 128 - 105;
  static constexpr uint16_t kMinNormalAmaxBits = 0x01e8;
};
// 448 = 2^8 * (1 + 96 / 128).
template <>
struct DstFormatTraits<KvMode::C8> {
  static constexpr uint16_t kDivisorExponent = 8;
  static constexpr uint16_t kCarryBias = 128 - 97;
  // 0 disables the underflow override: the generic exponent path already clamps
  // the E8M0 byte at 0, which is what CANN does for E4M3.
  static constexpr uint16_t kMinNormalAmaxBits = 0;
};

// C4 packs two E2M1 values per byte after an exact BF16 multiply by the
// power-of-two scale reciprocal.
template <KvMode Mode>
__simd_callee__ inline void PackQuantized(__ubuf__ int8_t* output, RegTensor<bfloat16_t>& value,
                                          RegTensor<bfloat16_t>& reciprocal, MaskReg mask) {
  static_assert(Mode == KvMode::C4, "E4M3 is packed in 64-lane chunks by PackE4M3Chunk");
  RegTensor<fp4x2_e2m1_t> packed;
  Mul(value, value, reciprocal, mask);
  AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kE2M1>(packed, value, mask);
  StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(output, reinterpret_cast<RegTensor<int8_t>&>(packed), mask);
}

// CANN's CastTrait for the 3510 FP8 quantization path (ascend_quant_3510_impl.h):
// layout ZERO reads the low 16-bit half of every 32-bit lane, so the BF16
// loads must unpack each value into its own 32-bit lane.
constexpr CastTrait kFromBf16Unpacked = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait kE4M3Packed = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// Full-register (64 x 32-bit lanes) mask, as CANN's AscendQuant uses.
__simd_callee__ inline MaskReg E4M3ChunkMask() {
  uint32_t lanes = kFloatLanes;
  return UpdateMask<uint32_t>(lanes);
}

// One 64-lane E4M3 chunk, mirroring CANN's QuantPerchannelForFp8VF on 3510:
// DIST_UNPACK_B16 loads put each BF16 value in the low half of its own 32-bit
// lane, the layout-ZERO BF16 -> FP32 casts read those halves, and the
// DIST_PACK4_B32 store takes the low byte of each 32-bit lane, i.e. all 64
// E4M3 values contiguously.
__simd_callee__ inline void PackE4M3Chunk(__ubuf__ int8_t* output, RegTensor<bfloat16_t>& value,
                                          RegTensor<bfloat16_t>& reciprocal, MaskReg mask) {
  RegTensor<float> scaled, factor;
  Cast<float, bfloat16_t, kFromBf16Unpacked>(scaled, value, mask);
  Cast<float, bfloat16_t, kFromBf16Unpacked>(factor, reciprocal, mask);
  Mul(scaled, scaled, factor, mask);
  RegTensor<fp8_e4m3fn_t> packed;
  Cast<fp8_e4m3fn_t, float, kE4M3Packed>(packed, scaled, mask);
  StoreAlign<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(output), packed, mask);
}

// Static V row: every chunk reloads its 64 values and its 64 reciprocals from
// UB with the unpacking load.
template <uint32_t Dim>
__simd_callee__ inline void PackE4M3Row(__ubuf__ int8_t* output, __ubuf__ bfloat16_t* value,
                                        __ubuf__ bfloat16_t* reciprocal) {
  MaskReg mask = E4M3ChunkMask();
  RegTensor<bfloat16_t> chunkValue, chunkReciprocal;
  for (uint32_t chunk = 0; chunk < Dim / kFloatLanes; ++chunk) {
    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(chunkValue, value + chunk * kFloatLanes);
    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(chunkReciprocal, reciprocal + chunk * kFloatLanes);
    PackE4M3Chunk(output + chunk * kFloatLanes, chunkValue, chunkReciprocal, mask);
  }
}


// One dynamic (Q/K) E4M3 chunk: the 64 values are reloaded from UB with the
// unpacking load, groups with a zero reciprocal (Inf/NaN amax) are cleared,
// and the interleaved per-lane reciprocal register supplies the scale.
__simd_callee__ inline void PackE4M3DynamicChunk(__ubuf__ int8_t* output, __ubuf__ bfloat16_t* value,
                                                RegTensor<uint16_t>& reciprocal, MaskReg mask) {
  RegTensor<bfloat16_t> chunkValue;
  LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(chunkValue, value);
  MaskReg zeroChunk;
  CompareScalar<uint16_t, CMPMODE::EQ>(zeroChunk, reciprocal, static_cast<uint16_t>(0), mask);
  auto& bits = reinterpret_cast<RegTensor<uint16_t>&>(chunkValue);
  RegTensor<uint16_t> zero;
  Duplicate(zero, static_cast<uint16_t>(0));
  Select(bits, zero, bits, zeroChunk);
  RegTensor<float> scaled, factor;
  Cast<float, bfloat16_t, kFromBf16Unpacked>(scaled, chunkValue, mask);
  Cast<float, bfloat16_t, kFromBf16Unpacked>(factor, reinterpret_cast<RegTensor<bfloat16_t>&>(reciprocal), mask);
  Mul(scaled, scaled, factor, mask);
  RegTensor<fp8_e4m3fn_t> packed;
  Cast<fp8_e4m3fn_t, float, kE4M3Packed>(packed, scaled, mask);
  StoreAlign<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(output), packed, mask);
}

// Dynamic MX quantization of one row of Dim channels. The Cube Q/K epilogue
// requires block_size=32 and the ceil(log2(amax / dst_type_max)) scale with
// dst_type_max=7.25 (C4) or 448 (C8). `row` addresses the row in UB; E4M3
// reloads 64-lane chunks from it because an FP32 register holds 64 lanes.
template <uint32_t Dim, KvMode Mode, bool PadScalePairs = false>
__simd_callee__ inline void QuantizeQK(__ubuf__ int8_t* output, __ubuf__ uint16_t* scales, RegTensor<bfloat16_t>& lo,
                                       RegTensor<bfloat16_t>* hi, MaskReg mask, __ubuf__ bfloat16_t* row) {
  using Format = QkvFormat<Dim, Mode>;
  using Dst = DstFormatTraits<Mode>;
  constexpr int16_t kMantissaBits = 7;
  constexpr uint16_t kExponentBias = 127;
  constexpr uint16_t kMagnitudeBits = 0x7fff;
  constexpr uint16_t kInfinityBits = 0x7f80;
  constexpr uint16_t kNonFiniteScale = 0xff;
  constexpr int16_t kGroupIndexShift = 5;
  constexpr bool kTwoHalves = Dim == kWideHead;

  RegTensor<uint16_t> even, odd, amax, magnitude;
  if constexpr (kTwoHalves) {
    DeInterleave(even, odd, reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(*hi));
  } else {
    // A 128-wide row is a single register. Pairing it with itself repeats the
    // four block maxima in lanes 4..7, which the scale mask leaves untouched.
    DeInterleave(even, odd, reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo));
  }
  Duplicate(magnitude, kMagnitudeBits);
  And(even, even, magnitude, mask);
  And(odd, odd, magnitude, mask);
  Max(even, even, odd, mask);
  // After deinterleaving, one 32-byte block holds the paired maxima of
  // exactly 32 original values. The group maxima occupy lanes 0..kScalesPerRow - 1.
  ReduceDataBlock<ReduceType::MAX>(amax, even, mask);

  // The lane count is a compile-time constant: 8 scales for a 256-wide head,
  // 4 for a 128-wide one.
  constexpr MaskPattern kScalePattern = Format::kScalesPerRow == 8 ? MaskPattern::VL8 : MaskPattern::VL4;
  MaskReg scaleMask = CreateMask<uint16_t, kScalePattern>();
  RegTensor<uint16_t> exponents, exponentFloor, reciprocal;
  Duplicate(exponentFloor, Dst::kDivisorExponent);
  Adds(exponents, amax, Dst::kCarryBias, scaleMask);
  ShiftRights(exponents, exponents, kMantissaBits, scaleMask);
  Max(exponents, exponents, exponentFloor, scaleMask);
  Sub(exponents, exponents, exponentFloor, scaleMask);
  // CANN produces E8M0 0xff and an all-zero group for any Inf or NaN.
  MaskReg nonFinite;
  CompareScalar<uint16_t, CMPMODE::GE>(nonFinite, amax, kInfinityBits, scaleMask);
  RegTensor<uint16_t> nonFiniteScale, zero;
  Duplicate(nonFiniteScale, kNonFiniteScale);
  Duplicate(zero, static_cast<uint16_t>(0));
  MaskReg underflow;
  CompareScalar<uint16_t, CMPMODE::LT>(underflow, amax, Dst::kMinNormalAmaxBits, scaleMask);
  Select(exponents, zero, exponents, underflow);
  Select(exponents, nonFiniteScale, exponents, nonFinite);
  if constexpr (PadScalePairs) {
    // One aligned UB block per pair for the strided PA_NZ copy.
    auto pairMask = CreateMask<uint16_t, MaskPattern::VL2>();
    for (uint16_t pair = 0; pair < Format::kScalePairs; ++pair) {
      RegTensor<uint16_t> index, packedPair;
      Arange(reinterpret_cast<RegTensor<int16_t>&>(index), static_cast<int16_t>(pair * kScalePairBytes));
      Gather(packedPair, exponents, index);
      StoreAlign<uint16_t, StoreDist::DIST_PACK_B16>(scales + pair * (kPaddedScaleBytes / sizeof(uint16_t)), packedPair,
                                                      pairMask);
    }
  } else {
    StoreAlign<uint16_t, StoreDist::DIST_PACK_B16>(scales, exponents, scaleMask);
  }
  Duplicate(reciprocal, static_cast<uint16_t>(2 * kExponentBias));
  Sub(reciprocal, reciprocal, exponents, scaleMask);
  ShiftLefts(reciprocal, reciprocal, kMantissaBits, scaleMask);
  Select(reciprocal, zero, reciprocal, nonFinite);

  if constexpr (Mode == KvMode::C4) {
    RegTensor<uint16_t> index, scaleLo, scaleHi;
    Arange(reinterpret_cast<RegTensor<int16_t>&>(index), int16_t{0});
    ShiftRights(index, index, kGroupIndexShift, mask);
    Gather(scaleLo, reciprocal, index);
    if constexpr (kTwoHalves) {
      Adds(index, index, kGroupsPerVector, mask);
      Gather(scaleHi, reciprocal, index);
    }
    // Finite BF16 maxima give scales well below 255, so only invalid groups have
    // a zero reciprocal. Clear their values too, since Inf * 0 would be NaN.
    MaskReg zeroLo;
    CompareScalar<uint16_t, CMPMODE::EQ>(zeroLo, scaleLo, static_cast<uint16_t>(0), mask);
    auto& bitsLo = reinterpret_cast<RegTensor<uint16_t>&>(lo);
    Select(bitsLo, zero, bitsLo, zeroLo);
    PackQuantized<Mode>(output, lo, reinterpret_cast<RegTensor<bfloat16_t>&>(scaleLo), mask);
    if constexpr (kTwoHalves) {
      MaskReg zeroHi;
      CompareScalar<uint16_t, CMPMODE::EQ>(zeroHi, scaleHi, static_cast<uint16_t>(0), mask);
      auto& bitsHi = reinterpret_cast<RegTensor<uint16_t>&>(*hi);
      Select(bitsHi, zero, bitsHi, zeroHi);
      PackQuantized<Mode>(output + Format::kPackedWidth / 2, *hi, reinterpret_cast<RegTensor<bfloat16_t>&>(scaleHi),
                          mask);
    }
  } else {
    // E4M3: 64-lane chunks. The per-lane reciprocals are broadcast with Gather
    // (one group per 32 lanes) and spread into the low half of 32-bit lanes by
    // interleaving with zero, which is the layout the FP32 cast expects.
    MaskReg mask64 = E4M3ChunkMask();
    RegTensor<uint16_t> index, scaleLo, scaleHi, recipLo, recipHi, zeroRecip;
    Duplicate(zeroRecip, static_cast<uint16_t>(0));
    Arange(reinterpret_cast<RegTensor<int16_t>&>(index), int16_t{0});
    ShiftRights(index, index, kGroupIndexShift, mask);
    Gather(scaleLo, reciprocal, index);
    Interleave(recipLo, recipHi, scaleLo, zeroRecip);
    PackE4M3DynamicChunk(output, row, recipLo, mask64);
    PackE4M3DynamicChunk(output + kFloatLanes, row + kFloatLanes, recipHi, mask64);
    if constexpr (kTwoHalves) {
      Adds(index, index, kGroupsPerVector, mask);
      Gather(scaleHi, reciprocal, index);
      Interleave(recipLo, recipHi, scaleHi, zeroRecip);
      PackE4M3DynamicChunk(output + 2 * kFloatLanes, row + 2 * kFloatLanes, recipLo, mask64);
      PackE4M3DynamicChunk(output + 3 * kFloatLanes, row + 3 * kFloatLanes, recipHi, mask64);
    }
  }
}


// Duplicate every static E8M0 V scale into an even/odd byte pair so the paged
// V-scale cache can be written with plain DMA copies.
template <uint32_t Dim>
__simd_vf__ inline void DuplicateVScalesVf(__ubuf__ uint8_t* destination, __ubuf__ uint8_t* input, uint32_t heads) {
  static_assert(Dim % kVectorLanes == 0, "V scale duplication loads whole 128-byte head slices");
  auto mask = CreateMask<uint8_t>();
  for (uint32_t head = 0; head < heads; ++head) {
    RegTensor<uint8_t> values, lo, hi;
    // A 256-byte register loads one 256-wide head or a 128-wide head plus the
    // following bytes; only the first 2 * Dim bytes of the interleaved
    // result are stored, so the over-read is never written out.
    LoadAlign(values, input + head * Dim);
    Interleave(lo, hi, values, values);
    StoreAlign(destination + head * Dim * kScalePairBytes, lo, mask);
    if constexpr (Dim == kWideHead) {
      StoreAlign(destination + head * Dim * kScalePairBytes + Dim, hi, mask);
    }
  }
}

template <uint32_t Dim, KvMode Mode, bool StaticV, bool PadScalePairs>
__simd_vf__ inline void QuantizeRowsVf(__ubuf__ bfloat16_t* input, __ubuf__ int8_t* output, __ubuf__ uint8_t* scales,
                                       __ubuf__ bfloat16_t* reciprocal, uint16_t rows, uint32_t firstHead,
                                       uint32_t kvHeads) {
  using Format = QkvFormat<Dim, Mode>;
  constexpr bool kTwoHalves = Dim == kWideHead;
  MaskReg mask = CreateMask<bfloat16_t>();
  uint32_t head = firstHead;
  for (uint16_t row = 0; row < rows; ++row) {
    RegTensor<bfloat16_t> lo, hi;
    LoadAlign(lo, input + row * Format::kWidth);
    if constexpr (kTwoHalves) {
      LoadAlign(hi, input + row * Format::kWidth + Format::kWidth / 2);
    }
    auto* dst = output + row * Format::kPackedWidth;
    __ubuf__ bfloat16_t* src = input + row * Format::kWidth;
    if constexpr (StaticV) {
      auto* scale = reciprocal + head * Format::kWidth;
      ++head;
      head = head == kvHeads ? 0 : head;
      if constexpr (Mode == KvMode::C4) {
        RegTensor<bfloat16_t> reciprocalLo, reciprocalHi;
        LoadAlign(reciprocalLo, scale);
        PackQuantized<Mode>(dst, lo, reciprocalLo, mask);
        if constexpr (kTwoHalves) {
          LoadAlign(reciprocalHi, scale + Format::kWidth / 2);
          PackQuantized<Mode>(dst + Format::kPackedWidth / 2, hi, reciprocalHi, mask);
        }
      } else {
        PackE4M3Row<Dim>(dst, src, scale);
      }
    } else {
      constexpr uint32_t scaleStride = PadScalePairs ? Format::kScaleBankBytes : kPaddedScaleBytes;
      auto* scale = reinterpret_cast<__ubuf__ uint16_t*>(scales + row * scaleStride);
      QuantizeQK<Dim, Mode, PadScalePairs>(dst, scale, lo, &hi, mask, src);
    }
  }
}

constexpr CastTrait kToBf16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait kToBf16Odd = {RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait kFromE2M1 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

// Subtract resident FP32 rotated k_smooth from FP32 rotated K tile in-place,
// converting each row to BF16 once all FP32 chunks of that row are loaded.
template <uint32_t Dim>
__simd_vf__ inline void SubtractKSmoothFp32ToBf16Vf(__ubuf__ bfloat16_t* dstBf16, __ubuf__ float* srcFp32,
                                                    __ubuf__ float* smoothRotFp32, uint16_t rows, uint32_t firstHead,
                                                    uint32_t kvHeads) {
  MaskReg mask64 = E4M3ChunkMask();
  uint32_t head = firstHead;
  for (uint16_t row = 0; row < rows; ++row) {
    __ubuf__ float* kRow = srcFp32 + row * Dim;
    __ubuf__ float* sRow = smoothRotFp32 + head * Dim;
    __ubuf__ bfloat16_t* outRow = dstBf16 + row * Dim;
    RegTensor<float> v0, v1, m0, m1;
    LoadAlign(v0, kRow);
    LoadAlign(m0, sRow);
    LoadAlign(v1, kRow + kFloatLanes);
    LoadAlign(m1, sRow + kFloatLanes);
    if constexpr (Dim == kWideHead) {
      RegTensor<float> v2, v3, m2, m3;
      LoadAlign(v2, kRow + 2 * kFloatLanes);
      LoadAlign(m2, sRow + 2 * kFloatLanes);
      LoadAlign(v3, kRow + 3 * kFloatLanes);
      LoadAlign(m3, sRow + 3 * kFloatLanes);
      Sub(v0, v0, m0, mask64);
      Sub(v1, v1, m1, mask64);
      Sub(v2, v2, m2, mask64);
      Sub(v3, v3, m3, mask64);
      RegTensor<bfloat16_t> b0, b1, b2, b3;
      Cast<bfloat16_t, float, kToBf16>(b0, v0, mask64);
      Cast<bfloat16_t, float, kToBf16>(b1, v1, mask64);
      Cast<bfloat16_t, float, kToBf16>(b2, v2, mask64);
      Cast<bfloat16_t, float, kToBf16>(b3, v3, mask64);
      StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(outRow, b0, mask64);
      StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(outRow + kFloatLanes, b1, mask64);
      StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(outRow + 2 * kFloatLanes, b2, mask64);
      StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(outRow + 3 * kFloatLanes, b3, mask64);
    } else {
      Sub(v0, v0, m0, mask64);
      Sub(v1, v1, m1, mask64);
      RegTensor<bfloat16_t> b0, b1;
      Cast<bfloat16_t, float, kToBf16>(b0, v0, mask64);
      Cast<bfloat16_t, float, kToBf16>(b1, v1, mask64);
      StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(outRow, b0, mask64);
      StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(outRow + kFloatLanes, b1, mask64);
    }
    ++head;
    head = head == kvHeads ? 0 : head;
  }
  LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

// Store 4 or 8 uint16 E8M0 exponents either packed or PA_NZ pair-padded.
template <uint32_t Dim, bool PadScalePairs>
__simd_callee__ inline void StoreC4Scales(__ubuf__ uint16_t* scales, RegTensor<uint16_t>& exponents,
                                          MaskReg scaleMask) {
  using Format = QkvFormat<Dim, KvMode::C4>;
  if constexpr (PadScalePairs) {
    auto pairMask = CreateMask<uint16_t, MaskPattern::VL2>();
    for (uint16_t pair = 0; pair < Format::kScalePairs; ++pair) {
      RegTensor<uint16_t> index, packedPair;
      Arange(reinterpret_cast<RegTensor<int16_t>&>(index), static_cast<int16_t>(pair * kScalePairBytes));
      Gather(packedPair, exponents, index);
      StoreAlign<uint16_t, StoreDist::DIST_PACK_B16>(scales + pair * (kPaddedScaleBytes / sizeof(uint16_t)), packedPair,
                                                      pairMask);
    }
  } else {
    StoreAlign<uint16_t, StoreDist::DIST_PACK_B16>(scales, exponents, scaleMask);
  }
}

// Quantize one BF16 half-vector (128 lanes) to E2M1 with per-group exponents and
// optionally write dequantized BF16 values to `dqOut`.
__simd_callee__ inline void QuantHalfAndDequant(__ubuf__ int8_t* dstPacked, __ubuf__ bfloat16_t* dqOut,
                                                RegTensor<bfloat16_t> orig, RegTensor<uint16_t>& recip,
                                                RegTensor<uint16_t>& scale, MaskReg mask, bool writeDq) {
  RegTensor<uint16_t> zero;
  Duplicate(zero, static_cast<uint16_t>(0));
  MaskReg zeroRecip;
  CompareScalar<uint16_t, CMPMODE::EQ>(zeroRecip, recip, static_cast<uint16_t>(0), mask);
  auto& bits = reinterpret_cast<RegTensor<uint16_t>&>(orig);
  Select(bits, zero, bits, zeroRecip);
  RegTensor<bfloat16_t> scaled;
  Mul(scaled, orig, reinterpret_cast<RegTensor<bfloat16_t>&>(recip), mask);
  RegTensor<fp4x2_e2m1_t> packed;
  AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kE2M1>(packed, scaled, mask);
  if (dstPacked != nullptr) {
    StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(dstPacked, reinterpret_cast<RegTensor<int8_t>&>(packed), mask);
  }
  if (writeDq) {
    RegTensor<bfloat16_t> dqBf;
    AscendC::Reg::Cast<bfloat16_t, fp4x2_e2m1_t, kFromE2M1>(dqBf, packed, mask);
    Mul(dqBf, dqBf, reinterpret_cast<RegTensor<bfloat16_t>&>(scale), mask);
    StoreAlign(dqOut, dqBf, mask);
  }
}

// Quantize one BF16 half-vector (128 lanes) to E2M1 and keep dequantized BF16 in register (zero UB spill).
__simd_callee__ inline void QuantHalfDequantInReg(__ubuf__ int8_t* dstPacked, RegTensor<bfloat16_t>& dqOutReg,
                                                  RegTensor<bfloat16_t> orig, RegTensor<uint16_t>& recip,
                                                  RegTensor<uint16_t>& scale, MaskReg mask) {
  RegTensor<uint16_t> zero;
  Duplicate(zero, static_cast<uint16_t>(0));
  MaskReg zeroRecip;
  CompareScalar<uint16_t, CMPMODE::EQ>(zeroRecip, recip, static_cast<uint16_t>(0), mask);
  auto& bits = reinterpret_cast<RegTensor<uint16_t>&>(orig);
  Select(bits, zero, bits, zeroRecip);
  RegTensor<bfloat16_t> scaled;
  Mul(scaled, orig, reinterpret_cast<RegTensor<bfloat16_t>&>(recip), mask);
  RegTensor<fp4x2_e2m1_t> packed;
  AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kE2M1>(packed, scaled, mask);
  if (dstPacked != nullptr) {
    StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(dstPacked, reinterpret_cast<RegTensor<int8_t>&>(packed), mask);
  }
  AscendC::Reg::Cast<bfloat16_t, fp4x2_e2m1_t, kFromE2M1>(dqOutReg, packed, mask);
  Mul(dqOutReg, dqOutReg, reinterpret_cast<RegTensor<bfloat16_t>&>(scale), mask);
}

// Compute dstBf = bf16(fp32(aBf) - fp32(bBf)) across 128 lanes completely in registers.
__simd_callee__ inline void SubBf16ViaFp32InReg(RegTensor<bfloat16_t>& dstBf, RegTensor<bfloat16_t>& aBf,
                                                RegTensor<bfloat16_t>& bBf, RegTensor<uint32_t>& hiMaskU32,
                                                MaskReg mask16, MaskReg mask64) {
  RegTensor<uint32_t> aEvenU, aOddU, bEvenU, bOddU;
  ShiftLefts(aEvenU, reinterpret_cast<RegTensor<uint32_t>&>(aBf), int16_t{16}, mask64);
  And(aOddU, reinterpret_cast<RegTensor<uint32_t>&>(aBf), hiMaskU32, mask64);
  ShiftLefts(bEvenU, reinterpret_cast<RegTensor<uint32_t>&>(bBf), int16_t{16}, mask64);
  And(bOddU, reinterpret_cast<RegTensor<uint32_t>&>(bBf), hiMaskU32, mask64);
  RegTensor<float> rEvenF, rOddF;
  Sub(rEvenF, reinterpret_cast<RegTensor<float>&>(aEvenU), reinterpret_cast<RegTensor<float>&>(bEvenU), mask64);
  Sub(rOddF, reinterpret_cast<RegTensor<float>&>(aOddU), reinterpret_cast<RegTensor<float>&>(bOddU), mask64);
  RegTensor<bfloat16_t> rEvenBf, rOddBf;
  AscendC::Reg::Cast<bfloat16_t, float, kToBf16>(rEvenBf, rEvenF, mask64);
  AscendC::Reg::Cast<bfloat16_t, float, kToBf16Odd>(rOddBf, rOddF, mask64);
  Or(reinterpret_cast<RegTensor<uint16_t>&>(dstBf), reinterpret_cast<RegTensor<uint16_t>&>(rEvenBf),
     reinterpret_cast<RegTensor<uint16_t>&>(rOddBf), mask16);
}

// Compute 4 per-group (32 BF16 elems/group) FP32 squared errors directly into err4Out[0..3] in registers.
__simd_callee__ inline void GroupSse4ViaFp32InReg(RegTensor<float>& err4Out, RegTensor<bfloat16_t>& origBf,
                                                  RegTensor<bfloat16_t>& dqBf, RegTensor<uint32_t>& hiMaskU32,
                                                  MaskReg mask64) {
  RegTensor<uint32_t> oEvenU, oOddU, dEvenU, dOddU;
  ShiftLefts(oEvenU, reinterpret_cast<RegTensor<uint32_t>&>(origBf), int16_t{16}, mask64);
  And(oOddU, reinterpret_cast<RegTensor<uint32_t>&>(origBf), hiMaskU32, mask64);
  ShiftLefts(dEvenU, reinterpret_cast<RegTensor<uint32_t>&>(dqBf), int16_t{16}, mask64);
  And(dOddU, reinterpret_cast<RegTensor<uint32_t>&>(dqBf), hiMaskU32, mask64);
  RegTensor<float> diffEven, diffOdd, pairSum, blkSum;
  Sub(diffEven, reinterpret_cast<RegTensor<float>&>(oEvenU), reinterpret_cast<RegTensor<float>&>(dEvenU), mask64);
  Mul(diffEven, diffEven, diffEven, mask64);
  Sub(diffOdd, reinterpret_cast<RegTensor<float>&>(oOddU), reinterpret_cast<RegTensor<float>&>(dOddU), mask64);
  Mul(diffOdd, diffOdd, diffOdd, mask64);
  Add(pairSum, diffEven, diffOdd, mask64);
  ReduceDataBlock<ReduceType::SUM>(blkSum, pairSum, mask64);
  PairReduceElem<PairReduce::SUM>(err4Out, blkSum, mask64);
}

// Compute exact OCP floor E8M0 exponent per 32-element group (BitDecoding-FP4 Appendix E):
//   e0 = clamp(floor(log2(amax)) - 2, 0, 254), non-finite -> 0xff, zero -> 0.
template <uint32_t Dim>
__simd_callee__ inline void ComputeOcpExponentsC4(RegTensor<uint16_t>& exponents, RegTensor<uint16_t>& nonFiniteOut,
                                                  RegTensor<bfloat16_t>& lo, RegTensor<bfloat16_t>* hi, MaskReg mask,
                                                  MaskReg scaleMask) {
  constexpr int16_t kMantissaBits = 7;
  constexpr uint16_t kMagnitudeBits = 0x7fff;
  constexpr uint16_t kInfinityBits = 0x7f80;
  constexpr uint16_t kNonFiniteScale = 0xff;
  constexpr uint16_t kE2m1ExpOffset = 2;
  constexpr bool kTwoHalves = Dim == kWideHead;

  RegTensor<uint16_t> even, odd, amax, magnitude;
  if constexpr (kTwoHalves) {
    DeInterleave(even, odd, reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(*hi));
  } else {
    DeInterleave(even, odd, reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo));
  }
  Duplicate(magnitude, kMagnitudeBits);
  And(even, even, magnitude, mask);
  And(odd, odd, magnitude, mask);
  Max(even, even, odd, mask);
  ReduceDataBlock<ReduceType::MAX>(amax, even, mask);

  RegTensor<uint16_t> floorExp, two, zero, nfScale;
  Duplicate(two, kE2m1ExpOffset);
  Duplicate(zero, static_cast<uint16_t>(0));
  Duplicate(nfScale, kNonFiniteScale);
  ShiftRights(floorExp, amax, kMantissaBits, scaleMask);
  MaskReg underflow;
  CompareScalar<uint16_t, CMPMODE::LT>(underflow, floorExp, static_cast<uint16_t>(3), scaleMask);
  Max(floorExp, floorExp, two, scaleMask);
  Sub(exponents, floorExp, two, scaleMask);
  Select(exponents, zero, exponents, underflow);
  MaskReg nonFinite;
  CompareScalar<uint16_t, CMPMODE::GE>(nonFinite, amax, kInfinityBits, scaleMask);
  Select(exponents, nfScale, exponents, nonFinite);
  Select(nonFiniteOut, nfScale, zero, nonFinite);
}

template <uint32_t Dim>
__simd_callee__ inline void BroadcastRecipAndScaleC4(RegTensor<uint16_t>& recipLo, RegTensor<uint16_t>& scaleLo,
                                                     RegTensor<uint16_t>& recipHi, RegTensor<uint16_t>& scaleHi,
                                                     RegTensor<uint16_t>& exponents, RegTensor<uint16_t>& nfMask,
                                                     MaskReg mask, MaskReg scaleMask) {
  constexpr int16_t kMantissaBits = 7;
  constexpr uint16_t kExponentBias = 127;
  constexpr int16_t kGroupIndexShift = 5;
  constexpr bool kTwoHalves = Dim == kWideHead;

  RegTensor<uint16_t> grpRecip, grpScale, zero;
  Duplicate(zero, static_cast<uint16_t>(0));
  Duplicate(grpRecip, static_cast<uint16_t>(2 * kExponentBias));
  Sub(grpRecip, grpRecip, exponents, scaleMask);
  ShiftLefts(grpRecip, grpRecip, kMantissaBits, scaleMask);
  MaskReg isNf;
  CompareScalar<uint16_t, CMPMODE::NE>(isNf, nfMask, static_cast<uint16_t>(0), scaleMask);
  Select(grpRecip, zero, grpRecip, isNf);
  ShiftLefts(grpScale, exponents, kMantissaBits, scaleMask);
  Select(grpScale, zero, grpScale, isNf);

  RegTensor<uint16_t> index;
  Arange(reinterpret_cast<RegTensor<int16_t>&>(index), int16_t{0});
  ShiftRights(index, index, kGroupIndexShift, mask);
  Gather(recipLo, grpRecip, index);
  Gather(scaleLo, grpScale, index);
  if constexpr (kTwoHalves) {
    Adds(index, index, kGroupsPerVector, mask);
    Gather(recipHi, grpRecip, index);
    Gather(scaleHi, grpScale, index);
  }
}

// Adaptive block-scale search for MXFP4 K-lane: compare e0 = e_ocp vs e1 = min(e0 + 1, 254)
// using exact FP32 squared reconstruction error per 32-element group completely in registers (zero UB spill).
template <uint32_t Dim, bool PadScalePairs>
__simd_vf__ inline void QuantizeKSearchRowsVf(__ubuf__ bfloat16_t* input, __ubuf__ int8_t* output,
                                              __ubuf__ uint8_t* scales, __ubuf__ bfloat16_t* scratch, uint16_t rows) {
  (void)scratch;
  using Format = QkvFormat<Dim, KvMode::C4>;
  constexpr bool kTwoHalves = Dim == kWideHead;
  constexpr MaskPattern kScalePattern = Format::kScalesPerRow == 8 ? MaskPattern::VL8 : MaskPattern::VL4;
  constexpr uint32_t kScaleStride = PadScalePairs ? Format::kScaleBankBytes : kPaddedScaleBytes;
  MaskReg mask = CreateMask<bfloat16_t>();
  MaskReg scaleMask = CreateMask<uint16_t, kScalePattern>();
  MaskReg fScaleMask = CreateMask<float, kScalePattern>();
  MaskReg mask64 = E4M3ChunkMask();
  RegTensor<uint32_t> hiMaskU32;
  Duplicate(hiMaskU32, static_cast<uint32_t>(0xFFFF0000U));
  RegTensor<uint16_t> maxExp, fOne16, fZero16;
  Duplicate(maxExp, static_cast<uint16_t>(254));
  RegTensor<uint32_t> fOne, fZero;
  Duplicate(fOne, static_cast<uint32_t>(1));
  Duplicate(fZero, static_cast<uint32_t>(0));
  (void)fOne16;
  (void)fZero16;

  RegTensor<uint32_t> shiftIdxU32;
  MaskReg hiGrpMask;
  if constexpr (kTwoHalves) {
    RegTensor<int32_t> laneI32, fourI32, zeroI32, shiftI32;
    Arange(laneI32, int32_t{0});
    Duplicate(fourI32, int32_t{4});
    Duplicate(zeroI32, int32_t{0});
    Sub(shiftI32, laneI32, fourI32, mask64);
    Max(shiftI32, shiftI32, zeroI32, mask64);
    shiftIdxU32 = reinterpret_cast<RegTensor<uint32_t>&>(shiftI32);
    CompareScalar<int32_t, CMPMODE::GE>(hiGrpMask, laneI32, int32_t{4}, mask64);
  }

  for (uint16_t row = 0; row < rows; ++row) {
    __ubuf__ bfloat16_t* src = input + row * Dim;
    __ubuf__ int8_t* dst = output + row * Format::kPackedWidth;
    __ubuf__ uint16_t* dstScale = reinterpret_cast<__ubuf__ uint16_t*>(scales + row * kScaleStride);

    RegTensor<bfloat16_t> lo, hi;
    LoadAlign(lo, src);
    if constexpr (kTwoHalves) {
      LoadAlign(hi, src + kVectorLanes);
    }

    RegTensor<uint16_t> e0, e1, nfMask;
    ComputeOcpExponentsC4<Dim>(e0, nfMask, lo, &hi, mask, scaleMask);
    Adds(e1, e0, static_cast<uint16_t>(1), scaleMask);
    Min(e1, e1, maxExp, scaleMask);
    MaskReg isNf;
    CompareScalar<uint16_t, CMPMODE::NE>(isNf, nfMask, static_cast<uint16_t>(0), scaleMask);
    Select(e1, e0, e1, isNf);

    RegTensor<uint16_t> r0Lo, s0Lo, r0Hi, s0Hi, r1Lo, s1Lo, r1Hi, s1Hi;
    BroadcastRecipAndScaleC4<Dim>(r0Lo, s0Lo, r0Hi, s0Hi, e0, nfMask, mask, scaleMask);
    BroadcastRecipAndScaleC4<Dim>(r1Lo, s1Lo, r1Hi, s1Hi, e1, nfMask, mask, scaleMask);

    RegTensor<bfloat16_t> dq0Lo, dq1Lo;
    QuantHalfDequantInReg(nullptr, dq0Lo, lo, r0Lo, s0Lo, mask);
    QuantHalfDequantInReg(nullptr, dq1Lo, lo, r1Lo, s1Lo, mask);
    RegTensor<float> err0F, err1F;
    GroupSse4ViaFp32InReg(err0F, lo, dq0Lo, hiMaskU32, mask64);
    GroupSse4ViaFp32InReg(err1F, lo, dq1Lo, hiMaskU32, mask64);

    if constexpr (kTwoHalves) {
      RegTensor<bfloat16_t> dq0Hi, dq1Hi;
      QuantHalfDequantInReg(nullptr, dq0Hi, hi, r0Hi, s0Hi, mask);
      QuantHalfDequantInReg(nullptr, dq1Hi, hi, r1Hi, s1Hi, mask);
      RegTensor<float> err0HiF, err1HiF;
      GroupSse4ViaFp32InReg(err0HiF, hi, dq0Hi, hiMaskU32, mask64);
      GroupSse4ViaFp32InReg(err1HiF, hi, dq1Hi, hiMaskU32, mask64);
      RegTensor<uint32_t> shifted0, shifted1;
      Gather(shifted0, reinterpret_cast<RegTensor<uint32_t>&>(err0HiF), shiftIdxU32);
      Gather(shifted1, reinterpret_cast<RegTensor<uint32_t>&>(err1HiF), shiftIdxU32);
      Select(err0F, reinterpret_cast<RegTensor<float>&>(shifted0), err0F, hiGrpMask);
      Select(err1F, reinterpret_cast<RegTensor<float>&>(shifted1), err1F, hiGrpMask);
    }

    MaskReg pick1;
    Compare<float, CMPMODE::LT>(pick1, err1F, err0F, fScaleMask);
    RegTensor<uint32_t> pickU32;
    Select(pickU32, fOne, fZero, pick1);
    RegTensor<uint16_t> pickU16, unusedOdd;
    DeInterleave(pickU16, unusedOdd, reinterpret_cast<RegTensor<uint16_t>&>(pickU32),
                 reinterpret_cast<RegTensor<uint16_t>&>(pickU32));
    MaskReg pickU16Mask;
    CompareScalar<uint16_t, CMPMODE::NE>(pickU16Mask, pickU16, static_cast<uint16_t>(0), scaleMask);
    RegTensor<uint16_t> eBest;
    Select(eBest, e1, e0, pickU16Mask);
    StoreC4Scales<Dim, PadScalePairs>(dstScale, eBest, scaleMask);

    RegTensor<uint16_t> rBestLo, sBestLo, rBestHi, sBestHi;
    BroadcastRecipAndScaleC4<Dim>(rBestLo, sBestLo, rBestHi, sBestHi, eBest, nfMask, mask, scaleMask);
    QuantHalfAndDequant(dst, nullptr, lo, rBestLo, sBestLo, mask, false);
    if constexpr (kTwoHalves) {
      QuantHalfAndDequant(dst + Format::kPackedWidth / 2, nullptr, hi, rBestHi, sBestHi, mask, false);
    }
  }
}

// Dual-Residual Query Quantization (BitDecoding-FP4 Eq. 1 & 3) completely in registers (zero UB spill, zero LocalMemBar):
//   q1 = Q_ocp(q'), r_q = bf16(fp32(q') - fp32(Dequant(q1))), q2 = Q_ocp(r_q).
template <uint32_t Dim>
__simd_vf__ inline void QuantizeDualQRowsVf(__ubuf__ bfloat16_t* input, __ubuf__ int8_t* out1,
                                            __ubuf__ uint8_t* scales1, __ubuf__ int8_t* out2,
                                            __ubuf__ uint8_t* scales2, __ubuf__ bfloat16_t* scratch, uint16_t rows) {
  (void)scratch;
  using Format = QkvFormat<Dim, KvMode::C4>;
  constexpr bool kTwoHalves = Dim == kWideHead;
  constexpr MaskPattern kScalePattern = Format::kScalesPerRow == 8 ? MaskPattern::VL8 : MaskPattern::VL4;
  MaskReg mask = CreateMask<bfloat16_t>();
  MaskReg scaleMask = CreateMask<uint16_t, kScalePattern>();
  MaskReg mask64 = E4M3ChunkMask();
  RegTensor<uint32_t> hiMaskU32;
  Duplicate(hiMaskU32, static_cast<uint32_t>(0xFFFF0000U));

  for (uint16_t row = 0; row < rows; ++row) {
    __ubuf__ bfloat16_t* src = input + row * Dim;
    RegTensor<bfloat16_t> lo, hi;
    LoadAlign(lo, src);
    if constexpr (kTwoHalves) {
      LoadAlign(hi, src + kVectorLanes);
    }

    RegTensor<uint16_t> e1, nf1;
    ComputeOcpExponentsC4<Dim>(e1, nf1, lo, &hi, mask, scaleMask);
    StoreC4Scales<Dim, false>(reinterpret_cast<__ubuf__ uint16_t*>(scales1 + row * kPaddedScaleBytes), e1, scaleMask);

    RegTensor<uint16_t> r1Lo, s1Lo, r1Hi, s1Hi;
    BroadcastRecipAndScaleC4<Dim>(r1Lo, s1Lo, r1Hi, s1Hi, e1, nf1, mask, scaleMask);
    RegTensor<bfloat16_t> dqLo, dqHi, rLo, rHi;
    QuantHalfDequantInReg(out1 + row * Format::kPackedWidth, dqLo, lo, r1Lo, s1Lo, mask);
    SubBf16ViaFp32InReg(rLo, lo, dqLo, hiMaskU32, mask, mask64);
    if constexpr (kTwoHalves) {
      QuantHalfDequantInReg(out1 + row * Format::kPackedWidth + Format::kPackedWidth / 2, dqHi, hi, r1Hi, s1Hi, mask);
      SubBf16ViaFp32InReg(rHi, hi, dqHi, hiMaskU32, mask, mask64);
    }

    RegTensor<uint16_t> e2, nf2;
    ComputeOcpExponentsC4<Dim>(e2, nf2, rLo, &rHi, mask, scaleMask);
    StoreC4Scales<Dim, false>(reinterpret_cast<__ubuf__ uint16_t*>(scales2 + row * kPaddedScaleBytes), e2, scaleMask);

    RegTensor<uint16_t> r2Lo, s2Lo, r2Hi, s2Hi;
    BroadcastRecipAndScaleC4<Dim>(r2Lo, s2Lo, r2Hi, s2Hi, e2, nf2, mask, scaleMask);
    QuantHalfAndDequant(out2 + row * Format::kPackedWidth, nullptr, rLo, r2Lo, s2Lo, mask, false);
    if constexpr (kTwoHalves) {
      QuantHalfAndDequant(out2 + row * Format::kPackedWidth + Format::kPackedWidth / 2, nullptr, rHi, r2Hi, s2Hi, mask,
                          false);
    }
  }
}

}  // namespace vllm_ascend::mxkv::vf
