/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef VF_JOIN_DUAL_Q_MXFP4_H_
#define VF_JOIN_DUAL_Q_MXFP4_H_

#include "kernel_tensor.h"
#include "vf_common_def.h"
#include "vf_lse_dn_mxfp4.h"

namespace Mxfp4Api {
using AscendC::LocalTensor;
using namespace AscendC;
using namespace Reg;

// In-Softmax Joining for Stacked Query MMA (BitDecoding-FP4):
//   L0C outputs [q1 @ K^T | q2 @ K^T] side-by-side at columns [0..actM-1] and [mOffset..mOffset+actM-1].
//   Add the two halves in FP16 registers before mask/rowmax/exp2 and zero lanes [actM..127].
__simd_vf__ inline void JoinDualResidualLogitsVF(__ubuf__ half *s, uint16_t rows, uint16_t actMSize,
                                                 uint16_t mOffset)
{
    MaskReg allMask = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t laneCnt = actMSize;
    MaskReg validMask = UpdateMask<half>(laneCnt);
    RegTensor<int16_t> gatherIdx;
    Arange(gatherIdx, static_cast<int16_t>(mOffset));
    Mins(gatherIdx, gatherIdx, static_cast<int16_t>(127), allMask);
    RegTensor<half> zeroReg;
    Duplicate(zeroReg, static_cast<half>(0.0f));
    for (uint16_t r = 0; r < rows; ++r) {
        __ubuf__ half *rowPtr = s + static_cast<uint32_t>(r) * 256U;
        RegTensor<half> v1, v2;
        LoadAlign(v1, rowPtr);
        Gather(reinterpret_cast<RegTensor<uint16_t> &>(v2), reinterpret_cast<RegTensor<uint16_t> &>(v1),
               reinterpret_cast<RegTensor<uint16_t> &>(gatherIdx));
        Add(v1, v1, v2, validMask);
        Select(v1, v1, zeroReg, validMask);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(rowPtr, v1, allMask);
    }
}

// Convert half K_new (log2-domain max) to natural-log FP32 K_s, setting -1e30f where sum <= 0.
__simd_vf__ inline void ConvertSplitMaxVF(__ubuf__ float *dstMax, __ubuf__ half *srcMaxH, __ubuf__ float *sumUb,
                                          uint32_t rows)
{
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregAll16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t cnt = rows;
    MaskReg preg = UpdateMask<float>(cnt);
    RegTensor<half> vMaxH;
    RegTensor<float> vEven, vOdd, vMax, vHi, vSum, vZero, vNegInf;
    LoadAlign(vMaxH, srcMaxH);
    LoadAlign(vSum, sumUb);
    Cast<float, half, lseCastH2F>(vEven, vMaxH, pregAll16);
    Cast<float, half, lseCastH2F_ODD>(vOdd, vMaxH, pregAll16);
    Interleave(vMax, vHi, vEven, vOdd);
    Muls(vMax, vMax, LSE_LN2_F32, pregAll);
    Duplicate(vZero, 0.0f);
    Duplicate(vNegInf, -1.0e30f);
    MaskReg bad;
    Compare<float, CMPMODE::LE>(bad, vSum, vZero, pregAll);
    Select(vMax, vNegInf, vMax, bad);
    StoreAlign(dstMax, vMax, preg);
}

// Transpose unnormalized [D=128, M=64] FP32 from attentionOutUB into contiguous [M=64, D=128] FP32 in dstMD.
__simd_vf__ inline void TransposeDM64ToMD128F32VF(__ubuf__ float *dstMD, __ubuf__ float *srcDM)
{
    MaskReg pregAll32 = CreateMask<float, MaskPattern::ALL>();
    // Process 8 D-rows x 64 M-cols at a time with 3-level Interleave on 64-float registers.
    for (uint16_t dBlk = 0; dBlk < 16; ++dBlk) {
        __ubuf__ float *sBase = srcDM + static_cast<uint32_t>(dBlk) * 8U * 64U;
        RegTensor<float> v0, v1, v2, v3, v4, v5, v6, v7;
        LoadAlign(v0, sBase + 64 * 0);
        LoadAlign(v1, sBase + 64 * 1);
        LoadAlign(v2, sBase + 64 * 2);
        LoadAlign(v3, sBase + 64 * 3);
        LoadAlign(v4, sBase + 64 * 4);
        LoadAlign(v5, sBase + 64 * 5);
        LoadAlign(v6, sBase + 64 * 6);
        LoadAlign(v7, sBase + 64 * 7);

        // Interleave pairs inside 64-float registers (each block of 8 floats is one 8-M subtile).
        RegTensor<float> a0, a1, a2, a3, a4, a5, a6, a7;
        Interleave(a0, a4, v0, v4);
        Interleave(a1, a5, v1, v5);
        Interleave(a2, a6, v2, v6);
        Interleave(a3, a7, v3, v7);

        RegTensor<float> b0, b1, b2, b3, b4, b5, b6, b7;
        Interleave(b0, b2, a0, a2);
        Interleave(b4, b6, a4, a6);
        Interleave(b1, b3, a1, a3);
        Interleave(b5, b7, a5, a7);

        RegTensor<float> c0, c1, c2, c3, c4, c5, c6, c7;
        Interleave(c0, c1, b0, b1);
        Interleave(c2, c3, b2, b3);
        Interleave(c4, c5, b4, b5);
        Interleave(c6, c7, b6, b7);

        // Each c[k] holds 8 blocks of 8 floats; block b of c[k] goes to row (m = b*8 + k), col (d = dBlk*8..dBlk*8+7).
        // Row stride in dstMD is 128 floats = 16 blocks of 8 floats!
        // DATA_BLOCK_COPY stride is 16 blocks -> writes 8 consecutive M-rows in one instruction? Wait:
        // After 3x Interleave of (v0..v7) of length 64:
        //   c0[0..7] = (v0[0],v1[0],v2[0],v3[0],v4[0],v5[0],v6[0],v7[0]) -> m=0, d=dBlk*8..+7
        //   c0[8..15] = (v0[1],v1[1],...) -> WAIT! Interleave interleaves adjacent elements across the full 64-lane register,
        //   so c0[0..7] = m=0, c0[8..15] = m=1, ..., c0[56..63] = m=7!
        //   c1 = m=8..15, c2 = m=16..23, ..., c7 = m=56..63!
        //   EXACTLY matching StoreAlign<float, DATA_BLOCK_COPY>(dstMD + dBlk*8 + k*8*128, c[k], 16, pregAll32)!
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(dstMD + dBlk * 8 + 0 * 8 * 128, c0, 16, pregAll32);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(dstMD + dBlk * 8 + 1 * 8 * 128, c1, 16, pregAll32);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(dstMD + dBlk * 8 + 2 * 8 * 128, c2, 16, pregAll32);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(dstMD + dBlk * 8 + 3 * 8 * 128, c3, 16, pregAll32);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(dstMD + dBlk * 8 + 4 * 8 * 128, c4, 16, pregAll32);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(dstMD + dBlk * 8 + 5 * 8 * 128, c5, 16, pregAll32);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(dstMD + dBlk * 8 + 6 * 8 * 128, c6, 16, pregAll32);
        StoreAlign<float, DataCopyMode::DATA_BLOCK_COPY>(dstMD + dBlk * 8 + 7 * 8 * 128, c7, 16, pregAll32);
    }
}

// Phase 2 Split-KV Combine accumulator (128 FP32 channels in 2 registers -> BF16).
__simd_vf__ inline void CombineScaleAdd128F32VF(__ubuf__ float *acc, __ubuf__ float *src, float alpha)
{
    MaskReg pregAll32 = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> a0, a1, s0, s1;
    LoadAlign(a0, acc);
    LoadAlign(a1, acc + 64);
    LoadAlign(s0, src);
    LoadAlign(s1, src + 64);
    Muls(s0, s0, alpha, pregAll32);
    Muls(s1, s1, alpha, pregAll32);
    Add(a0, a0, s0, pregAll32);
    Add(a1, a1, s1, pregAll32);
    StoreAlign(acc, a0, pregAll32);
    StoreAlign(acc + 64, a1, pregAll32);
}

constexpr static CastTrait kF32ToBf16Trait = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                               RoundMode::CAST_RINT};

__simd_vf__ inline void CombineNormalizeCast128Bf16VF(__ubuf__ bfloat16_t *dstBf16, __ubuf__ float *acc, float invSum)
{
    MaskReg pregAll32 = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> a0, a1;
    RegTensor<bfloat16_t> b0, b1;
    LoadAlign(a0, acc);
    LoadAlign(a1, acc + 64);
    Muls(a0, a0, invSum, pregAll32);
    Muls(a1, a1, invSum, pregAll32);
    AscendC::Reg::Cast<bfloat16_t, float, kF32ToBf16Trait>(b0, a0, pregAll32);
    AscendC::Reg::Cast<bfloat16_t, float, kF32ToBf16Trait>(b1, a1, pregAll32);
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstBf16, b0, pregAll32);
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstBf16 + 64, b1, pregAll32);
}

__simd_vf__ inline void CombineComputeAlphasVF(__ubuf__ float *dstAlpha, __ubuf__ float *srcMax, float kGlobal,
                                               uint32_t count)
{
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    uint32_t cnt = count;
    MaskReg preg = UpdateMask<float>(cnt);
    RegTensor<float> vMax;
    LoadAlign(vMax, srcMax);
    Adds(vMax, vMax, -kGlobal, pregAll);
    Reg::Exp<float, Reg::MaskMergeMode::ZEROING>(vMax, vMax, pregAll);
    StoreAlign(dstAlpha, vMax, preg);
}

__simd_vf__ inline void CombineScalarLogVF(__ubuf__ float *dstOut, float val, float addend)
{
    uint32_t one = 1U;
    MaskReg preg1 = UpdateMask<float>(one);
    RegTensor<float> v;
    Duplicate(v, val);
    Reg::Log<float, Reg::MaskMergeMode::ZEROING>(v, v, preg1);
    Adds(v, v, addend, preg1);
    StoreAlign(dstOut, v, preg1);
}

// Fused single-VF in-register Split-KV combine:
//   statUb[0..63]   holds k_s (s < alphaCnt)
//   statUb[64..127] holds sum_s (s < numSplits, and 1.0f at s = numSplits if hasSink)
__simd_vf__ inline void CombineAllSplitsFusedVF(__ubuf__ bfloat16_t *dstBf16, __ubuf__ float *lseOut,
                                                __ubuf__ float *allOut, __ubuf__ float *statUb, float kGlobal,
                                                uint16_t numSplits, uint16_t alphaCnt, bool writeLse)
{
    MaskReg pregAll32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregAll16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t cnt = alphaCnt;
    MaskReg pregValid = UpdateMask<float>(cnt);
    RegTensor<float> vMax, vSum, vAlpha, vWSum, vZero, vOnes;
    LoadAlign(vMax, statUb);
    LoadAlign(vSum, statUb + 64);
    Adds(vAlpha, vMax, -kGlobal, pregAll32);
    Reg::Exp<float, Reg::MaskMergeMode::ZEROING>(vAlpha, vAlpha, pregValid);
    Duplicate(vZero, 0.0f);
    MaskReg pregPos;
    Compare<float, CMPMODE::GT>(pregPos, vSum, vZero, pregValid);
    Select(vAlpha, vAlpha, vZero, pregPos);
    Mul(vWSum, vSum, vAlpha, pregAll32);

    RegTensor<int16_t> vLo, vHi, vIdxA, vIdxB;
    Duplicate(vLo, static_cast<int16_t>(0));
    Duplicate(vHi, static_cast<int16_t>(1));
    Interleave(vIdxA, vIdxB, vLo, vHi); // vIdxA = [0, 1, 0, 1, ...]
    RegTensor<float> a0, a1, vAccSum;
    Duplicate(a0, 0.0f);
    Duplicate(a1, 0.0f);
    Duplicate(vAccSum, 0.0f);
    for (uint16_t s = 0; s < numSplits; ++s) {
        RegTensor<float> vW, vWS, s0, s1;
        Gather(reinterpret_cast<RegTensor<uint16_t> &>(vW),
               reinterpret_cast<RegTensor<uint16_t> &>(vAlpha),
               reinterpret_cast<RegTensor<uint16_t> &>(vIdxA));
        Gather(reinterpret_cast<RegTensor<uint16_t> &>(vWS),
               reinterpret_cast<RegTensor<uint16_t> &>(vWSum),
               reinterpret_cast<RegTensor<uint16_t> &>(vIdxA));
        Add(vAccSum, vAccSum, vWS, pregAll32);
        LoadAlign(s0, allOut + static_cast<uint32_t>(s) * 128U);
        LoadAlign(s1, allOut + static_cast<uint32_t>(s) * 128U + 64U);
        Mul(s0, s0, vW, pregAll32);
        Mul(s1, s1, vW, pregAll32);
        Add(a0, a0, s0, pregAll32);
        Add(a1, a1, s1, pregAll32);
        Adds(vIdxA, vIdxA, static_cast<int16_t>(2), pregAll16);
    }
    if (alphaCnt > numSplits) {
        RegTensor<float> vWS;
        Gather(reinterpret_cast<RegTensor<uint16_t> &>(vWS),
               reinterpret_cast<RegTensor<uint16_t> &>(vWSum),
               reinterpret_cast<RegTensor<uint16_t> &>(vIdxA));
        Add(vAccSum, vAccSum, vWS, pregAll32);
    }
    Duplicate(vOnes, 1.0f);
    MaskReg pregBad;
    Compare<float, CMPMODE::LE>(pregBad, vAccSum, vZero, pregAll32);
    RegTensor<float> vInvSum;
    Div(vInvSum, vOnes, vAccSum, pregAll32);
    Select(vInvSum, vZero, vInvSum, pregBad);
    Mul(a0, a0, vInvSum, pregAll32);
    Mul(a1, a1, vInvSum, pregAll32);
    RegTensor<bfloat16_t> b0, b1;
    AscendC::Reg::Cast<bfloat16_t, float, kF32ToBf16Trait>(b0, a0, pregAll32);
    AscendC::Reg::Cast<bfloat16_t, float, kF32ToBf16Trait>(b1, a1, pregAll32);
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstBf16, b0, pregAll32);
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstBf16 + 64, b1, pregAll32);
    if (writeLse) {
        uint32_t one = 1U;
        MaskReg preg1 = UpdateMask<float>(one);
        RegTensor<float> vLse, vNegInf;
        Reg::Log<float, Reg::MaskMergeMode::ZEROING>(vLse, vAccSum, preg1);
        Adds(vLse, vLse, kGlobal, preg1);
        Duplicate(vNegInf, LSE_INF_F32);
        Select(vLse, vNegInf, vLse, pregBad);
        StoreAlign(lseOut, vLse, preg1);
    }
}

__aicore__ inline void JoinDualResidualLogits(const LocalTensor<half> &mm1Ub, uint16_t rows, uint16_t actMSize,
                                              uint16_t mOffset)
{
    JoinDualResidualLogitsVF((__ubuf__ half *)mm1Ub.GetPhyAddr(), rows, actMSize, mOffset);
}

__aicore__ inline void ConvertSplitMax(const LocalTensor<float> &dstMax, const LocalTensor<half> &srcMaxH,
                                       const LocalTensor<float> &sumUb, uint32_t rows)
{
    ConvertSplitMaxVF((__ubuf__ float *)dstMax.GetPhyAddr(), (__ubuf__ half *)srcMaxH.GetPhyAddr(),
                      (__ubuf__ float *)sumUb.GetPhyAddr(), rows);
}

__aicore__ inline void TransposeDM64ToMD128F32(const LocalTensor<float> &dstMD, const LocalTensor<float> &srcDM)
{
    TransposeDM64ToMD128F32VF((__ubuf__ float *)dstMD.GetPhyAddr(), (__ubuf__ float *)srcDM.GetPhyAddr());
}

} // namespace Mxfp4Api
#endif // VF_JOIN_DUAL_Q_MXFP4_H_
