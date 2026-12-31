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
/*!
 * \file vf_lse_dn_mxfp4.h
 * \brief LogSumExp (LSE) helper VFs for the A4C4 DN kernel (BNSD layout).
 */
#ifndef VF_LSE_DN_MXFP4_H_
#define VF_LSE_DN_MXFP4_H_
#include "kernel_tensor.h"
#include "vf_common_def.h"
namespace Mxfp4Api {
using AscendC::LocalTensor;
using namespace AscendC;
using namespace Reg;

constexpr float LSE_LN2_F32 = 0.6931471805599453f;
constexpr float LSE_INF_F32 = __builtin_inff();
constexpr static AscendC::Reg::CastTrait lseCastH2F = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
// half->float widening cast selects EVEN (ZERO) or ODD (ONE) half lanes.
constexpr static AscendC::Reg::CastTrait lseCastH2F_ODD = {
    AscendC::Reg::RegLayout::ONE,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// Copy up to 64 half K_new values (one vector core's M rows) into a ring slot.
__simd_vf__ inline void copyLseMaxVF(__ubuf__ half *dst, __ubuf__ half *src, uint32_t count)
{
    uint32_t cnt = count;
    MaskReg preg = UpdateMask<half>(cnt);
    RegTensor<half> vreg;
    LoadAlign(vreg, src);
    StoreAlign<half, StoreDist::DIST_NORM_B16>(dst, vreg, preg);
}

// LSE[row] = log(rowsum[row]) + K_new[row] * ln2 (contiguous output).
// globalRowsumUB is in natural exp scale relative to K_new * ln2; K_new is the
// per-row log2-domain integer max (half) stored by UpdatePScale.
__simd_vf__ inline void computeLseContigVF(__ubuf__ float *dst, __ubuf__ float *sumUb, __ubuf__ half *maxUb,
                                           uint32_t count)
{
    uint32_t cnt = count;
    MaskReg preg = UpdateMask<float>(cnt);
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregAll16 = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<float> v_sum, v_max, v_max_even, v_max_odd, v_max_hi, v_res, v_zero, v_inf;
    RegTensor<half> v_max_h;
    LoadAlign(v_sum, sumUb);
    LoadAlign(v_max_h, maxUb);
    Cast<float, half, lseCastH2F>(v_max_even, v_max_h, pregAll16);
    Cast<float, half, lseCastH2F_ODD>(v_max_odd, v_max_h, pregAll16);
    Interleave(v_max, v_max_hi, v_max_even, v_max_odd);
    Muls(v_max, v_max, LSE_LN2_F32, pregAll);
    Reg::Log<float, Reg::MaskMergeMode::ZEROING>(v_res, v_sum, pregAll);
    Reg::Add<float, Reg::MaskMergeMode::ZEROING>(v_res, v_res, v_max, pregAll);
    Duplicate(v_zero, 0.0f);
    Duplicate(v_inf, LSE_INF_F32);
    MaskReg preg_bad;
    Compare<float, CMPMODE::LE>(preg_bad, v_sum, v_zero, pregAll);
    Select(v_res, v_inf, v_res, preg_bad);
    StoreAlign(dst, v_res, preg);
}

// Expand rows contiguous floats to 32B-aligned rows (8 floats per row), matching
// DataCopyPad UB->GM with blockLen=4 (source advances 32B per block).
__simd_vf__ inline void expandLseStride8VF(__ubuf__ float *dst, __ubuf__ float *src, uint32_t rows)
{
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    uint32_t loops = (rows + 7U) / 8U;
    for (uint32_t i = 0; i < loops; ++i) {
        RegTensor<float> vreg;
        LoadAlign<float, LoadDist::DIST_E2B_B32>(vreg, src + i * 8U);
        StoreAlign(dst + i * 64U, vreg, pregAll);
    }
}

__aicore__ inline void CopyLseMaxToRing(const LocalTensor<half> &dst, const LocalTensor<half> &src, uint32_t count)
{
    copyLseMaxVF((__ubuf__ half *)dst.GetPhyAddr(), (__ubuf__ half *)src.GetPhyAddr(), count);
}

__aicore__ inline void ComputeLseContig(const LocalTensor<float> &dst, const LocalTensor<float> &sumUb,
                                        const LocalTensor<half> &maxUb, uint32_t count)
{
    computeLseContigVF((__ubuf__ float *)dst.GetPhyAddr(), (__ubuf__ float *)sumUb.GetPhyAddr(),
                       (__ubuf__ half *)maxUb.GetPhyAddr(), count);
}

__aicore__ inline void ExpandLseStride8(const LocalTensor<float> &dst, const LocalTensor<float> &src, uint32_t rows)
{
    expandLseStride8VF((__ubuf__ float *)dst.GetPhyAddr(), (__ubuf__ float *)src.GetPhyAddr(), rows);
}

} // namespace Mxfp4Api
#endif // VF_LSE_DN_MXFP4_H_
