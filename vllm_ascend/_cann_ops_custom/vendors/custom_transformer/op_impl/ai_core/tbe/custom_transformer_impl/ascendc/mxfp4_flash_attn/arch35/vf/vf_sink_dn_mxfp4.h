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
 * \file vf_sink_dn_mxfp4.h
 * \brief Add learnable-sink contribution exp(sink - K_new * ln2) to the A4C4 rowsum.
 */
#ifndef VF_SINK_DN_MXFP4_H_
#define VF_SINK_DN_MXFP4_H_
#include "kernel_tensor.h"
#include "vf_common_def.h"
#include "vf_lse_dn_mxfp4.h"
namespace Mxfp4Api {
using AscendC::LocalTensor;
using namespace AscendC;
using namespace Reg;

__simd_vf__ inline void addSinkTermVF(__ubuf__ float *sumUb, __ubuf__ half *maxUb, __ubuf__ float *sinkUb,
                                      uint32_t rows)
{
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregAll16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t cnt = rows;
    MaskReg preg = UpdateMask<float>(cnt);
    RegTensor<float> v_sum, v_sink, v_max, v_max_hi, v_max_even, v_max_odd, v_exp;
    RegTensor<half> v_max_h;
    LoadAlign(v_sum, sumUb);
    LoadAlign(v_sink, sinkUb);
    LoadAlign(v_max_h, maxUb);
    Cast<float, half, lseCastH2F>(v_max_even, v_max_h, pregAll16);
    Cast<float, half, lseCastH2F_ODD>(v_max_odd, v_max_h, pregAll16);
    Interleave(v_max, v_max_hi, v_max_even, v_max_odd);
    Muls(v_max, v_max, LSE_LN2_F32, pregAll);
    Sub(v_exp, v_sink, v_max, pregAll);
    Reg::Exp<float, Reg::MaskMergeMode::ZEROING>(v_exp, v_exp, pregAll);
    Add(v_sum, v_sum, v_exp, pregAll);
    StoreAlign(sumUb, v_sum, preg);
}

__aicore__ inline void AddSinkTermVF(const LocalTensor<float> &sumUb, const LocalTensor<half> &maxUb,
                                     const LocalTensor<float> &sinkUb, uint32_t rows)
{
    addSinkTermVF((__ubuf__ float *)sumUb.GetPhyAddr(), (__ubuf__ half *)maxUb.GetPhyAddr(),
                  (__ubuf__ float *)sinkUb.GetPhyAddr(), rows);
}

} // namespace Mxfp4Api
#endif // VF_SINK_DN_MXFP4_H_
