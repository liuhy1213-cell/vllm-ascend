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
 * \file vf_mask_dn_mxfp4.h
 * \brief Analytic causal/BAND mask for the A4C4 DN kernel.
 *
 * The MM1 result in UB is S^T laid out as [S2 rows][S1 query lanes]:
 * - PACKED_64=false: row stride 128 halfs (disjoint 64KB ping-pong buffers).
 * - PACKED_64=true : row stride 64 halfs (2 consecutive S2 rows packed per 256B vector).
 * Masked entries are set to MIN_VALUE (-65504) so the fused softmax VF
 * produces zero probability without changing the unmasked path.
 */
#ifndef VF_MASK_DN_MXFP4_H_
#define VF_MASK_DN_MXFP4_H_
#include "kernel_tensor.h"
#include "vf_common_def.h"
namespace Mxfp4Api {
using AscendC::LocalTensor;
using namespace AscendC;
using namespace Reg;

// SMALL_S1=false: query tile spans at most two head segments (actS1 >= 128).
//   base0/base1 are per-segment maskLine/leftSeed bases relative to the tile.
// SMALL_S1=true : actS1 < 128, per-lane s1 = (s1Start + lane) % actS1 is
//   computed with half division (all values < 256 are exact).
template <bool SMALL_S1, bool PACKED_64 = false>
__simd_vf__ inline void apply_mask_dn_vf(__ubuf__ half *s, uint16_t rows, uint16_t actMSize,
                                         int32_t base0, int32_t base1, int32_t leftBase0, int32_t leftBase1,
                                         uint32_t boundary, uint16_t s1Start, uint16_t actS1Size,
                                         int32_t smallRightBase, int32_t smallLeftBase, int32_t minLeftMask,
                                         __ubuf__ uint8_t *dupLoIdx = nullptr)
{
    MaskReg preg_all_16bit = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<half> v_mask_base, v_left_base;
    if constexpr (SMALL_S1) {
        RegTensor<half> v_s1, v_act_s1, v_q;
        Arange(v_s1, static_cast<half>(s1Start));
        Duplicate(v_act_s1, static_cast<half>(actS1Size));
        Div(v_q, v_s1, v_act_s1, preg_all_16bit);
        Truncate<half, RoundMode::CAST_FLOOR>(v_q, v_q, preg_all_16bit);
        Mul(v_q, v_q, v_act_s1, preg_all_16bit);
        Sub(v_s1, v_s1, v_q, preg_all_16bit);
        Adds(v_mask_base, v_s1, static_cast<half>(smallRightBase), preg_all_16bit);
        Adds(v_left_base, v_s1, static_cast<half>(smallLeftBase), preg_all_16bit);
    } else {
        RegTensor<half> v_j, v_bound, v_base_a, v_base_b, v_left_a, v_left_b;
        MaskReg preg_seg0;
        Arange(v_j, static_cast<half>(0));
        Duplicate(v_bound, static_cast<half>(boundary));
        Compare<half, CMPMODE::LT>(preg_seg0, v_j, v_bound, preg_all_16bit);
        Arange(v_base_a, static_cast<half>(base0));
        Arange(v_base_b, static_cast<half>(base1));
        Select(v_mask_base, v_base_a, v_base_b, preg_seg0);
        Arange(v_left_a, static_cast<half>(leftBase0));
        Arange(v_left_b, static_cast<half>(leftBase1));
        Select(v_left_base, v_left_a, v_left_b, preg_seg0);
    }
    if (minLeftMask >= 0) {
        RegTensor<half> v_min_left;
        Duplicate(v_min_left, static_cast<half>(minLeftMask));
        Max(v_left_base, v_left_base, v_min_left, preg_all_16bit);
    }

    RegTensor<half> v_min, v_k;
    Duplicate(v_min, MIN_VALUE);
    if constexpr (PACKED_64) {
        RegTensor<uint8_t> idx_dup;
        LoadAlign(idx_dup, dupLoIdx);
        Gather((RegTensor<uint8_t> &)v_mask_base, (RegTensor<uint8_t> &)v_mask_base, idx_dup);
        Gather((RegTensor<uint8_t> &)v_left_base, (RegTensor<uint8_t> &)v_left_base, idx_dup);
        RegTensor<half> v_lane_idx, v_act_m;
        Arange(v_lane_idx, static_cast<half>(0));
        Gather((RegTensor<uint8_t> &)v_lane_idx, (RegTensor<uint8_t> &)v_lane_idx, idx_dup);
        Duplicate(v_act_m, static_cast<half>(actMSize));
        MaskReg preg_lane;
        Compare<half, CMPMODE::LT>(preg_lane, v_lane_idx, v_act_m, preg_all_16bit);
        uint32_t loCnt = 64U;
        MaskReg preg_lo64 = UpdateMask<half>(loCnt);
        MaskReg preg_hi64;
        MaskNot(preg_hi64, preg_lo64, preg_all_16bit);
        Duplicate(v_k, static_cast<half>(0));
        Adds(v_k, v_k, ONE_VALUE, preg_hi64);
        MaskReg preg_r, preg_l, preg_keep;
        for (uint16_t k = 0; k < rows; k += 2) {
            RegTensor<half> v_src;
            LoadAlign(v_src, s + static_cast<uint32_t>(k) * 64U);
            Compare<half, CMPMODE::GE>(preg_r, v_mask_base, v_k, preg_all_16bit);
            Compare<half, CMPMODE::GT>(preg_l, v_k, v_left_base, preg_all_16bit);
            And(preg_keep, preg_r, preg_l, preg_all_16bit);
            And(preg_keep, preg_keep, preg_lane, preg_all_16bit);
            Select(v_src, v_src, v_min, preg_keep);
            StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(s + static_cast<uint32_t>(k) * 64U, v_src,
                                                            preg_all_16bit);
            Adds(v_k, v_k, TWO_VALE, preg_all_16bit);
        }
    } else {
        uint32_t lane_cnt = actMSize;
        MaskReg preg_lane = UpdateMask<half>(lane_cnt);
        Duplicate(v_k, static_cast<half>(0));
        MaskReg preg_r, preg_l, preg_keep;
        for (uint16_t k = 0; k < rows; ++k) {
            RegTensor<half> v_src;
            LoadAlign(v_src, s + static_cast<uint32_t>(k) * 128U);
            Compare<half, CMPMODE::GE>(preg_r, v_mask_base, v_k, preg_all_16bit);
            Compare<half, CMPMODE::GT>(preg_l, v_k, v_left_base, preg_all_16bit);
            And(preg_keep, preg_r, preg_l, preg_all_16bit);
            And(preg_keep, preg_keep, preg_lane, preg_all_16bit);
            Select(v_src, v_src, v_min, preg_keep);
            StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(s + static_cast<uint32_t>(k) * 128U, v_src,
                                                            preg_all_16bit);
            Adds(v_k, v_k, ONE_VALUE, preg_all_16bit);
        }
    }
}

// S1G layout (TND/BSND): lane j maps to s1 = baseS1 + floor((rem + j) / gSize).
template <bool PACKED_64 = false>
__simd_vf__ inline void apply_mask_s1g_vf(__ubuf__ half *s, uint16_t rows, uint16_t actMSize,
                                          int32_t rightBase, int32_t leftBase, uint16_t rem, uint16_t gSize,
                                          int32_t minLeftMask, __ubuf__ uint8_t *dupLoIdx = nullptr)
{
    MaskReg preg_all_16bit = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<half> v_j, v_g, v_q, v_mask_base, v_left_base;
    Arange(v_j, static_cast<half>(rem));
    Duplicate(v_g, static_cast<half>(gSize));
    Div(v_q, v_j, v_g, preg_all_16bit);
    Truncate<half, RoundMode::CAST_FLOOR>(v_q, v_q, preg_all_16bit);
    Adds(v_mask_base, v_q, static_cast<half>(rightBase), preg_all_16bit);
    Adds(v_left_base, v_q, static_cast<half>(leftBase), preg_all_16bit);
    if (minLeftMask >= 0) {
        RegTensor<half> v_min_left;
        Duplicate(v_min_left, static_cast<half>(minLeftMask));
        Max(v_left_base, v_left_base, v_min_left, preg_all_16bit);
    }

    RegTensor<half> v_min, v_k;
    Duplicate(v_min, MIN_VALUE);
    if constexpr (PACKED_64) {
        RegTensor<uint8_t> idx_dup;
        LoadAlign(idx_dup, dupLoIdx);
        Gather((RegTensor<uint8_t> &)v_mask_base, (RegTensor<uint8_t> &)v_mask_base, idx_dup);
        Gather((RegTensor<uint8_t> &)v_left_base, (RegTensor<uint8_t> &)v_left_base, idx_dup);
        RegTensor<half> v_lane_idx, v_act_m;
        Arange(v_lane_idx, static_cast<half>(0));
        Gather((RegTensor<uint8_t> &)v_lane_idx, (RegTensor<uint8_t> &)v_lane_idx, idx_dup);
        Duplicate(v_act_m, static_cast<half>(actMSize));
        MaskReg preg_lane;
        Compare<half, CMPMODE::LT>(preg_lane, v_lane_idx, v_act_m, preg_all_16bit);
        uint32_t loCnt = 64U;
        MaskReg preg_lo64 = UpdateMask<half>(loCnt);
        MaskReg preg_hi64;
        MaskNot(preg_hi64, preg_lo64, preg_all_16bit);
        Duplicate(v_k, static_cast<half>(0));
        Adds(v_k, v_k, ONE_VALUE, preg_hi64);
        MaskReg preg_r, preg_l, preg_keep;
        for (uint16_t k = 0; k < rows; k += 2) {
            RegTensor<half> v_src;
            LoadAlign(v_src, s + static_cast<uint32_t>(k) * 64U);
            Compare<half, CMPMODE::GE>(preg_r, v_mask_base, v_k, preg_all_16bit);
            Compare<half, CMPMODE::GT>(preg_l, v_k, v_left_base, preg_all_16bit);
            And(preg_keep, preg_r, preg_l, preg_all_16bit);
            And(preg_keep, preg_keep, preg_lane, preg_all_16bit);
            Select(v_src, v_src, v_min, preg_keep);
            StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(s + static_cast<uint32_t>(k) * 64U, v_src,
                                                            preg_all_16bit);
            Adds(v_k, v_k, TWO_VALE, preg_all_16bit);
        }
    } else {
        uint32_t lane_cnt = actMSize;
        MaskReg preg_lane = UpdateMask<half>(lane_cnt);
        Duplicate(v_k, static_cast<half>(0));
        MaskReg preg_r, preg_l, preg_keep;
        for (uint16_t k = 0; k < rows; ++k) {
            RegTensor<half> v_src;
            LoadAlign(v_src, s + static_cast<uint32_t>(k) * 128U);
            Compare<half, CMPMODE::GE>(preg_r, v_mask_base, v_k, preg_all_16bit);
            Compare<half, CMPMODE::GT>(preg_l, v_k, v_left_base, preg_all_16bit);
            And(preg_keep, preg_r, preg_l, preg_all_16bit);
            And(preg_keep, preg_keep, preg_lane, preg_all_16bit);
            Select(v_src, v_src, v_min, preg_keep);
            StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(s + static_cast<uint32_t>(k) * 128U, v_src,
                                                            preg_all_16bit);
            Adds(v_k, v_k, ONE_VALUE, preg_all_16bit);
        }
    }
}

template <bool PACKED_64 = false>
__aicore__ inline void ApplyMaskS1GVF(const LocalTensor<half> &srcTensor, uint16_t rows, uint16_t actMSize,
                                      int32_t rightBase, int32_t leftBase, uint16_t rem, uint16_t gSize,
                                      int32_t minLeftMask = -1,
                                      const LocalTensor<uint8_t> &dupLoIdxBuf = LocalTensor<uint8_t>())
{
    __ubuf__ half *s = (__ubuf__ half *)srcTensor.GetPhyAddr();
    __ubuf__ uint8_t *dupLoIdx = PACKED_64 ? (__ubuf__ uint8_t *)dupLoIdxBuf.GetPhyAddr() : nullptr;
    apply_mask_s1g_vf<PACKED_64>(s, rows, actMSize, rightBase, leftBase, rem, gSize, minLeftMask, dupLoIdx);
}

template <bool SMALL_S1, bool PACKED_64 = false>
__aicore__ inline void ApplyMaskDnVF(const LocalTensor<half> &srcTensor, uint16_t rows, uint16_t actMSize,
                                     int32_t base0, int32_t base1, int32_t leftBase0, int32_t leftBase1,
                                     uint32_t boundary, uint16_t s1Start, uint16_t actS1Size,
                                     int32_t smallRightBase, int32_t smallLeftBase, int32_t minLeftMask = -1,
                                     const LocalTensor<uint8_t> &dupLoIdxBuf = LocalTensor<uint8_t>())
{
    __ubuf__ half *s = (__ubuf__ half *)srcTensor.GetPhyAddr();
    __ubuf__ uint8_t *dupLoIdx = PACKED_64 ? (__ubuf__ uint8_t *)dupLoIdxBuf.GetPhyAddr() : nullptr;
    apply_mask_dn_vf<SMALL_S1, PACKED_64>(s, rows, actMSize, base0, base1, leftBase0, leftBase1, boundary, s1Start,
                                          actS1Size, smallRightBase, smallLeftBase, minLeftMask, dupLoIdx);
}

} // namespace Mxfp4Api
#endif // VF_MASK_DN_MXFP4_H_
