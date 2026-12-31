/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file vf_softmax_dn_cast_nz_mxfp4.h
 * \brief
 */

#ifndef VF_SOFTMAX_DN_CAST_NZ_MXFP4_QS128_KVS256_H_
#define VF_SOFTMAX_DN_CAST_NZ_MXFP4_QS128_KVS256_H_
#include "kernel_tensor.h"
#include "vf_common_def.h"
namespace Mxfp4Api {
using AscendC::LocalTensor;
using namespace AscendC;
using namespace Reg;

template <bool clear_gmax, typename T, typename T2, bool hasAtten = false, bool hasSink = false,
          uint16_t S2Base = 256, uint16_t S1Base = 128, bool pScaleAdapt = false, bool narrowM64 = false,
          bool clipAvoid = false>
__simd_vf__ inline void softmax_with_group_max_qs128_kvs256_vf(__ubuf__ T2 *pDest, __ubuf__ T *s,
                                                               __ubuf__ T *local_group_max, __ubuf__ T *global_max,
                                                               __ubuf__ uint8_t *indexesUb, const T dScale,
                                                               const T pScaleThreshold, const T pScaleMinExpOffset, __ubuf__ half *sinkUb)
{
    // ====================== 寄存器定义 ======================
    RegTensor<half> src_c0, src_c1, src_c2, src_c3;
    RegTensor<half> src_n0, src_n1, src_n2, src_n3;
    RegTensor<half> curr_group_max;
    RegTensor<half> next_group_max;
    RegTensor<half> group_gmax;
    RegTensor<uint8_t> idx_nd2nz;

    // 量化专用寄存器
    RegTensor<bfloat16_t> src_bf16_0, src_bf16_1, src_bf16_2, src_bf16_3;
    RegTensor<float4_e2m1x2_t> quant_0, quant_1, quant_2, quant_3;

    // ====================== 分块常量 ======================
    constexpr uint16_t ROWS_PER_GROUP = 32;
    constexpr uint16_t GROUP_COUNT = S2Base / ROWS_PER_GROUP;
    constexpr uint16_t LAST_GRP = GROUP_COUNT - 1;
    constexpr uint16_t ROW_SUB_LOOP = 4;
    constexpr uint16_t ITER_PER_GROUP = ROWS_PER_GROUP / ROW_SUB_LOOP;

    // ====================== 掩码定义 ======================
    MaskReg preg_all_16bit = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg preg_all_8bit = CreateMask<uint8_t, MaskPattern::ALL>();

    RegTensor<T> vreg_threshold, vreg_rel, vreg_inc, vreg_min_exp;
    MaskReg preg_underflow;
    if constexpr (pScaleAdapt) {
        Duplicate(vreg_threshold, pScaleThreshold);
    }

    if constexpr (narrowM64) {
        // PACKED_2X_NARROW_M64: s has row stride 64 halfs (2 consecutive S2 rows per 256B load).
        // Index slots: +256 idx_packed, +512 idx_swap_half, +768 idx_dup_lo.
        RegTensor<uint8_t> idx_swap;
        if constexpr (hasSink || !clear_gmax) {
            LoadAlign(idx_swap, indexesUb + 768);
        }
        RegTensor<half> v_sink_k;
        if constexpr (hasSink) {
            RegTensor<half> v_sink;
            LoadAlign(v_sink, sinkUb);
            Gather((RegTensor<uint8_t> &)v_sink, (RegTensor<uint8_t> &)v_sink, idx_swap);
            Muls(v_sink_k, v_sink, INV_LN2, preg_all_16bit);
            Truncate<half, RoundMode::CAST_FLOOR>(v_sink_k, v_sink_k, preg_all_16bit);
        }
        if constexpr (clear_gmax) {
            Duplicate(group_gmax, MIN_VALUE);
        } else {
            LoadAlign(group_gmax, global_max);
            Gather((RegTensor<uint8_t> &)group_gmax, (RegTensor<uint8_t> &)group_gmax, idx_swap);
        }
        if constexpr (hasSink) {
            Max(group_gmax, group_gmax, v_sink_k, preg_all_16bit);
        }

        LoadAlign(idx_nd2nz, indexesUb + 256); // idx_packed
        LoadAlign(idx_swap, indexesUb + 512);  // idx_swap_half

        // Precompute Group 0 max: 4 iterations * 4 packed vectors = 32 rows.
        Duplicate(curr_group_max, MIN_VALUE);
        for (uint16_t iter = 0; iter < 4; ++iter) {
            LoadAlign(src_c0, s + (iter * 4 + 0) * 128);
            LoadAlign(src_c1, s + (iter * 4 + 1) * 128);
            LoadAlign(src_c2, s + (iter * 4 + 2) * 128);
            LoadAlign(src_c3, s + (iter * 4 + 3) * 128);

            Max(src_c0, src_c0, src_c1, preg_all_16bit);
            Max(src_c2, src_c2, src_c3, preg_all_16bit);
            Max(curr_group_max, curr_group_max, src_c0, preg_all_16bit);
            Max(curr_group_max, curr_group_max, src_c2, preg_all_16bit);
        }
        Gather((RegTensor<uint8_t> &)src_c0, (RegTensor<uint8_t> &)curr_group_max, idx_swap);
        Max(curr_group_max, curr_group_max, src_c0, preg_all_16bit);

        Muls(curr_group_max, curr_group_max, dScale, preg_all_16bit);
        Muls(curr_group_max, curr_group_max, INV_LN2, preg_all_16bit);
        if constexpr (clipAvoid) {
            RegTensor<T> vreg_clip_floor, vreg_clip_frac, vreg_clip_threshold;
            MaskReg preg_clip;
            Duplicate(vreg_clip_threshold, LOG2_SIX_MINUS_TWO);
            Truncate<T, RoundMode::CAST_FLOOR>(vreg_clip_floor, curr_group_max, preg_all_16bit);
            Sub(vreg_clip_frac, curr_group_max, vreg_clip_floor, preg_all_16bit);
            Compare<T, CMPMODE::GT>(preg_clip, vreg_clip_frac, vreg_clip_threshold, preg_all_16bit);
            Adds(vreg_inc, vreg_clip_floor, ONE_VALUE, preg_all_16bit);
            Select(curr_group_max, vreg_inc, vreg_clip_floor, preg_clip);
        } else {
            Truncate<T, RoundMode::CAST_FLOOR>(curr_group_max, curr_group_max, preg_all_16bit);
        }
        if constexpr (hasSink) {
            Max(curr_group_max, curr_group_max, v_sink_k, preg_all_16bit);
        }
        Max(group_gmax, group_gmax, curr_group_max, preg_all_16bit);
        if constexpr (pScaleAdapt) {
            Sub(vreg_rel, curr_group_max, group_gmax, preg_all_16bit);
            Compare<T, CMPMODE::LE>(preg_underflow, vreg_rel, vreg_threshold, preg_all_16bit);
            Adds(vreg_inc, curr_group_max, ONE_VALUE, preg_all_16bit);
            Select(curr_group_max, vreg_inc, curr_group_max, preg_underflow);
        }
        Adds(vreg_min_exp, group_gmax, pScaleMinExpOffset, preg_all_16bit);
        Max(curr_group_max, curr_group_max, vreg_min_exp, preg_all_16bit);
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>(local_group_max, curr_group_max, preg_all_16bit);
        Adds(curr_group_max, curr_group_max, NEG_TWO_VALE, preg_all_16bit);
        Muls(curr_group_max, curr_group_max, LN2, preg_all_16bit);

        // Loop A: Groups 0 .. LAST_GRP-1 (100% branchless, unconditional next-group prefetch).
        for (uint16_t i = 0; i < LAST_GRP; ++i) {
            Duplicate(next_group_max, MIN_VALUE);
            for (uint16_t j = 0; j < 4; ++j) {
                const uint32_t nBase = (static_cast<uint32_t>(i + 1U) * 16U + j * 4U) * 128U;
                LoadAlign(src_n0, s + nBase + 0U * 128U);
                LoadAlign(src_n1, s + nBase + 1U * 128U);
                LoadAlign(src_n2, s + nBase + 2U * 128U);
                LoadAlign(src_n3, s + nBase + 3U * 128U);
                Max(src_n0, src_n0, src_n1, preg_all_16bit);
                Max(src_n2, src_n2, src_n3, preg_all_16bit);
                Max(next_group_max, next_group_max, src_n0, preg_all_16bit);
                Max(next_group_max, next_group_max, src_n2, preg_all_16bit);

                const uint32_t cBase = (static_cast<uint32_t>(i) * 16U + j * 4U) * 128U;
                LoadAlign(src_c0, s + cBase + 0U * 128U);
                LoadAlign(src_c1, s + cBase + 1U * 128U);
                LoadAlign(src_c2, s + cBase + 2U * 128U);
                LoadAlign(src_c3, s + cBase + 3U * 128U);

                Muls(src_c0, src_c0, dScale, preg_all_16bit);
                Muls(src_c1, src_c1, dScale, preg_all_16bit);
                Muls(src_c2, src_c2, dScale, preg_all_16bit);
                Muls(src_c3, src_c3, dScale, preg_all_16bit);

                Sub(src_c0, src_c0, curr_group_max, preg_all_16bit);
                Sub(src_c1, src_c1, curr_group_max, preg_all_16bit);
                Sub(src_c2, src_c2, curr_group_max, preg_all_16bit);
                Sub(src_c3, src_c3, curr_group_max, preg_all_16bit);

                Exp(src_c0, src_c0, preg_all_16bit);
                Exp(src_c1, src_c1, preg_all_16bit);
                Exp(src_c2, src_c2, preg_all_16bit);
                Exp(src_c3, src_c3, preg_all_16bit);

                Cast<bfloat16_t, T, castTraitZero>(src_bf16_0, src_c0, preg_all_16bit);
                Cast<bfloat16_t, T, castTraitZero>(src_bf16_1, src_c1, preg_all_16bit);
                Cast<bfloat16_t, T, castTraitZero>(src_bf16_2, src_c2, preg_all_16bit);
                Cast<bfloat16_t, T, castTraitZero>(src_bf16_3, src_c3, preg_all_16bit);

                Cast<float4_e2m1x2_t, bfloat16_t, castTraitZero>(quant_0, src_bf16_0, preg_all_16bit);
                Cast<float4_e2m1x2_t, bfloat16_t, castTraitOne>(quant_1, src_bf16_1, preg_all_16bit);
                Cast<float4_e2m1x2_t, bfloat16_t, castTraitTwo>(quant_2, src_bf16_2, preg_all_16bit);
                Cast<float4_e2m1x2_t, bfloat16_t, castTraitThree>(quant_3, src_bf16_3, preg_all_16bit);

                Or((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_1,
                   preg_all_8bit);
                Or((RegTensor<uint8_t> &)quant_2, (RegTensor<uint8_t> &)quant_2, (RegTensor<uint8_t> &)quant_3,
                   preg_all_8bit);
                Or((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_2,
                   preg_all_8bit);
                Gather((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, idx_nd2nz);

                StoreAlign(((__ubuf__ uint8_t *&)pDest) + i * 2048 + j * 512, (RegTensor<uint8_t> &)quant_0,
                           preg_all_8bit);
            }

            Gather((RegTensor<uint8_t> &)src_c0, (RegTensor<uint8_t> &)next_group_max, idx_swap);
            Max(next_group_max, next_group_max, src_c0, preg_all_16bit);

            Muls(next_group_max, next_group_max, dScale, preg_all_16bit);
            Muls(next_group_max, next_group_max, INV_LN2, preg_all_16bit);
            if constexpr (clipAvoid) {
                RegTensor<T> vreg_clip_floor, vreg_clip_frac, vreg_clip_threshold;
                MaskReg preg_clip;
                Duplicate(vreg_clip_threshold, LOG2_SIX_MINUS_TWO);
                Truncate<T, RoundMode::CAST_FLOOR>(vreg_clip_floor, next_group_max, preg_all_16bit);
                Sub(vreg_clip_frac, next_group_max, vreg_clip_floor, preg_all_16bit);
                Compare<T, CMPMODE::GT>(preg_clip, vreg_clip_frac, vreg_clip_threshold, preg_all_16bit);
                Adds(vreg_inc, vreg_clip_floor, ONE_VALUE, preg_all_16bit);
                Select(next_group_max, vreg_inc, vreg_clip_floor, preg_clip);
            } else {
                Truncate<T, RoundMode::CAST_FLOOR>(next_group_max, next_group_max, preg_all_16bit);
            }
            if constexpr (hasSink) {
                Max(next_group_max, next_group_max, v_sink_k, preg_all_16bit);
            }
            Max(group_gmax, group_gmax, next_group_max, preg_all_16bit);
            if constexpr (pScaleAdapt) {
                Sub(vreg_rel, next_group_max, group_gmax, preg_all_16bit);
                Compare<T, CMPMODE::LE>(preg_underflow, vreg_rel, vreg_threshold, preg_all_16bit);
                Adds(vreg_inc, next_group_max, ONE_VALUE, preg_all_16bit);
                Select(next_group_max, vreg_inc, next_group_max, preg_underflow);
            }
            Adds(vreg_min_exp, group_gmax, pScaleMinExpOffset, preg_all_16bit);
            Max(next_group_max, next_group_max, vreg_min_exp, preg_all_16bit);

            StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>(local_group_max + ((i + 1) * S1Base), next_group_max,
                                                         preg_all_16bit);
            Adds(next_group_max, next_group_max, NEG_TWO_VALE, preg_all_16bit);
            Muls(curr_group_max, next_group_max, LN2, preg_all_16bit);
        }

        // Peeled Group B: LAST_GRP (100% branchless, no next-group loads).
        for (uint16_t j = 0; j < 4; ++j) {
            const uint32_t cBase = (static_cast<uint32_t>(LAST_GRP) * 16U + j * 4U) * 128U;
            LoadAlign(src_c0, s + cBase + 0U * 128U);
            LoadAlign(src_c1, s + cBase + 1U * 128U);
            LoadAlign(src_c2, s + cBase + 2U * 128U);
            LoadAlign(src_c3, s + cBase + 3U * 128U);

            Muls(src_c0, src_c0, dScale, preg_all_16bit);
            Muls(src_c1, src_c1, dScale, preg_all_16bit);
            Muls(src_c2, src_c2, dScale, preg_all_16bit);
            Muls(src_c3, src_c3, dScale, preg_all_16bit);

            Sub(src_c0, src_c0, curr_group_max, preg_all_16bit);
            Sub(src_c1, src_c1, curr_group_max, preg_all_16bit);
            Sub(src_c2, src_c2, curr_group_max, preg_all_16bit);
            Sub(src_c3, src_c3, curr_group_max, preg_all_16bit);

            Exp(src_c0, src_c0, preg_all_16bit);
            Exp(src_c1, src_c1, preg_all_16bit);
            Exp(src_c2, src_c2, preg_all_16bit);
            Exp(src_c3, src_c3, preg_all_16bit);

            Cast<bfloat16_t, T, castTraitZero>(src_bf16_0, src_c0, preg_all_16bit);
            Cast<bfloat16_t, T, castTraitZero>(src_bf16_1, src_c1, preg_all_16bit);
            Cast<bfloat16_t, T, castTraitZero>(src_bf16_2, src_c2, preg_all_16bit);
            Cast<bfloat16_t, T, castTraitZero>(src_bf16_3, src_c3, preg_all_16bit);

            Cast<float4_e2m1x2_t, bfloat16_t, castTraitZero>(quant_0, src_bf16_0, preg_all_16bit);
            Cast<float4_e2m1x2_t, bfloat16_t, castTraitOne>(quant_1, src_bf16_1, preg_all_16bit);
            Cast<float4_e2m1x2_t, bfloat16_t, castTraitTwo>(quant_2, src_bf16_2, preg_all_16bit);
            Cast<float4_e2m1x2_t, bfloat16_t, castTraitThree>(quant_3, src_bf16_3, preg_all_16bit);

            Or((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_1,
               preg_all_8bit);
            Or((RegTensor<uint8_t> &)quant_2, (RegTensor<uint8_t> &)quant_2, (RegTensor<uint8_t> &)quant_3,
               preg_all_8bit);
            Or((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_2,
               preg_all_8bit);
            Gather((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, idx_nd2nz);

            StoreAlign(((__ubuf__ uint8_t *&)pDest) + LAST_GRP * 2048 + j * 512, (RegTensor<uint8_t> &)quant_0,
                       preg_all_8bit);
        }
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>(global_max, group_gmax, preg_all_16bit);
        return;
    }

    // Wide path (narrowM64 == false): s has row stride 128 halfs (disjoint 64KB ping-pong buffers).
    MaskReg preg_vl128 = CreateMask<uint8_t, MaskPattern::VL128>();
    MaskReg preg_vl128_not;
    MaskNot(preg_vl128_not, preg_vl128, preg_all_8bit);

    RegTensor<half> v_sink_k;
    if constexpr (hasSink) {
        RegTensor<half> v_sink;
        LoadAlign(v_sink, sinkUb);
        Muls(v_sink_k, v_sink, INV_LN2, preg_all_16bit);
        Truncate<half, RoundMode::CAST_FLOOR>(v_sink_k, v_sink_k, preg_all_16bit);
    }

    // ====================== 全局最大值初始化 ======================
    if constexpr (clear_gmax) {
        Duplicate(group_gmax, MIN_VALUE);
    } else {
        LoadAlign(group_gmax, global_max);
    }
    if constexpr (hasSink) {
        Max(group_gmax, group_gmax, v_sink_k, preg_all_16bit);
    }

    LoadAlign(idx_nd2nz, indexesUb);

    // ====================== 预计算：第一个分组的最大值 ======================
    Duplicate(curr_group_max, MIN_VALUE);
    for (uint16_t iter = 0; iter < ITER_PER_GROUP; ++iter) {
        LoadAlign(src_c0, s + (iter * S1Base * ROW_SUB_LOOP + 0 * S1Base));
        LoadAlign(src_c1, s + (iter * S1Base * ROW_SUB_LOOP + 1 * S1Base));
        LoadAlign(src_c2, s + (iter * S1Base * ROW_SUB_LOOP + 2 * S1Base));
        LoadAlign(src_c3, s + (iter * S1Base * ROW_SUB_LOOP + 3 * S1Base));

        Max(src_c0, src_c0, src_c1, preg_all_16bit);
        Max(src_c2, src_c2, src_c3, preg_all_16bit);
        Max(curr_group_max, curr_group_max, src_c0, preg_all_16bit);
        Max(curr_group_max, curr_group_max, src_c2, preg_all_16bit);
    }

    Muls(curr_group_max, curr_group_max, dScale, preg_all_16bit);
    Muls(curr_group_max, curr_group_max, INV_LN2, preg_all_16bit);
    if constexpr (clipAvoid) {
        RegTensor<T> vreg_clip_floor, vreg_clip_frac, vreg_clip_threshold;
        MaskReg preg_clip;
        Duplicate(vreg_clip_threshold, LOG2_SIX_MINUS_TWO);
        Truncate<T, RoundMode::CAST_FLOOR>(vreg_clip_floor, curr_group_max, preg_all_16bit);
        Sub(vreg_clip_frac, curr_group_max, vreg_clip_floor, preg_all_16bit);
        Compare<T, CMPMODE::GT>(preg_clip, vreg_clip_frac, vreg_clip_threshold, preg_all_16bit);
        Adds(vreg_inc, vreg_clip_floor, ONE_VALUE, preg_all_16bit);
        Select(curr_group_max, vreg_inc, vreg_clip_floor, preg_clip);
    } else {
        Truncate<T, RoundMode::CAST_FLOOR>(curr_group_max, curr_group_max, preg_all_16bit);
    }
    if constexpr (hasSink) {
        Max(curr_group_max, curr_group_max, v_sink_k, preg_all_16bit);
    }
    Max(group_gmax, group_gmax, curr_group_max, preg_all_16bit);
    if constexpr (pScaleAdapt) {
        Sub(vreg_rel, curr_group_max, group_gmax, preg_all_16bit);
        Compare<T, CMPMODE::LE>(preg_underflow, vreg_rel, vreg_threshold, preg_all_16bit);
        Adds(vreg_inc, curr_group_max, ONE_VALUE, preg_all_16bit);
        Select(curr_group_max, vreg_inc, curr_group_max, preg_underflow);
    }
    Adds(vreg_min_exp, group_gmax, pScaleMinExpOffset, preg_all_16bit);
    Max(curr_group_max, curr_group_max, vreg_min_exp, preg_all_16bit);
    StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>(local_group_max, curr_group_max, preg_all_16bit);
    Adds(curr_group_max, curr_group_max, NEG_TWO_VALE, preg_all_16bit);
    Muls(curr_group_max, curr_group_max, LN2, preg_all_16bit);

    // Loop A: Groups 0 .. LAST_GRP-1 (100% branchless, unconditional next-group prefetch).
    for (uint16_t i = 0; i < LAST_GRP; i++) {
        Duplicate(next_group_max, MIN_VALUE);

        // ========== 第一个内循环：处理偶数子块 j = 0,2,4,6 ==========
        for (uint16_t j = 0; j < ITER_PER_GROUP; j += 2) {
            uint16_t rowOffset_next = (i + 1) * ROWS_PER_GROUP + j * ROW_SUB_LOOP;
            LoadAlign(src_n0, s + (rowOffset_next * S1Base + 0 * S1Base));
            LoadAlign(src_n1, s + (rowOffset_next * S1Base + 1 * S1Base));
            LoadAlign(src_n2, s + (rowOffset_next * S1Base + 2 * S1Base));
            LoadAlign(src_n3, s + (rowOffset_next * S1Base + 3 * S1Base));
            Max(src_n0, src_n0, src_n1, preg_all_16bit);
            Max(src_n2, src_n2, src_n3, preg_all_16bit);
            Max(next_group_max, next_group_max, src_n0, preg_all_16bit);
            Max(next_group_max, next_group_max, src_n2, preg_all_16bit);

            uint16_t rowOffset_cur = i * ROWS_PER_GROUP + j * ROW_SUB_LOOP;
            LoadAlign(src_c0, s + (rowOffset_cur * S1Base + 0 * S1Base));
            LoadAlign(src_c1, s + (rowOffset_cur * S1Base + 1 * S1Base));
            LoadAlign(src_c2, s + (rowOffset_cur * S1Base + 2 * S1Base));
            LoadAlign(src_c3, s + (rowOffset_cur * S1Base + 3 * S1Base));

            Muls(src_c0, src_c0, dScale, preg_all_16bit);
            Muls(src_c1, src_c1, dScale, preg_all_16bit);
            Muls(src_c2, src_c2, dScale, preg_all_16bit);
            Muls(src_c3, src_c3, dScale, preg_all_16bit);

            Sub(src_c0, src_c0, curr_group_max, preg_all_16bit);
            Sub(src_c1, src_c1, curr_group_max, preg_all_16bit);
            Sub(src_c2, src_c2, curr_group_max, preg_all_16bit);
            Sub(src_c3, src_c3, curr_group_max, preg_all_16bit);

            Exp(src_c0, src_c0, preg_all_16bit);
            Exp(src_c1, src_c1, preg_all_16bit);
            Exp(src_c2, src_c2, preg_all_16bit);
            Exp(src_c3, src_c3, preg_all_16bit);

            Cast<bfloat16_t, T, castTraitZero>(src_bf16_0, src_c0, preg_all_16bit);
            Cast<bfloat16_t, T, castTraitZero>(src_bf16_1, src_c1, preg_all_16bit);
            Cast<bfloat16_t, T, castTraitZero>(src_bf16_2, src_c2, preg_all_16bit);
            Cast<bfloat16_t, T, castTraitZero>(src_bf16_3, src_c3, preg_all_16bit);

            Cast<float4_e2m1x2_t, bfloat16_t, castTraitZero>(quant_0, src_bf16_0, preg_all_16bit);
            Cast<float4_e2m1x2_t, bfloat16_t, castTraitOne>(quant_1, src_bf16_1, preg_all_16bit);
            Cast<float4_e2m1x2_t, bfloat16_t, castTraitTwo>(quant_2, src_bf16_2, preg_all_16bit);
            Cast<float4_e2m1x2_t, bfloat16_t, castTraitThree>(quant_3, src_bf16_3, preg_all_16bit);

            Or((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_1,
               preg_all_8bit);
            Or((RegTensor<uint8_t> &)quant_2, (RegTensor<uint8_t> &)quant_2, (RegTensor<uint8_t> &)quant_3,
               preg_all_8bit);
            Or((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_2,
               preg_all_8bit);
            Gather((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, idx_nd2nz);

            StoreAlign(((__ubuf__ uint8_t *&)pDest) + i * 2048 + j * 256, (RegTensor<uint8_t> &)quant_0,
                       preg_vl128);
            StoreAlign(((__ubuf__ uint8_t *&)pDest) + i * 2048 + j * 256 + 16256, (RegTensor<uint8_t> &)quant_0,
                       preg_vl128_not);
        }

        // ========== 第二个内循环：处理奇数子块 j+1 = 1,3,5,7 ==========
        for (uint16_t j = 0; j < ITER_PER_GROUP; j += 2) {
            uint16_t rowOffset_next = (i + 1) * ROWS_PER_GROUP + (j + 1) * ROW_SUB_LOOP;
            LoadAlign(src_n0, s + (rowOffset_next * S1Base + 0 * S1Base));
            LoadAlign(src_n1, s + (rowOffset_next * S1Base + 1 * S1Base));
            LoadAlign(src_n2, s + (rowOffset_next * S1Base + 2 * S1Base));
            LoadAlign(src_n3, s + (rowOffset_next * S1Base + 3 * S1Base));

            Max(src_n0, src_n0, src_n1, preg_all_16bit);
            Max(src_n2, src_n2, src_n3, preg_all_16bit);
            Max(next_group_max, next_group_max, src_n0, preg_all_16bit);
            Max(next_group_max, next_group_max, src_n2, preg_all_16bit);

            uint16_t rowOffset_cur = i * ROWS_PER_GROUP + (j + 1) * ROW_SUB_LOOP;
            LoadAlign(src_c0, s + (rowOffset_cur * S1Base + 0 * S1Base));
            LoadAlign(src_c1, s + (rowOffset_cur * S1Base + 1 * S1Base));
            LoadAlign(src_c2, s + (rowOffset_cur * S1Base + 2 * S1Base));
            LoadAlign(src_c3, s + (rowOffset_cur * S1Base + 3 * S1Base));

            Muls(src_c0, src_c0, dScale, preg_all_16bit);
            Muls(src_c1, src_c1, dScale, preg_all_16bit);
            Muls(src_c2, src_c2, dScale, preg_all_16bit);
            Muls(src_c3, src_c3, dScale, preg_all_16bit);

            Sub(src_c0, src_c0, curr_group_max, preg_all_16bit);
            Sub(src_c1, src_c1, curr_group_max, preg_all_16bit);
            Sub(src_c2, src_c2, curr_group_max, preg_all_16bit);
            Sub(src_c3, src_c3, curr_group_max, preg_all_16bit);

            Exp(src_c0, src_c0, preg_all_16bit);
            Exp(src_c1, src_c1, preg_all_16bit);
            Exp(src_c2, src_c2, preg_all_16bit);
            Exp(src_c3, src_c3, preg_all_16bit);

            Cast<bfloat16_t, T, castTraitZero>(src_bf16_0, src_c0, preg_all_16bit);
            Cast<bfloat16_t, T, castTraitZero>(src_bf16_1, src_c1, preg_all_16bit);
            Cast<bfloat16_t, T, castTraitZero>(src_bf16_2, src_c2, preg_all_16bit);
            Cast<bfloat16_t, T, castTraitZero>(src_bf16_3, src_c3, preg_all_16bit);

            Cast<float4_e2m1x2_t, bfloat16_t, castTraitZero>(quant_0, src_bf16_0, preg_all_16bit);
            Cast<float4_e2m1x2_t, bfloat16_t, castTraitOne>(quant_1, src_bf16_1, preg_all_16bit);
            Cast<float4_e2m1x2_t, bfloat16_t, castTraitTwo>(quant_2, src_bf16_2, preg_all_16bit);
            Cast<float4_e2m1x2_t, bfloat16_t, castTraitThree>(quant_3, src_bf16_3, preg_all_16bit);

            Or((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_1,
               preg_all_8bit);
            Or((RegTensor<uint8_t> &)quant_2, (RegTensor<uint8_t> &)quant_2, (RegTensor<uint8_t> &)quant_3,
               preg_all_8bit);
            Or((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_2,
               preg_all_8bit);
            Gather((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, idx_nd2nz);

            StoreAlign(((__ubuf__ uint8_t *&)pDest) + i * 2048 + j * 256 + 128, (RegTensor<uint8_t> &)quant_0,
                       preg_vl128);
            StoreAlign(((__ubuf__ uint8_t *&)pDest) + i * 2048 + j * 256 + 16384, (RegTensor<uint8_t> &)quant_0,
                       preg_vl128_not);
        }

        Muls(next_group_max, next_group_max, dScale, preg_all_16bit);
        Muls(next_group_max, next_group_max, INV_LN2, preg_all_16bit);
        if constexpr (clipAvoid) {
            RegTensor<T> vreg_clip_floor, vreg_clip_frac, vreg_clip_threshold;
            MaskReg preg_clip;
            Duplicate(vreg_clip_threshold, LOG2_SIX_MINUS_TWO);
            Truncate<T, RoundMode::CAST_FLOOR>(vreg_clip_floor, next_group_max, preg_all_16bit);
            Sub(vreg_clip_frac, next_group_max, vreg_clip_floor, preg_all_16bit);
            Compare<T, CMPMODE::GT>(preg_clip, vreg_clip_frac, vreg_clip_threshold, preg_all_16bit);
            Adds(vreg_inc, vreg_clip_floor, ONE_VALUE, preg_all_16bit);
            Select(next_group_max, vreg_inc, vreg_clip_floor, preg_clip);
        } else {
            Truncate<T, RoundMode::CAST_FLOOR>(next_group_max, next_group_max, preg_all_16bit);
        }
        if constexpr (hasSink) {
            Max(next_group_max, next_group_max, v_sink_k, preg_all_16bit);
        }
        Max(group_gmax, group_gmax, next_group_max, preg_all_16bit);
        if constexpr (pScaleAdapt) {
            Sub(vreg_rel, next_group_max, group_gmax, preg_all_16bit);
            Compare<T, CMPMODE::LE>(preg_underflow, vreg_rel, vreg_threshold, preg_all_16bit);
            Adds(vreg_inc, next_group_max, ONE_VALUE, preg_all_16bit);
            Select(next_group_max, vreg_inc, next_group_max, preg_underflow);
        }
        Adds(vreg_min_exp, group_gmax, pScaleMinExpOffset, preg_all_16bit);
        Max(next_group_max, next_group_max, vreg_min_exp, preg_all_16bit);

        StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>(local_group_max + ((i + 1) * S1Base), next_group_max,
                                                     preg_all_16bit);
        Adds(next_group_max, next_group_max, NEG_TWO_VALE, preg_all_16bit);
        Muls(curr_group_max, next_group_max, LN2, preg_all_16bit);
    }

    // Peeled Group B: LAST_GRP (100% branchless, no next-group loads).
    for (uint16_t j = 0; j < ITER_PER_GROUP; j += 2) {
        uint16_t rowOffset_cur = LAST_GRP * ROWS_PER_GROUP + j * ROW_SUB_LOOP;
        LoadAlign(src_c0, s + (rowOffset_cur * S1Base + 0 * S1Base));
        LoadAlign(src_c1, s + (rowOffset_cur * S1Base + 1 * S1Base));
        LoadAlign(src_c2, s + (rowOffset_cur * S1Base + 2 * S1Base));
        LoadAlign(src_c3, s + (rowOffset_cur * S1Base + 3 * S1Base));

        Muls(src_c0, src_c0, dScale, preg_all_16bit);
        Muls(src_c1, src_c1, dScale, preg_all_16bit);
        Muls(src_c2, src_c2, dScale, preg_all_16bit);
        Muls(src_c3, src_c3, dScale, preg_all_16bit);

        Sub(src_c0, src_c0, curr_group_max, preg_all_16bit);
        Sub(src_c1, src_c1, curr_group_max, preg_all_16bit);
        Sub(src_c2, src_c2, curr_group_max, preg_all_16bit);
        Sub(src_c3, src_c3, curr_group_max, preg_all_16bit);

        Exp(src_c0, src_c0, preg_all_16bit);
        Exp(src_c1, src_c1, preg_all_16bit);
        Exp(src_c2, src_c2, preg_all_16bit);
        Exp(src_c3, src_c3, preg_all_16bit);

        Cast<bfloat16_t, T, castTraitZero>(src_bf16_0, src_c0, preg_all_16bit);
        Cast<bfloat16_t, T, castTraitZero>(src_bf16_1, src_c1, preg_all_16bit);
        Cast<bfloat16_t, T, castTraitZero>(src_bf16_2, src_c2, preg_all_16bit);
        Cast<bfloat16_t, T, castTraitZero>(src_bf16_3, src_c3, preg_all_16bit);

        Cast<float4_e2m1x2_t, bfloat16_t, castTraitZero>(quant_0, src_bf16_0, preg_all_16bit);
        Cast<float4_e2m1x2_t, bfloat16_t, castTraitOne>(quant_1, src_bf16_1, preg_all_16bit);
        Cast<float4_e2m1x2_t, bfloat16_t, castTraitTwo>(quant_2, src_bf16_2, preg_all_16bit);
        Cast<float4_e2m1x2_t, bfloat16_t, castTraitThree>(quant_3, src_bf16_3, preg_all_16bit);

        Or((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_1,
           preg_all_8bit);
        Or((RegTensor<uint8_t> &)quant_2, (RegTensor<uint8_t> &)quant_2, (RegTensor<uint8_t> &)quant_3,
           preg_all_8bit);
        Or((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_2,
           preg_all_8bit);
        Gather((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, idx_nd2nz);

        StoreAlign(((__ubuf__ uint8_t *&)pDest) + LAST_GRP * 2048 + j * 256, (RegTensor<uint8_t> &)quant_0,
                   preg_vl128);
        StoreAlign(((__ubuf__ uint8_t *&)pDest) + LAST_GRP * 2048 + j * 256 + 16256, (RegTensor<uint8_t> &)quant_0,
                   preg_vl128_not);
    }

    for (uint16_t j = 0; j < ITER_PER_GROUP; j += 2) {
        uint16_t rowOffset_cur = LAST_GRP * ROWS_PER_GROUP + (j + 1) * ROW_SUB_LOOP;
        LoadAlign(src_c0, s + (rowOffset_cur * S1Base + 0 * S1Base));
        LoadAlign(src_c1, s + (rowOffset_cur * S1Base + 1 * S1Base));
        LoadAlign(src_c2, s + (rowOffset_cur * S1Base + 2 * S1Base));
        LoadAlign(src_c3, s + (rowOffset_cur * S1Base + 3 * S1Base));

        Muls(src_c0, src_c0, dScale, preg_all_16bit);
        Muls(src_c1, src_c1, dScale, preg_all_16bit);
        Muls(src_c2, src_c2, dScale, preg_all_16bit);
        Muls(src_c3, src_c3, dScale, preg_all_16bit);

        Sub(src_c0, src_c0, curr_group_max, preg_all_16bit);
        Sub(src_c1, src_c1, curr_group_max, preg_all_16bit);
        Sub(src_c2, src_c2, curr_group_max, preg_all_16bit);
        Sub(src_c3, src_c3, curr_group_max, preg_all_16bit);

        Exp(src_c0, src_c0, preg_all_16bit);
        Exp(src_c1, src_c1, preg_all_16bit);
        Exp(src_c2, src_c2, preg_all_16bit);
        Exp(src_c3, src_c3, preg_all_16bit);

        Cast<bfloat16_t, T, castTraitZero>(src_bf16_0, src_c0, preg_all_16bit);
        Cast<bfloat16_t, T, castTraitZero>(src_bf16_1, src_c1, preg_all_16bit);
        Cast<bfloat16_t, T, castTraitZero>(src_bf16_2, src_c2, preg_all_16bit);
        Cast<bfloat16_t, T, castTraitZero>(src_bf16_3, src_c3, preg_all_16bit);

        Cast<float4_e2m1x2_t, bfloat16_t, castTraitZero>(quant_0, src_bf16_0, preg_all_16bit);
        Cast<float4_e2m1x2_t, bfloat16_t, castTraitOne>(quant_1, src_bf16_1, preg_all_16bit);
        Cast<float4_e2m1x2_t, bfloat16_t, castTraitTwo>(quant_2, src_bf16_2, preg_all_16bit);
        Cast<float4_e2m1x2_t, bfloat16_t, castTraitThree>(quant_3, src_bf16_3, preg_all_16bit);

        Or((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_1,
           preg_all_8bit);
        Or((RegTensor<uint8_t> &)quant_2, (RegTensor<uint8_t> &)quant_2, (RegTensor<uint8_t> &)quant_3,
           preg_all_8bit);
        Or((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_2,
           preg_all_8bit);
        Gather((RegTensor<uint8_t> &)quant_0, (RegTensor<uint8_t> &)quant_0, idx_nd2nz);

        StoreAlign(((__ubuf__ uint8_t *&)pDest) + LAST_GRP * 2048 + j * 256 + 128, (RegTensor<uint8_t> &)quant_0,
                   preg_vl128);
        StoreAlign(((__ubuf__ uint8_t *&)pDest) + LAST_GRP * 2048 + j * 256 + 16384, (RegTensor<uint8_t> &)quant_0,
                   preg_vl128_not);
    }
    StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>(global_max, group_gmax, preg_all_16bit);
}

template <bool clear_gmax, typename T, typename T2, bool hasAtten = false, bool hasSink = false,
          uint16_t S2Base = 256, uint16_t S1Base = 128, bool pScaleAdapt = false, bool narrowM64 = false,
          bool clipAvoid = false>
__aicore__ inline void softmaxWithGroupMaxQs128Kvs256CallVF(const LocalTensor<T2> &dstTensor,
                                                            const LocalTensor<T> &srcTensor,
                                                            const LocalTensor<T> &local_group_max,
                                                            const LocalTensor<T> &global_max,
                                                            const LocalTensor<uint8_t> &indexesBuf, const T scale,
                                                            const T pScaleThreshold = MIN_VALUE,
                                                                const T pScaleMinExpOffset = MIN_VALUE, const LocalTensor<half> &sinkTensor = LocalTensor<half>())
{
    __ubuf__ T2 *pDest = (__ubuf__ T2 *)dstTensor.GetPhyAddr();
    __ubuf__ T *input_x_local_UB = (__ubuf__ T *)srcTensor.GetPhyAddr();
    __ubuf__ T *localGroupMax = (__ubuf__ T *)local_group_max.GetPhyAddr();
    __ubuf__ T *globalMax = (__ubuf__ T *)global_max.GetPhyAddr();
    __ubuf__ uint8_t *indexesUb = (__ubuf__ uint8_t *)indexesBuf.GetPhyAddr();
    const T effMinExpOffset = (pScaleMinExpOffset < static_cast<T>(-1000.0f))
                                  ? static_cast<T>(NEG_124_VALUE)
                                  : pScaleMinExpOffset;

    __ubuf__ half *sinkUb = nullptr;
    if constexpr (hasSink) {
        sinkUb = (__ubuf__ half *)sinkTensor.GetPhyAddr();
    }
    softmax_with_group_max_qs128_kvs256_vf<clear_gmax, T, T2, hasAtten, hasSink, S2Base, S1Base, pScaleAdapt,
                                           narrowM64, clipAvoid>(
        pDest, input_x_local_UB, localGroupMax, globalMax, indexesUb, scale, pScaleThreshold,
        effMinExpOffset, sinkUb);
}

} // namespace Mxfp4Api
#endif // VF_SOFTMAX_DN_CAST_NZ_MXFP4_QS128_KVS256_H_
