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
 * \file quant_flash_atten_block_cube_dn.h
 * \brief
 */
#ifndef QUANT_FLASH_ATTN_BLOCK_CUBE_DN_H_
#define QUANT_FLASH_ATTN_BLOCK_CUBE_DN_H_

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_vec_intf.h"
#include "kernel_cube_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "quant_flash_attn_template_tiling_key.h"
#include "quant_flash_attn_common_def.h"
#include "../common/memcopy/copy_gm_to_l1.h"

using namespace AscendC;
using namespace AscendC::Impl::Detail;

namespace QFA_KERNEL {

template <QFA_LAYOUT LAYOUT_Q>
__aicore__ inline constexpr GmFormat GetQueryGmFormat()
{
    static_assert((LAYOUT_Q == QFA_LAYOUT::BSND) || (LAYOUT_Q == QFA_LAYOUT::BNSD) || (LAYOUT_Q == QFA_LAYOUT::TND),
                  "Get Query GmFormat fail, LAYOUT_Q is incorrect");
    if constexpr (LAYOUT_Q == QFA_LAYOUT::BSND) {
        return GmFormat::BSNGD;
    } else if constexpr (LAYOUT_Q == QFA_LAYOUT::BNSD) {
        return GmFormat::BNGSD;
    } else if constexpr (LAYOUT_Q == QFA_LAYOUT::TND) {
        return GmFormat::TNGD;
    }
}

template <QFA_LAYOUT LAYOUT_KV, bool PAGE_ATTENTION>
__aicore__ inline constexpr GmFormat GetKVGmFormat()
{
    if constexpr (PAGE_ATTENTION) {
        static_assert((LAYOUT_KV == QFA_LAYOUT::BSND) || (LAYOUT_KV == QFA_LAYOUT::BNSD) ||
                          (LAYOUT_KV == QFA_LAYOUT::NZ),
                      "Get Key or Value GmFormat fail, LAYOUT_KV is incorrect when PageAttention");
        if constexpr (LAYOUT_KV == QFA_LAYOUT::BSND) {
            return GmFormat::PA_BnBsND;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::BNSD) {
            return GmFormat::PA_BnNBsD;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::NZ) {
            return GmFormat::PA_NZ;
        }
    } else {
        static_assert(
            (LAYOUT_KV == QFA_LAYOUT::BSND) || (LAYOUT_KV == QFA_LAYOUT::BNSD) || (LAYOUT_KV == QFA_LAYOUT::TND),
            "Get Key or Value GmFormat fail, LAYOUT_KV is incorrect when KV Continuous");
        if constexpr (LAYOUT_KV == QFA_LAYOUT::BSND) {
            return GmFormat::BSND;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::BNSD) {
            return GmFormat::BNSD;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::TND) {
            return GmFormat::TND;
        }
    }
}

template <QFA_LAYOUT LAYOUT_Q>
__aicore__ inline constexpr GmFormat GetQueryScaleGmFormat()
{
    if constexpr (LAYOUT_Q == QFA_LAYOUT::BNSD) {
        return GmFormat::BNGSD2;
    } else if constexpr (LAYOUT_Q == QFA_LAYOUT::BSND) {
        return GmFormat::BSNGD;
    } else if constexpr (LAYOUT_Q == QFA_LAYOUT::TND) {
        // DN kernel: TND q_descale is [T, N_q, D/64, 2] (T-major, G inner per N2).
        return GmFormat::TNGD;
    }
}

template <QFA_LAYOUT LAYOUT_KV, bool PAGE_ATTENTION>
__aicore__ inline constexpr GmFormat GetKeyScaleGmFormat()
{
    if constexpr (PAGE_ATTENTION) {
        static_assert((LAYOUT_KV == QFA_LAYOUT::BSND) || (LAYOUT_KV == QFA_LAYOUT::BNSD) ||
                          (LAYOUT_KV == QFA_LAYOUT::NZ),
                      "Get Key DeScale GmFormat fail, LAYOUT_KV is incorrect when PageAttention");
        if constexpr (LAYOUT_KV == QFA_LAYOUT::BSND) {
            return GmFormat::PA_BnBsND;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::BNSD) {
            return GmFormat::PA_BnNBsD;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::NZ) {
            return GmFormat::PA_NZ_K_SCALE;
        }
    } else {
        static_assert(
            (LAYOUT_KV == QFA_LAYOUT::BSND) || (LAYOUT_KV == QFA_LAYOUT::BNSD) || (LAYOUT_KV == QFA_LAYOUT::TND),
            "Get Key DeScale GmFormat fail, LAYOUT_KV is incorrect when KV Continuous");
        if constexpr (LAYOUT_KV == QFA_LAYOUT::BSND) {
            return GmFormat::BSND;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::BNSD) {
            return GmFormat::BNSD;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::TND) {
            return GmFormat::TND;
        }
    }
}

template <QFA_LAYOUT LAYOUT_KV, bool PAGE_ATTENTION>
__aicore__ inline constexpr GmFormat GetValueScaleGmFormat()
{
    if constexpr (PAGE_ATTENTION) {
        static_assert((LAYOUT_KV == QFA_LAYOUT::BSND) || (LAYOUT_KV == QFA_LAYOUT::BNSD) ||
                          (LAYOUT_KV == QFA_LAYOUT::NZ),
                      "Get Key DeScale GmFormat fail, LAYOUT_KV is incorrect when PageAttention");
        if constexpr (LAYOUT_KV == QFA_LAYOUT::BSND) {
            return GmFormat::PA_BnBsND;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::BNSD) {
            return GmFormat::PA_BnNBsD;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::NZ) {
            return GmFormat::PA_NZ;
        }
    } else {
        static_assert(
            (LAYOUT_KV == QFA_LAYOUT::BSND) || (LAYOUT_KV == QFA_LAYOUT::BNSD) || (LAYOUT_KV == QFA_LAYOUT::TND),
            "Get Key DeScale GmFormat fail, LAYOUT_KV is incorrect when KV Continuous");
        if constexpr (LAYOUT_KV == QFA_LAYOUT::BSND) {
            return GmFormat::BSND;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::BNSD) {
            return GmFormat::BNSD;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::TND) {
            return GmFormat::TND2;
        }
    }
}

template <QFA_LAYOUT LAYOUT>
__aicore__ inline constexpr bool IS_TND()
{
    return (LAYOUT == QFA_LAYOUT::TND);
}

template <typename T>
__aicore__ inline constexpr uint32_t GetBlockElemCnt()
{
    if constexpr (IS_4_BIT_WIDTH<T>()) {
        return AttentionCommon::BYTE_BLOCK * 2;
    } else {
        return AttentionCommon::BYTE_BLOCK / sizeof(T);
    }
}

template <typename QFAT>
class QuantFlashAttnBlockCubeDn {
public:
    using QUANT_T = typename QFAT::quantType;
    using SCALE_T = typename QFAT::scaleType;
    using OUT_T = typename QFAT::outputType;
    using SEQLEN_T = uint32_t;
    static constexpr bool SOFTMAX_DN = true;
    static constexpr bool PAGE_ATTENTION = QFAT::pageAttention;
    static constexpr bool HAS_MASK = QFAT::hasMask;
    static constexpr QFA_LAYOUT LAYOUT_Q = QFAT::qLayout;
    static constexpr QFA_LAYOUT LAYOUT_KV = QFAT::kvLayout;

    static constexpr uint32_t mBaseSize = 128;
    static constexpr uint32_t s2BaseSize = 256;
    static constexpr uint32_t dBaseSize = 128;
    static constexpr uint32_t dVBaseSize = 128;

    static constexpr GmFormat Q_FORMAT = GetQueryGmFormat<LAYOUT_Q>();
    static constexpr GmFormat KV_FORMAT = GetKVGmFormat<LAYOUT_KV, PAGE_ATTENTION>();
    static constexpr GmFormat Q_SCALE_FORMAT = GetQueryScaleGmFormat<LAYOUT_Q>();
    static constexpr GmFormat K_SCALE_FORMAT = GetKeyScaleGmFormat<LAYOUT_KV, PAGE_ATTENTION>();
    static constexpr GmFormat V_SCALE_FORMAT = GetValueScaleGmFormat<LAYOUT_KV, PAGE_ATTENTION>();

private:
    static constexpr AscendC::FixpipeConfig CFG_ROW_MAJOR_UB = {AscendC::CO2Layout::ROW_MAJOR, true};
    static constexpr uint32_t MXFP_GROUP_SIZE = 32U;
    static constexpr uint32_t QK_L0_S2_SPLIT_SIZE = 128;
    static constexpr bool Q_IS_TND = IS_TND<LAYOUT_Q>();
    static constexpr bool KV_IS_TND = IS_TND<LAYOUT_KV>();
    using COMPUTE_T = float;
    using DATA_T = uint8_t;
    static constexpr uint8_t VEC0 = 0;
    static constexpr uint8_t VEC1 = 1;

    const ConstInfo &constInfo;
    const SeqLensTool<LAYOUT_Q, SEQLEN_T> &qSeqLensTool;
    const SeqLensTool<LAYOUT_KV, SEQLEN_T> &kvSeqLensTool;

    GlobalTensor<int32_t> blockTableGm;
    FaGmTensor<DATA_T, Q_FORMAT, SEQLEN_T, Q_IS_TND> queryGm;
    FaGmTensor<DATA_T, Q_FORMAT, SEQLEN_T, Q_IS_TND> queryResidualGm;
    FaGmTensor<DATA_T, KV_FORMAT, SEQLEN_T, KV_IS_TND> keyGm;
    FaGmTensor<DATA_T, KV_FORMAT, SEQLEN_T, KV_IS_TND> valueGm;
    FaGmTensor<SCALE_T, Q_SCALE_FORMAT, SEQLEN_T, Q_IS_TND> queryScaleGm;
    FaGmTensor<SCALE_T, Q_SCALE_FORMAT, SEQLEN_T, Q_IS_TND> queryResidualScaleGm;
    FaGmTensor<SCALE_T, K_SCALE_FORMAT, SEQLEN_T, KV_IS_TND> keyScaleGm;
    FaGmTensor<SCALE_T, V_SCALE_FORMAT, SEQLEN_T, KV_IS_TND> valueScaleGm;

    CopyQueryGmToL1<DATA_T, Q_FORMAT> copyQueryGmToL1;
    CopyQueryGmToL1<DATA_T, Q_FORMAT> copyQueryResidualGmToL1;
    CopyKvGmToL1<DATA_T, KV_FORMAT> copyKvGmToL1;
    CopyQueryScaleGmToL1<SCALE_T, Q_SCALE_FORMAT> copyQueryScaleGmToL1;
    CopyQueryScaleGmToL1<SCALE_T, Q_SCALE_FORMAT> copyQueryResidualScaleGmToL1;
    __gm__ uint8_t *qScaleWs = nullptr;
    CopyKeyScaleGmToL1<SCALE_T, K_SCALE_FORMAT> copyKeyScaleGmToL1;
    CopyValueScaleGmToL1<SCALE_T, V_SCALE_FORMAT> copyValueScaleGmToL1;

    // =================================L1 Buffer=================================
    static constexpr uint32_t L1_Q_SIZE = 128 * 128 / 2;                               // 8K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t L1_Q_DESCALE_SIZE = 128 * (128 / 32) * sizeof(SCALE_T);  // 0.5K
    static constexpr uint32_t L1_KV_SIZE = 512 * 128 / 2;                              // 32K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t L1_KV_DESCALE_SIZE = 512 * (128 / 32) * sizeof(SCALE_T); // 2K
    static constexpr uint32_t L1_P_SIZE = 128 * 256 / 2;                               // 16K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t L1_P_DESCALE_SIZE = 128 * 2 * (256 / 64 + 1) * sizeof(SCALE_T); // 1.25K
    static constexpr uint32_t L1_Q_BUFCNT = 2;
    static constexpr uint32_t L1_KV_BUFCNT = 4;
    // Q scale workspace: 每 AIC 3 个 512B 槽位（qBufId 0/1 + residual），用于跨 head tile 的 gather
    static constexpr uint32_t QSCALE_WS_SLOT_SIZE = 512;
    static constexpr uint32_t QSCALE_WS_PER_CORE = 3 * QSCALE_WS_SLOT_SIZE;
    static constexpr uint32_t L1_P_BUFCNT = 20;

    static constexpr uint32_t L1_SINGLE_GLOBAL_MAX_SIZE = 128;

    // 静态
    LocalTensor<DATA_T> pL1Tensor;
    LocalTensor<SCALE_T> pDescaleL1Tensor;
    LocalTensor<DATA_T> qL1Tensor;
    LocalTensor<SCALE_T> qDescaleL1Tensor;
    LocalTensor<DATA_T> qResL1Tensor;
    LocalTensor<SCALE_T> qResDescaleL1Tensor;
    LocalTensor<DATA_T> kvL1Tensor;
    LocalTensor<SCALE_T> kvDescaleL1Tensor;
    LocalTensor<half> localGlobalMaxL1;

    // =================================L0 Buffer=================================
    static constexpr uint32_t QK_L0A_SIZE = 128 * 128 / 2;                 // 8K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t QK_L0B_SIZE = 128 * 128 / 2;                 // 8K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t QK_L0C_SIZE = 128 * 128 * sizeof(COMPUTE_T); // 64K
    static constexpr uint32_t QK_L0AB_BUFCNT = 2;
    static constexpr uint32_t QK_L0C_BUFCNT = 2;
    static constexpr uint32_t PV_L0A_SIZE = 256 * (128 + 16) / 2;                 // 18K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t PV_L0B_SIZE = 256 * (128 + 16) / 2;                 // 18K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t PV_L0C_SIZE = (128 + 16) * 128 * sizeof(COMPUTE_T); // 72K
    static constexpr uint32_t V_SCALE_L0A_SIZE = (256 / 64) * ((128 + 16) / 16) * 32;
    static constexpr uint32_t PV_L0AB_BUFCNT = 2;
    static constexpr uint32_t PV_L0C_BUFCNT = 1;

    // 静态
    // L0A
    LocalTensor<DATA_T> qkL0ATensor;
    LocalTensor<DATA_T> pvL0ATensor;

    // L0B
    LocalTensor<DATA_T> qkL0BTensor;
    LocalTensor<DATA_T> pvL0BTensor;

    // L0C
    LocalTensor<float> qkL0CTensor;
    LocalTensor<float> pvL0CTensor;

    // UB
    LocalTensor<half> mm1ResUB;
    LocalTensor<float> mm2ResUB;
    LocalTensor<half> peerGlobalMaxUB;

    // =================================Event&Buffer ID===========================
    // mte2 <> mte1 EventID
    static constexpr uint32_t Q_RES_EVENT = EVENT_ID1;
    static constexpr uint32_t Q_EVENT0 = EVENT_ID2;
    static constexpr uint32_t Q_EVENT1 = EVENT_ID3;
    uint32_t qBufId = 0;
    static constexpr uint32_t KV_EVENT0 = EVENT_ID4;
    static constexpr uint32_t KV_EVENT1 = EVENT_ID5;
    static constexpr uint32_t KV_EVENT2 = EVENT_ID6;
    static constexpr uint32_t KV_EVENT3 = EVENT_ID7;
    uint32_t kvBufId = 0;

    // mte1 <> mmad EventID
    static constexpr uint32_t QK_L0AB_EVENT0 = EVENT_ID2;
    static constexpr uint32_t QK_L0AB_EVENT1 = EVENT_ID3;
    static constexpr uint32_t PV_L0AB_EVENT0 = EVENT_ID4;
    static constexpr uint32_t PV_L0AB_EVENT1 = EVENT_ID5;
    uint32_t qkL0abBufId = 0;
    uint32_t pvL0abBufId = 0;
    // mmad <> fixpipe EventID
    static constexpr uint32_t QK_L0C_EVENT0 = EVENT_ID2;
    static constexpr uint32_t QK_L0C_EVENT1 = EVENT_ID3;
    static constexpr uint32_t PV_L0C_EVENT0 = EVENT_ID4;
    uint32_t qkL0cBufId = 0;
    uint32_t pvL0cBufId = 0;

    static constexpr uint32_t QUANT_BLOCK_ELEM_SHIFT = (GetBlockElemCnt<QUANT_T>() == 64U) ? 6U : 5U;
    uint32_t headDimInt8 = 0;
    uint32_t qL0bLoadedMloop_[2] = {0xFFFFFFFFU, 0xFFFFFFFFU};
    uint32_t pvL0aDirtyMask_ = 0U;
    uint32_t paBsFull_ = 0U;
    uint32_t paBsShift_ = 0U;
    uint32_t paBsMask_ = 0U;
    uint32_t paVsBsFull_ = 0U;
    uint8_t paIsPow2Bs_ = 0U;
    uint64_t paKStrideBn_ = 0ULL;
    uint64_t paKStrideBs_ = 0ULL;
    uint64_t paKsStrideBn_ = 0ULL;
    uint64_t paKsStrideBs1_ = 0ULL;
    uint64_t paVStrideBn_ = 0ULL;
    uint64_t paVStrideBs_ = 0ULL;
    uint64_t paVsStrideBn_ = 0ULL;
    uint64_t paVsStrideBs_ = 0ULL;
    uint32_t lastPaBIdx_ = 0xFFFFFFFFU;
    uint32_t lastPaBlkInBatch_ = 0xFFFFFFFFU;
    int32_t lastPaBlockIdx_ = -1;

public:
    __aicore__ inline QuantFlashAttnBlockCubeDn(ConstInfo &constInfo, SeqLensTool<LAYOUT_Q, SEQLEN_T> &qSeqLensTool,
                                                SeqLensTool<LAYOUT_KV, SEQLEN_T> &kvSeqLensTool)
        : constInfo(constInfo),
          qSeqLensTool(qSeqLensTool),
          kvSeqLensTool(kvSeqLensTool){};

    __aicore__ inline void InitInput(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                                     __gm__ uint8_t *dequantScaleQuery, __gm__ uint8_t *dequantScaleKey,
                                     __gm__ uint8_t *dequantScaleValue, __gm__ uint8_t *blockTable,
                                     __gm__ uint8_t *queryResidual = nullptr,
                                     __gm__ uint8_t *queryResidualDescale = nullptr)
    {
        if constexpr (PAGE_ATTENTION) {
            blockTableGm.SetGlobalBuffer((__gm__ int32_t *)blockTable);
        }

        headDimInt8 = ((constInfo.dSize >> QUANT_BLOCK_ELEM_SHIFT)) * GetBlockElemCnt<DATA_T>();
        InitQBuffer(constInfo.bSize, constInfo.n2Size, constInfo.gSize, constInfo.s1Size, headDimInt8, qSeqLensTool,
                    queryGm, query);
        if (constInfo.enableDualResidualQ && queryResidual != nullptr && queryResidualDescale != nullptr) {
            InitQBuffer(constInfo.bSize, constInfo.n2Size, constInfo.gSize, constInfo.s1Size, headDimInt8,
                        qSeqLensTool, queryResidualGm, queryResidual);
            InitQScaleBuffer(constInfo.bSize, constInfo.n2Size, constInfo.gSize, constInfo.s1Size,
                             constInfo.dSize / MXFP_GROUP_SIZE, qSeqLensTool, queryResidualScaleGm,
                             queryResidualDescale);
        }
        InitKVBuffer(constInfo.bSize, constInfo.s2Size, constInfo.n2Size, constInfo.blockSize, headDimInt8,
                     kvSeqLensTool, keyGm, key, constInfo.keyStrideBn, constInfo.keyStrideN2);
        InitKVBuffer(constInfo.bSize, constInfo.s2Size, constInfo.n2Size, constInfo.blockSize, headDimInt8,
                     kvSeqLensTool, valueGm, value, constInfo.valueStrideBn, constInfo.valueStrideN2);
        InitQScaleBuffer(constInfo.bSize, constInfo.n2Size, constInfo.gSize, constInfo.s1Size,
                         constInfo.dSize / MXFP_GROUP_SIZE, qSeqLensTool, queryScaleGm, dequantScaleQuery);
        InitKScaleBuffer(constInfo.bSize, constInfo.s2Size, constInfo.n2Size, constInfo.blockSize,
                         constInfo.dSize / MXFP_GROUP_SIZE, kvSeqLensTool, keyScaleGm, dequantScaleKey,
                         constInfo.kDescaleStrideBn, constInfo.kDescaleStrideN2);

        InitVScaleBuffer(
            constInfo.bSize, static_cast<uint32_t>((constInfo.maxSeqlenKv + 63) / 64 * 64 / (2 * MXFP_GROUP_SIZE)),
            constInfo.n2Size, constInfo.blockSize, 2 * constInfo.dSize, kvSeqLensTool, valueScaleGm, dequantScaleValue,
            constInfo.vDescaleStrideBn, constInfo.vDescaleStrideN2);

        if constexpr (KV_FORMAT == GmFormat::PA_NZ && K_SCALE_FORMAT == GmFormat::PA_NZ_K_SCALE &&
                      V_SCALE_FORMAT == GmFormat::PA_NZ) {
            paBsFull_ = static_cast<uint32_t>(keyGm.offsetCalculator.GetBlockSize());
            paVsBsFull_ = static_cast<uint32_t>(valueScaleGm.offsetCalculator.GetBlockSize());
            if (paBsFull_ >= 256U && (paBsFull_ & (paBsFull_ - 1U)) == 0U && paVsBsFull_ == (paBsFull_ >> 6)) {
                uint32_t sh = 0U;
                uint32_t t = paBsFull_;
                while (t > 1U) { t >>= 1; ++sh; }
                paBsShift_ = sh;
                paBsMask_ = paBsFull_ - 1U;
                paIsPow2Bs_ = 1U;
            } else {
                paIsPow2Bs_ = 0U;
            }
            paKStrideBn_ = keyGm.offsetCalculator.GetStrideBlockNum();
            paKStrideBs_ = keyGm.offsetCalculator.GetStrideBlockSize();
            paKsStrideBn_ = keyScaleGm.offsetCalculator.GetStrideBlockNum();
            paKsStrideBs1_ = keyScaleGm.offsetCalculator.GetStrideBlockSize1();
            paVStrideBn_ = valueGm.offsetCalculator.GetStrideBlockNum();
            paVStrideBs_ = valueGm.offsetCalculator.GetStrideBlockSize();
            paVsStrideBn_ = valueScaleGm.offsetCalculator.GetStrideBlockNum();
            paVsStrideBs_ = valueScaleGm.offsetCalculator.GetStrideBlockSize();
        }
    }

    __aicore__ inline void InitQScaleWorkspace(__gm__ uint8_t *ws)
    {
        qScaleWs = ws;
    }

    __aicore__ inline void InitTensors()
    {
        AllocEventID();

        // L1
        uint32_t addrL1Start = 0;
        pL1Tensor = LocalTensor<DATA_T>(TPosition::A1, addrL1Start, L1_P_SIZE * L1_P_BUFCNT); // 16K * 20 = 320K

        addrL1Start += L1_P_SIZE * L1_P_BUFCNT;
        pDescaleL1Tensor =
            LocalTensor<SCALE_T>(TPosition::A1, addrL1Start, L1_P_DESCALE_SIZE * L1_P_BUFCNT); // 1.25K * 20 = 25K

        addrL1Start += L1_P_DESCALE_SIZE * L1_P_BUFCNT;
        qL1Tensor = LocalTensor<DATA_T>(TPosition::A1, addrL1Start, L1_Q_SIZE * L1_Q_BUFCNT); // 8K * 2 = 16K

        addrL1Start += L1_Q_SIZE * L1_Q_BUFCNT;
        qDescaleL1Tensor =
            LocalTensor<SCALE_T>(TPosition::A1, addrL1Start, L1_Q_DESCALE_SIZE * L1_Q_BUFCNT); // 0.5K * 2 = 1K

        addrL1Start += L1_Q_DESCALE_SIZE * L1_Q_BUFCNT;
        kvL1Tensor = LocalTensor<DATA_T>(TPosition::A1, addrL1Start, L1_KV_SIZE * L1_KV_BUFCNT); // 32K * 4 = 128K

        addrL1Start += L1_KV_SIZE * L1_KV_BUFCNT;
        kvDescaleL1Tensor =
            LocalTensor<SCALE_T>(TPosition::A1, addrL1Start, L1_KV_DESCALE_SIZE * L1_KV_BUFCNT); // 2K * 4 = 8K

        addrL1Start += L1_KV_DESCALE_SIZE * L1_KV_BUFCNT;
        localGlobalMaxL1 = LocalTensor<half>(TPosition::A1, addrL1Start, 256 * 4); // 512b (498..500KB reserved)
        // Dedicated residual Q L1 buffer for M=128 L0C-accumulated Dual-Q (500..508.5KB <= 512KB).
        qResL1Tensor = LocalTensor<DATA_T>(TPosition::A1, 500U * 1024U, L1_Q_SIZE);
        qResDescaleL1Tensor = LocalTensor<SCALE_T>(TPosition::A1, 508U * 1024U, L1_Q_DESCALE_SIZE);

        // L0A
        uint32_t addrL0AStart = 0;
        qkL0ATensor = LocalTensor<DATA_T>(TPosition::A2, addrL0AStart, QK_L0A_SIZE * QK_L0AB_BUFCNT); // 8K * 2 = 16K

        addrL0AStart += QK_L0A_SIZE * QK_L0AB_BUFCNT;
        pvL0ATensor = LocalTensor<DATA_T>(TPosition::A2, addrL0AStart, PV_L0A_SIZE * PV_L0AB_BUFCNT); // 18K * 2 = 36K

        // L0B
        uint32_t addrL0BStart = 0;
        qkL0BTensor = LocalTensor<DATA_T>(TPosition::B2, addrL0BStart, QK_L0B_SIZE * QK_L0AB_BUFCNT); // 8K * 2 = 16K

        addrL0BStart += QK_L0B_SIZE * QK_L0AB_BUFCNT;
        pvL0BTensor = LocalTensor<DATA_T>(TPosition::B2, addrL0BStart, PV_L0B_SIZE * PV_L0AB_BUFCNT); // 8K * 2 = 16K

        // L0C
        uint32_t addrL0CStart = 0;
        qkL0CTensor = LocalTensor<float>(TPosition::CO1, addrL0CStart,
                                         QK_L0C_SIZE * QK_L0C_BUFCNT / sizeof(float)); // 64K * 2 = 128K

        addrL0CStart += QK_L0C_SIZE * QK_L0C_BUFCNT;
        pvL0CTensor = LocalTensor<float>(TPosition::CO1, addrL0CStart,
                                         PV_L0C_SIZE * PV_L0C_BUFCNT / sizeof(float)); // 72K * 1 = 72K

        // 刷计算reducesum的L0A buffer (both ping-pong slots once at startup)
        InitL0BufferForReduceSumBoth();
        pvL0aDirtyMask_ = 0U;
        lastPaBIdx_ = 0xFFFFFFFFU;
        lastPaBlkInBatch_ = 0xFFFFFFFFU;
        lastPaBlockIdx_ = -1;

        // Vector UB
        mm1ResUB = LocalTensor<half>(TPosition::VECCALC, 0, 256 * 128 * 2);
        mm2ResUB = LocalTensor<float>(TPosition::VECCALC, 128 * 1024, 128 * 64);
        peerGlobalMaxUB = LocalTensor<half>(TPosition::VECCALC, 229888, 128 * 4);
    }

    __aicore__ inline void ReleaseTensors() { FreeEventID(); }

    __aicore__ inline bool IsStackedDualQ(const RunInfo &info) const
    {
        (void)info;
        return false;
    }

    __aicore__ inline bool IsAccumDualQ(const RunInfo &info) const
    {
        return constInfo.enableDualResidualQ != 0U;
    }

    __aicore__ inline void LoadQPairFirstTile(const RunInfo &info, bool isAccumDQ)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qBufId);
        CopyQGmToL1(info);
        CopyQScaleGmToL1(info);
        SetFlag<HardEvent::MTE2_MTE1>(Q_EVENT0 + qBufId);
        WaitFlag<HardEvent::MTE2_MTE1>(Q_EVENT0 + qBufId);
        if (isAccumDQ) {
            WaitFlag<HardEvent::MTE1_MTE2>(Q_RES_EVENT);
            CopyQResGmToL1(info);
            CopyQResScaleGmToL1(info);
            SetFlag<HardEvent::MTE2_MTE1>(Q_RES_EVENT);
            WaitFlag<HardEvent::MTE2_MTE1>(Q_RES_EVENT);
            WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0);
            WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT1);
            LoadQToL0Slot(info, 0U);
            LoadQResToL0Slot(info, 1U);
            SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0);
            SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT1);
            qL0bLoadedMloop_[0] = info.mloop;
            qL0bLoadedMloop_[1] = info.mloop;
        }
    }

    __aicore__ inline uint32_t AllocKvBuf()
    {
        uint32_t b = kvBufId;
        kvBufId = (kvBufId + 1U) & 3U;
        return b;
    }

    __aicore__ inline void PrefetchKAndScaleToL1Buf(RunInfo &info, uint32_t bufId)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + bufId);
        CopyKAndScaleGmToL1Buf(info, bufId);
        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + bufId);
    }

    __aicore__ inline void PrefetchVAndScaleToL1Buf(const RunInfo &info, uint32_t s2Align64, uint32_t bufId)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + bufId);
        CopyVAndScaleGmToL1Buf(info, s2Align64, bufId);
        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + bufId);
    }

    __aicore__ inline void ComputeMm1PipelinedFast(const RunInfo &info, uint32_t bufId)
    {
        const uint32_t kvL1Offset = bufId * (L1_KV_SIZE / sizeof(DATA_T));
        const uint32_t kvScaleL1Offset = bufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        const uint32_t subBlk = info.loop & 1U;
        const uint32_t mm1Base = ((info.loop >> 1) & 1U) * 32768U;
        LoadData2DParamsV2 ldK;
        ldK.kStartPosition = 0;
        ldK.mStep = 8U;
        ldK.kStep = 2U;
        ldK.srcStride = 16U;
        ldK.dstStride = 8U;
        ldK.ifTranspose = false;
        LoadData2DMxParams ldKS;
        ldKS.yStartPosition = 0;
        ldKS.xStep = 8U;
        ldKS.yStep = 2U;
        ldKS.srcStride = 2U;
        ldKS.dstStride = 2U;
        MmadParams mmQK;
        mmQK.m = 128U;
        mmQK.n = 64U;
        mmQK.k = 128U;
        mmQK.cmatrixSource = false;
        mmQK.disableGemv = true;
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fp1;
        fp1.nSize = 64U;
        fp1.mSize = 128U;
        fp1.srcStride = 128U;
        fp1.dstStride = 64U;
        fp1.quantPre = QuantMode_t::F322F16;
        fp1.dualDstCtl = 0;
        fp1.subBlockId = subBlk;
        fp1.params.ndNum = 1;
        fp1.params.srcNdStride = 128U;
        fp1.params.dstNdStride = 64U;
        const uint32_t b0Off = 0U;
        const uint32_t b1Off = QK_L0B_SIZE / sizeof(DATA_T);
        const uint32_t ab0 = qkL0abBufId;
        const uint32_t ab1 = ab0 ^ 1U;
        const uint32_t c0 = qkL0cBufId;
        const uint32_t c1 = c0 ^ 1U;
        const uint32_t a0Off = ab0 * (QK_L0A_SIZE / sizeof(DATA_T));
        const uint32_t a1Off = ab1 * (QK_L0A_SIZE / sizeof(DATA_T));
        const uint32_t c0Off = c0 * (QK_L0C_SIZE / sizeof(COMPUTE_T));
        const uint32_t c1Off = c1 * (QK_L0C_SIZE / sizeof(COMPUTE_T));
        // Issue both MTE1 LoadData back-to-back into ping-pong L0A slots
        WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + ab0);
        ldK.mStartPosition = 0U;
        ldKS.xStartPosition = 0U;
        LoadData(qkL0ATensor[a0Off].ReinterpretCast<QUANT_T>(),
                 kvL1Tensor[kvL1Offset].ReinterpretCast<QUANT_T>(),
                 kvDescaleL1Tensor[kvScaleL1Offset], ldK, ldKS);
        SetFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + ab0);
        WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + ab1);
        ldK.mStartPosition = 8U;
        ldKS.xStartPosition = 8U;
        LoadData(qkL0ATensor[a1Off].ReinterpretCast<QUANT_T>(),
                 kvL1Tensor[kvL1Offset].ReinterpretCast<QUANT_T>(),
                 kvDescaleL1Tensor[kvScaleL1Offset], ldK, ldKS);
        SetFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + ab1);
        // Subloop 0 MMAD
        WaitFlag<HardEvent::FIX_M>(QK_L0C_EVENT0 + c0);
        WaitFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + ab0);
        mmQK.cmatrixInitVal = true;
        Mmad(qkL0CTensor[c0Off], qkL0ATensor[a0Off].ReinterpretCast<QUANT_T>(),
             qkL0BTensor[b0Off].ReinterpretCast<QUANT_T>(), mmQK);
        mmQK.cmatrixInitVal = false;
        Mmad(qkL0CTensor[c0Off], qkL0ATensor[a0Off].ReinterpretCast<QUANT_T>(),
             qkL0BTensor[b1Off].ReinterpretCast<QUANT_T>(), mmQK);
        SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + ab0);
        SetFlag<HardEvent::M_FIX>(QK_L0C_EVENT0 + c0);
        // Subloop 1 MMAD (overlapped with Subloop 0 FIXPIPE preparation)
        WaitFlag<HardEvent::FIX_M>(QK_L0C_EVENT0 + c1);
        WaitFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + ab1);
        mmQK.cmatrixInitVal = true;
        Mmad(qkL0CTensor[c1Off], qkL0ATensor[a1Off].ReinterpretCast<QUANT_T>(),
             qkL0BTensor[b0Off].ReinterpretCast<QUANT_T>(), mmQK);
        mmQK.cmatrixInitVal = false;
        Mmad(qkL0CTensor[c1Off], qkL0ATensor[a1Off].ReinterpretCast<QUANT_T>(),
             qkL0BTensor[b1Off].ReinterpretCast<QUANT_T>(), mmQK);
        SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + ab1);
        SetFlag<HardEvent::M_FIX>(QK_L0C_EVENT0 + c1);
        // Both FIXPIPEs
        WaitFlag<HardEvent::M_FIX>(QK_L0C_EVENT0 + c0);
        Fixpipe<half, COMPUTE_T, CFG_ROW_MAJOR_UB>(mm1ResUB[mm1Base], qkL0CTensor[c0Off], fp1);
        SetFlag<HardEvent::FIX_M>(QK_L0C_EVENT0 + c0);
        WaitFlag<HardEvent::M_FIX>(QK_L0C_EVENT0 + c1);
        Fixpipe<half, COMPUTE_T, CFG_ROW_MAJOR_UB>(mm1ResUB[mm1Base + 8192U], qkL0CTensor[c1Off], fp1);
        SetFlag<HardEvent::FIX_M>(QK_L0C_EVENT0 + c1);
    }

    __aicore__ inline void ComputeMm1FromL1Buf(RunInfo &info, uint32_t bufId)
    {
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + bufId);
        if (likely(info.actSingleLoopS2Size == 256U && IsAccumDualQ(info) && constInfo.dSize == 128U && info.actMSize <= 64U)) {
            ComputeMm1PipelinedFast(info, bufId);
        } else {
            uint32_t savedBuf = kvBufId;
            kvBufId = bufId;
            const uint32_t curActS2 = static_cast<uint32_t>(info.actSingleLoopS2Size);
            const uint32_t actS2Align16 = (curActS2 + 15U) & ~15U;
            const uint32_t loopCnt = (curActS2 + (QK_L0_S2_SPLIT_SIZE - 1U)) >> 7;
            uint32_t actS2Size = QK_L0_S2_SPLIT_SIZE;
            uint32_t actS2SizeAlign = QK_L0_S2_SPLIT_SIZE;
            for (uint32_t loop = 0; loop < loopCnt; ++loop) {
                if (unlikely(loop + 1U == loopCnt)) {
                    actS2Size = curActS2 - (loop << 7);
                    actS2SizeAlign = actS2Align16 - (loop << 7);
                }
                WaitFlag<HardEvent::FIX_M>(QK_L0C_EVENT0 + qkL0cBufId);
                WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkL0abBufId);
                if (!IsAccumDualQ(info) && unlikely(qL0bLoadedMloop_[qkL0abBufId] != info.mloop)) {
                    LoadQToL0Slot(info, qkL0abBufId);
                    qL0bLoadedMloop_[qkL0abBufId] = info.mloop;
                }
                LoadKToL0(info, loop, actS2SizeAlign);
                SetFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkL0abBufId);
                WaitFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkL0abBufId);
                if (IsAccumDualQ(info)) {
                    MatmulQKWithBSlot(info, actS2SizeAlign, 0U, true);
                    MatmulQKWithBSlot(info, actS2SizeAlign, 1U, false);
                } else {
                    MatmulQK(info, actS2SizeAlign, true);
                }
                SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkL0abBufId);
                SetFlag<HardEvent::M_FIX>(QK_L0C_EVENT0 + qkL0cBufId);
                WaitFlag<HardEvent::M_FIX>(QK_L0C_EVENT0 + qkL0cBufId);
                FixpipeMm1(info, loop, actS2Size);
                SetFlag<HardEvent::FIX_M>(QK_L0C_EVENT0 + qkL0cBufId);
                qkL0abBufId ^= 1U;
                qkL0cBufId ^= 1U;
            }
            kvBufId = savedBuf;
        }
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + bufId);

        if (unlikely(info.isLastS2Loop)) {
            if (IsAccumDualQ(info)) {
                SetFlag<HardEvent::MTE1_MTE2>(Q_RES_EVENT);
            }
            SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qBufId);
            qBufId ^= 1U;
        }
    }

    __aicore__ inline void ComputeMm1(RunInfo &info)
    {
        const bool isAccumDQ = IsAccumDualQ(info);
        const uint32_t curActS2 = static_cast<uint32_t>(info.actSingleLoopS2Size);
        const uint32_t curMloop = info.mloop;
        if (unlikely(info.isFirstS2Loop)) {
            LoadQPairFirstTile(info, isAccumDQ);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
        CopyKAndScaleGmToL1Buf(info, kvBufId); // Shared blockTable lookup + caches info.paBlockIdx for MM2
        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kvBufId);
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kvBufId);
        if (likely(curActS2 == 256U && isAccumDQ && constInfo.dSize == 128U && info.actMSize <= 64U)) {
            ComputeMm1PipelinedFast(info, kvBufId);
        } else {
            const uint32_t actS2Align16 = (curActS2 + 15U) & ~15U;
            const uint32_t loopCnt = (curActS2 + (QK_L0_S2_SPLIT_SIZE - 1U)) >> 7;
            uint32_t actS2Size = QK_L0_S2_SPLIT_SIZE;
            uint32_t actS2SizeAlign = QK_L0_S2_SPLIT_SIZE;
            for (uint32_t loop = 0; loop < loopCnt; ++loop) {
                if (unlikely(loop + 1U == loopCnt)) {
                    actS2Size = curActS2 - (loop << 7);
                    actS2SizeAlign = actS2Align16 - (loop << 7);
                }

                WaitFlag<HardEvent::FIX_M>(QK_L0C_EVENT0 + qkL0cBufId);
                {
                    WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkL0abBufId);
                    if (!isAccumDQ && unlikely(qL0bLoadedMloop_[qkL0abBufId] != curMloop)) {
                        LoadQToL0Slot(info, qkL0abBufId);
                        qL0bLoadedMloop_[qkL0abBufId] = curMloop;
                    }
                    LoadKToL0(info, loop, actS2SizeAlign);
                    SetFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkL0abBufId);
                    WaitFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkL0abBufId);
                    if (isAccumDQ) {
                        MatmulQKWithBSlot(info, actS2Size, 0U, true);
                        MatmulQKWithBSlot(info, actS2Size, 1U, false);
                    } else {
                        MatmulQKWithBSlot(info, actS2Size, qkL0abBufId, true);
                    }
                    SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkL0abBufId);
                    qkL0abBufId = qkL0abBufId ^ 1U;
                }
                SetFlag<HardEvent::M_FIX>(QK_L0C_EVENT0 + qkL0cBufId);
                WaitFlag<HardEvent::M_FIX>(QK_L0C_EVENT0 + qkL0cBufId);
                FixpipeMm1(info, loop, actS2Size);
                SetFlag<HardEvent::FIX_M>(QK_L0C_EVENT0 + qkL0cBufId);
                qkL0cBufId = qkL0cBufId ^ 1U;
            }
        }
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
        kvBufId = (kvBufId + 1U) & 3U;

        if (unlikely(info.isLastS2Loop)) {
            if (IsAccumDualQ(info)) {
                SetFlag<HardEvent::MTE1_MTE2>(Q_RES_EVENT);
            }
            SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qBufId);
            qBufId ^= 1U;
        }
    }

    __aicore__ inline void PadPartialTailL1(const RunInfo &info, uint32_t s2Align, uint32_t s2Align64)
    {
        if (s2Align != s2Align64) {
            InitConstValueParams<uint16_t> PL1InitParams(
                1, static_cast<uint16_t>(s2Align64 - s2Align), 0, 0x0000);
            uint32_t l1P_Base_Offset = static_cast<uint32_t>(info.pBufIdx) * L1_P_SIZE;
            Fill(pL1Tensor[l1P_Base_Offset + s2Align * 32].template ReinterpretCast<uint16_t>(),
                 PL1InitParams);
            if (info.actMSize > 64U) {
                Fill(pL1Tensor[l1P_Base_Offset + 2 * s2Align * 32 + 32 * 32]
                         .template ReinterpretCast<uint16_t>(),
                     PL1InitParams);
            }
        }
        if (info.actSingleLoopS2Size != s2Align64) {
            InitConstValueParams<uint16_t> kvL1InitParams(
                1, static_cast<uint16_t>(s2Align64 - info.actSingleLoopS2Size), 0, 0x0000);
            uint32_t l1V_Base_Offset = kvBufId * L1_KV_SIZE;
            Fill(kvL1Tensor[l1V_Base_Offset + (constInfo.dSize >> 2) * info.actSingleLoopS2Size]
                     .template ReinterpretCast<uint16_t>(),
                 kvL1InitParams);
            Fill(kvL1Tensor[l1V_Base_Offset + (constInfo.dSize >> 2) * info.actSingleLoopS2Size * 2 +
                            (s2Align64 - info.actSingleLoopS2Size) * (constInfo.dSize >> 2)]
                     .template ReinterpretCast<uint16_t>(),
                 kvL1InitParams);
        }
    }

    __aicore__ inline void ComputeMm2(const RunInfo &info)
    {
        const uint32_t curActS2 = static_cast<uint32_t>(info.actSingleLoopS2Size);
        const uint32_t s2Align64 = (curActS2 + 63U) & ~63U;
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
        if (unlikely(((pvL0aDirtyMask_ >> pvL0abBufId) & 1U) || s2Align64 < s2BaseSize)) {
            ReloadL0ReduceSumForSlot(kvBufId);
            SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
            WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
            if (s2Align64 < s2BaseSize) {
                pvL0aDirtyMask_ |= (1U << pvL0abBufId);
            } else {
                pvL0aDirtyMask_ &= ~(1U << pvL0abBufId);
            }
        }
        if (unlikely(curActS2 != s2Align64)) {
            const uint32_t s2Align = (curActS2 + 31U) & ~31U;
            PadPartialTailL1(info, s2Align, s2Align64);
        }
        CopyVAndScaleGmToL1(info, s2Align64);
        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kvBufId);
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kvBufId);
        if (info.isC2Sync) {
            WaitFlag<HardEvent::FIX_M>(PV_L0C_EVENT0 + pvL0cBufId);
        }
        WaitFlag<HardEvent::M_MTE1>(PV_L0AB_EVENT0 + pvL0abBufId);
        if (likely(curActS2 == 256U && info.actMSize <= 64U && constInfo.dSize == 128U)) {
            LoadData2DParamsV2 ldP;
            ldP.mStartPosition = 0; ldP.kStartPosition = 0;
            ldP.mStep = 16U; ldP.kStep = 1U; ldP.srcStride = 16U; ldP.dstStride = 4U; ldP.ifTranspose = true;
            LoadData2DMxParams ldPS;
            ldPS.xStartPosition = 0; ldPS.yStartPosition = 0;
            ldPS.xStep = 4U; ldPS.yStep = 4U; ldPS.srcStride = 5U; ldPS.dstStride = 4U;
            const uint32_t pBuf = static_cast<uint32_t>(info.pBufIdx);
            LoadData(pvL0BTensor[pvL0abBufId * (PV_L0B_SIZE / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(),
                     pL1Tensor[pBuf * (L1_P_SIZE / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(),
                     pDescaleL1Tensor[pBuf * (L1_P_DESCALE_SIZE / sizeof(SCALE_T))], ldP, ldPS);
            LoadData2DParamsV2 ldV;
            ldV.mStartPosition = 0; ldV.kStartPosition = 0;
            ldV.mStep = 16U; ldV.kStep = 2U; ldV.srcStride = 16U; ldV.dstStride = 9U; ldV.ifTranspose = true;
            LoadData2DMxParams ldVS;
            ldVS.xStartPosition = 0; ldVS.yStartPosition = 0;
            ldVS.xStep = 8U; ldVS.yStep = 4U; ldVS.srcStride = 4U; ldVS.dstStride = 4U;
            LoadData(pvL0ATensor[pvL0abBufId * (PV_L0A_SIZE / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(),
                     kvL1Tensor[kvBufId * (L1_KV_SIZE / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(),
                     kvDescaleL1Tensor[kvBufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T))], ldV, ldVS);
            SetFlag<HardEvent::MTE1_M>(PV_L0AB_EVENT0 + pvL0abBufId);
            WaitFlag<HardEvent::MTE1_M>(PV_L0AB_EVENT0 + pvL0abBufId);
            MmadParams mmPV;
            mmPV.m = 144U; mmPV.n = 64U; mmPV.k = 256U;
            mmPV.cmatrixInitVal = info.isC2Sync; mmPV.cmatrixSource = false; mmPV.disableGemv = true;
            Mmad(pvL0CTensor[pvL0cBufId * (PV_L0C_SIZE / sizeof(COMPUTE_T))],
                 pvL0ATensor[pvL0abBufId * (PV_L0A_SIZE / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(),
                 pvL0BTensor[pvL0abBufId * (PV_L0B_SIZE / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(), mmPV);
        } else {
            LoadPToL0(info);
            LoadVToL0(info);
            SetFlag<HardEvent::MTE1_M>(PV_L0AB_EVENT0 + pvL0abBufId);
            WaitFlag<HardEvent::MTE1_M>(PV_L0AB_EVENT0 + pvL0abBufId);
            MatmulPV(info);
        }
        SetFlag<HardEvent::M_MTE1>(PV_L0AB_EVENT0 + pvL0abBufId);
        if (info.isUpdatePScale) {
            SetFlag<HardEvent::M_FIX>(PV_L0C_EVENT0 + pvL0cBufId);
            WaitFlag<HardEvent::M_FIX>(PV_L0C_EVENT0 + pvL0cBufId);
            FixpipeMm2(info);
            SetFlag<HardEvent::FIX_M>(PV_L0C_EVENT0 + pvL0cBufId);
        }
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
        kvBufId = (kvBufId + 1U) & 3U;
    }

    __aicore__ inline void ComputeMm2FromL1Buf(const RunInfo &info, uint32_t s2Align64, uint32_t bufId)
    {
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + bufId);
        if (unlikely(((pvL0aDirtyMask_ >> pvL0abBufId) & 1U))) {
            WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
            ReloadL0ReduceSumForSlot(kvBufId);
            SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
            pvL0aDirtyMask_ &= ~(1U << pvL0abBufId);
        }
        if (info.isC2Sync) {
            WaitFlag<HardEvent::FIX_M>(PV_L0C_EVENT0 + pvL0cBufId);
        }
        WaitFlag<HardEvent::M_MTE1>(PV_L0AB_EVENT0 + pvL0abBufId);
        if (likely(s2Align64 == 256U && info.actMSize <= 64U && constInfo.dSize == 128U)) {
            LoadData2DParamsV2 ldP;
            ldP.mStartPosition = 0; ldP.kStartPosition = 0;
            ldP.mStep = 16U; ldP.kStep = 1U; ldP.srcStride = 16U; ldP.dstStride = 4U; ldP.ifTranspose = true;
            LoadData2DMxParams ldPS;
            ldPS.xStartPosition = 0; ldPS.yStartPosition = 0;
            ldPS.xStep = 4U; ldPS.yStep = 4U; ldPS.srcStride = 5U; ldPS.dstStride = 4U;
            const uint32_t pBuf = static_cast<uint32_t>(info.pBufIdx);
            LoadData(pvL0BTensor[pvL0abBufId * (PV_L0B_SIZE / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(),
                     pL1Tensor[pBuf * (L1_P_SIZE / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(),
                     pDescaleL1Tensor[pBuf * (L1_P_DESCALE_SIZE / sizeof(SCALE_T))], ldP, ldPS);
            LoadData2DParamsV2 ldV;
            ldV.mStartPosition = 0; ldV.kStartPosition = 0;
            ldV.mStep = 16U; ldV.kStep = 2U; ldV.srcStride = 16U; ldV.dstStride = 9U; ldV.ifTranspose = true;
            LoadData2DMxParams ldVS;
            ldVS.xStartPosition = 0; ldVS.yStartPosition = 0;
            ldVS.xStep = 8U; ldVS.yStep = 4U; ldVS.srcStride = 4U; ldVS.dstStride = 4U;
            LoadData(pvL0ATensor[pvL0abBufId * (PV_L0A_SIZE / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(),
                     kvL1Tensor[bufId * (L1_KV_SIZE / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(),
                     kvDescaleL1Tensor[bufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T))], ldV, ldVS);
            SetFlag<HardEvent::MTE1_M>(PV_L0AB_EVENT0 + pvL0abBufId);
            WaitFlag<HardEvent::MTE1_M>(PV_L0AB_EVENT0 + pvL0abBufId);
            MmadParams mmPV;
            mmPV.m = 144U; mmPV.n = 64U; mmPV.k = 256U;
            mmPV.cmatrixInitVal = info.isC2Sync; mmPV.cmatrixSource = false; mmPV.disableGemv = true;
            Mmad(pvL0CTensor[pvL0cBufId * (PV_L0C_SIZE / sizeof(COMPUTE_T))],
                 pvL0ATensor[pvL0abBufId * (PV_L0A_SIZE / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(),
                 pvL0BTensor[pvL0abBufId * (PV_L0B_SIZE / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(), mmPV);
        } else {
            uint32_t savedBuf = kvBufId;
            kvBufId = bufId;
            LoadPToL0(info);
            LoadVToL0(info);
            SetFlag<HardEvent::MTE1_M>(PV_L0AB_EVENT0 + pvL0abBufId);
            WaitFlag<HardEvent::MTE1_M>(PV_L0AB_EVENT0 + pvL0abBufId);
            MatmulPV(info);
            kvBufId = savedBuf;
        }
        SetFlag<HardEvent::M_MTE1>(PV_L0AB_EVENT0 + pvL0abBufId);
        if (info.isUpdatePScale) {
            SetFlag<HardEvent::M_FIX>(PV_L0C_EVENT0 + pvL0cBufId);
            WaitFlag<HardEvent::M_FIX>(PV_L0C_EVENT0 + pvL0cBufId);
            FixpipeMm2(info);
            SetFlag<HardEvent::FIX_M>(PV_L0C_EVENT0 + pvL0cBufId);
        }
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + bufId);
    }

    __aicore__ inline bool CanRunAicInteriorBurst(uint32_t n2Idx, uint32_t actMSize) const
    {
        if constexpr (KV_FORMAT == GmFormat::PA_NZ && K_SCALE_FORMAT == GmFormat::PA_NZ_K_SCALE &&
                      V_SCALE_FORMAT == GmFormat::PA_NZ) {
            return (paIsPow2Bs_ != 0U) && (n2Idx == 0U) && (constInfo.dSize == 128U) &&
                   (headDimInt8 == 64U) && (constInfo.enableDualResidualQ != 0U) &&
                   (actMSize > 0U) && (actMSize <= 128U) && (pvL0aDirtyMask_ == 0U);
        }
        return false;
    }

    __aicore__ inline void RunAicInteriorBurst(
        uint32_t bIdx, uint32_t actMSize, uint32_t curS2Start, uint32_t s2CurStart, uint32_t s2LastFast,
        int32_t paBlkRing[21], uint8_t flagsRing[21],
        uint8_t &ring0, uint8_t &ring3, uint8_t &ring20, uint8_t &pRing,
        uint32_t &loopCount, uint32_t &tileLoopIdx, uint32_t &tileMaxIdx, uint32_t &pscaleNum)
    {
        if constexpr (KV_FORMAT == GmFormat::PA_NZ && K_SCALE_FORMAT == GmFormat::PA_NZ_K_SCALE &&
                      V_SCALE_FORMAT == GmFormat::PA_NZ) {
            const bool narrowM = (actMSize <= 64U);
            const uint32_t nDim = narrowM ? 64U : 128U;
            const uint32_t paBsTileShift = paBsShift_ - 8U;
            const uint32_t paBsTileMask = (1U << paBsTileShift) - 1U;
            const bool isBs256 = (paBsFull_ == 256U);
            const uint64_t btRowOff = static_cast<uint64_t>(bIdx) * static_cast<uint64_t>(constInfo.maxBlockNumPerBatch);
            uint32_t lastBlkInBatch = 0xFFFFFFFFU;
            int32_t lastBlkVal = -1;

            // Hoist ALL MTE2 DataCopyParams once outside the burst loop
            DataCopyParams kP;
            if (isBs256) {
                kP.blockCount = 1U;
                kP.blockLen = 512U;
                kP.srcStride = 0U;
            } else {
                kP.blockCount = 2U;
                kP.blockLen = 256U;
                kP.srcStride = paBsFull_ - 256U;
            }
            kP.dstStride = 0U;
            DataCopyParams ksP;
            ksP.blockCount = 1U;
            ksP.blockLen = 32U;
            ksP.srcStride = 0U;
            ksP.dstStride = 0U;
            DataCopyParams vP = kP;
            DataCopyParams vsP;
            if (paVsBsFull_ == 4U) {
                vsP.blockCount = 1U;
                vsP.blockLen = 32U;
                vsP.srcStride = 0U;
            } else {
                vsP.blockCount = 8U;
                vsP.blockLen = 4U;
                vsP.srcStride = paVsBsFull_ - 4U;
            }
            vsP.dstStride = 0U;
            DataCopyParams gmaxP;
            gmaxP.blockCount = 1U;
            gmaxP.blockLen = 8U;
            gmaxP.srcStride = 0U;
            gmaxP.dstStride = 0U;

            // Hoist ALL MTE1 LoadData2DParamsV2 & LoadData2DMxParams
            LoadData2DParamsV2 ldK0;
            ldK0.mStartPosition = 0U; ldK0.kStartPosition = 0U;
            ldK0.mStep = 8U; ldK0.kStep = 2U; ldK0.srcStride = 16U; ldK0.dstStride = 8U; ldK0.ifTranspose = false;
            LoadData2DParamsV2 ldK1 = ldK0;
            ldK1.mStartPosition = 8U;
            LoadData2DMxParams ldKS0;
            ldKS0.xStartPosition = 0U; ldKS0.yStartPosition = 0U;
            ldKS0.xStep = 8U; ldKS0.yStep = 2U; ldKS0.srcStride = 2U; ldKS0.dstStride = 2U;
            LoadData2DMxParams ldKS1 = ldKS0;
            ldKS1.xStartPosition = 8U;

            LoadData2DParamsV2 ldP;
            ldP.mStartPosition = 0U; ldP.kStartPosition = 0U;
            ldP.mStep = 16U; ldP.kStep = narrowM ? 1U : 2U;
            ldP.srcStride = 16U; ldP.dstStride = narrowM ? 4U : 8U; ldP.ifTranspose = true;
            LoadData2DMxParams ldPS;
            ldPS.xStartPosition = 0U; ldPS.yStartPosition = 0U;
            ldPS.xStep = narrowM ? 4U : 8U; ldPS.yStep = 4U; ldPS.srcStride = 5U; ldPS.dstStride = 4U;

            LoadData2DParamsV2 ldV;
            ldV.mStartPosition = 0U; ldV.kStartPosition = 0U;
            ldV.mStep = 16U; ldV.kStep = 2U; ldV.srcStride = 16U; ldV.dstStride = 9U; ldV.ifTranspose = true;
            LoadData2DMxParams ldVS;
            ldVS.xStartPosition = 0U; ldVS.yStartPosition = 0U;
            ldVS.xStep = 8U; ldVS.yStep = 4U; ldVS.srcStride = 4U; ldVS.dstStride = 4U;

            // Hoist ALL Cube MmadParams
            MmadParams mmQKInit;
            mmQKInit.m = 128U; mmQKInit.n = nDim; mmQKInit.k = 128U;
            mmQKInit.cmatrixInitVal = true; mmQKInit.cmatrixSource = false; mmQKInit.disableGemv = true;
            MmadParams mmQKAcc = mmQKInit;
            mmQKAcc.cmatrixInitVal = false;

            MmadParams mmPVInit;
            mmPVInit.m = 144U; mmPVInit.n = nDim; mmPVInit.k = 256U;
            mmPVInit.cmatrixInitVal = true; mmPVInit.cmatrixSource = false; mmPVInit.disableGemv = true;
            MmadParams mmPVAcc = mmPVInit;
            mmPVAcc.cmatrixInitVal = false;

            // Hoist ALL FixpipeParamsArch3510
            FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fp1Sub0;
            fp1Sub0.nSize = nDim; fp1Sub0.mSize = 128U;
            const uint32_t fp1DstStride = narrowM ? 64U : 128U;
            const uint32_t c1Mm1Off = narrowM ? 8192U : 16384U;
            fp1Sub0.srcStride = 128U; fp1Sub0.dstStride = fp1DstStride;
            fp1Sub0.quantPre = QuantMode_t::F322F16; fp1Sub0.dualDstCtl = 0U; fp1Sub0.subBlockId = 0U;
            fp1Sub0.params.ndNum = 1U; fp1Sub0.params.srcNdStride = 128U; fp1Sub0.params.dstNdStride = fp1DstStride;
            FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fp1Sub1 = fp1Sub0;
            fp1Sub1.subBlockId = 1U;

            FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fp2;
            fp2.nSize = nDim; fp2.mSize = 129U;
            fp2.srcStride = 144U; fp2.dstStride = 64U;
            fp2.quantPre = QuantMode_t::NoQuant;
            fp2.dualDstCtl = narrowM ? 0U : 2U;
            fp2.subBlockId = 0U;

            // Hoist L0 offsets & scalar register copies
            const uint32_t ab0 = qkL0abBufId;
            const uint32_t ab1 = ab0 ^ 1U;
            const uint32_t c0 = qkL0cBufId;
            const uint32_t c1 = c0 ^ 1U;
            const uint32_t a0Off = ab0 * (QK_L0A_SIZE / sizeof(DATA_T));
            const uint32_t a1Off = ab1 * (QK_L0A_SIZE / sizeof(DATA_T));
            const uint32_t b0Off = 0U;
            const uint32_t b1Off = QK_L0B_SIZE / sizeof(DATA_T);
            const uint32_t c0Off = c0 * (QK_L0C_SIZE / sizeof(COMPUTE_T));
            const uint32_t c1Off = c1 * (QK_L0C_SIZE / sizeof(COMPUTE_T));
            const uint32_t pvAb = pvL0abBufId;
            const uint32_t pvL0AOff = pvAb * (PV_L0A_SIZE / sizeof(DATA_T));
            const uint32_t pvL0BOff = pvAb * (PV_L0B_SIZE / sizeof(DATA_T));
            const uint32_t pvL0COff = pvL0cBufId * (PV_L0C_SIZE / sizeof(COMPUTE_T));
            const uint32_t pvL0CEv = PV_L0C_EVENT0 + pvL0cBufId;
            const uint32_t pvL0AbEv = PV_L0AB_EVENT0 + pvAb;

            uint32_t kvBuf = kvBufId;
            uint8_t r0 = ring0;
            uint8_t r3 = ring3;
            uint8_t r20 = ring20;
            uint8_t pr = pRing;
            uint32_t lp = loopCount;
            uint32_t tLoop = tileLoopIdx;
            uint32_t tMax = tileMaxIdx;
            uint32_t pScale = pscaleNum;
            uint32_t s2LoopIdx = s2CurStart - curS2Start;

            const uint64_t kStrideBn = paKStrideBn_;
            const uint64_t kStrideBs = paKStrideBs_;
            const uint64_t ksStrideBn = paKsStrideBn_;
            const uint64_t ksStrideBs1 = paKsStrideBs1_;
            const uint64_t vStrideBn = paVStrideBn_;
            const uint64_t vStrideBs = paVStrideBs_;
            const uint64_t vsStrideBn = paVsStrideBn_;
            const uint64_t vsStrideBs = paVsStrideBs_;

            constexpr uint8_t SM4 = 4U;
            constexpr uint16_t EV_UB_L1 = 0U;
            constexpr uint16_t EV_V2_C2 = 1U;
            constexpr uint16_t EV_C2_V2 = 2U;
            constexpr uint16_t EV_PSCALE_C2_0 = 3U;
            constexpr uint16_t EV_GMAX_UB_TO_L1 = 5U;
            constexpr uint16_t EV_GMAX_L1_TO_UB = 7U;

            for (uint32_t s2 = s2CurStart; s2 < s2LastFast; ++s2) {
                const uint32_t phase = s2LoopIdx & 15U;
                const uint8_t isC2 = static_cast<uint8_t>(phase == 0U);
                const uint8_t isUpdP = static_cast<uint8_t>(phase == 15U);
                if (unlikely(isC2 != 0U)) {
                    tLoop = (tLoop + 1U) & 1U;
                    tMax = (tMax + 1U) & 3U;
                    if (++pScale == 20U) { pScale = 0U; }
                }
                flagsRing[r0] = static_cast<uint8_t>(
                    isC2 | (isUpdP << 1) | ((pScale >= 10U ? 1U : 0U) << 2) | (tMax << 3));

                const int32_t blkV = paBlkRing[r20];
                const uint8_t f20 = flagsRing[r20];
                const uint8_t f3 = flagsRing[r3];

                const uint32_t blkInB = s2 >> paBsTileShift;
                int32_t blkK;
                if (blkInB != lastBlkInBatch) {
                    lastBlkVal = blockTableGm.GetValue(btRowOff + blkInB);
                    lastBlkInBatch = blkInB;
                }
                blkK = lastBlkVal;
                paBlkRing[r0] = blkK;

                const uint32_t bV = kvBuf;
                const uint32_t bK = (kvBuf + 1U) & 3U;
                kvBuf = (kvBuf + 2U) & 3U;

                const uint32_t vL1Off = bV * (L1_KV_SIZE / sizeof(DATA_T));
                const uint32_t vSL1Off = bV * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
                const uint32_t kL1Off = bK * (L1_KV_SIZE / sizeof(DATA_T));
                const uint32_t kSL1Off = bK * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));

                const uint32_t bsRowV = ((s2 - 20U) & paBsTileMask) << 8;
                const uint64_t vOff = static_cast<uint64_t>(blkV) * vStrideBn +
                                      static_cast<uint64_t>(bsRowV) * vStrideBs;
                const uint64_t vsOff = static_cast<uint64_t>(blkV) * vsStrideBn +
                                       static_cast<uint64_t>(bsRowV >> 6) * vsStrideBs;
                const uint32_t bsRowK = (s2 & paBsTileMask) << 8;
                const uint64_t kOff = static_cast<uint64_t>(blkK) * kStrideBn +
                                      static_cast<uint64_t>(bsRowK) * kStrideBs;
                const uint64_t ksOff = static_cast<uint64_t>(blkK) * ksStrideBn +
                                       static_cast<uint64_t>(bsRowK >> 4) * ksStrideBs1;

                // Issue BOTH MTE2 DMAs upfront before waiting on AIV cross-core flags
                WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + bV);
                DataCopy(kvL1Tensor[vL1Off], valueGm.gmTensor[vOff], vP);
                DataCopy(kvDescaleL1Tensor[vSL1Off], valueScaleGm.gmTensor[vsOff], vsP);
                SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + bV);

                WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + bK);
                DataCopy(kvL1Tensor[kL1Off], keyGm.gmTensor[kOff], kP);
                DataCopy(kvDescaleL1Tensor[kSL1Off], keyScaleGm.gmTensor[ksOff], ksP);
                SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + bK);

                // MM2 (PV) on bV, pr, f20
                if (unlikely((f20 & 1U) != 0U)) {
                    const uint16_t psEv = EV_PSCALE_C2_0 + ((f20 >> 2) & 1U);
                    CrossCoreWaitFlag<SM4, PIPE_MTE1>(psEv);
                    CrossCoreWaitFlag<SM4, PIPE_MTE1>(psEv + 16U);
                }
                if (unlikely((f20 & 2U) != 0U)) {
                    CrossCoreWaitFlag<SM4, PIPE_FIX>(EV_V2_C2);
                    CrossCoreWaitFlag<SM4, PIPE_FIX>(EV_V2_C2 + 16U);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + bV);
                if (unlikely((f20 & 1U) != 0U)) {
                    WaitFlag<HardEvent::FIX_M>(pvL0CEv);
                }
                WaitFlag<HardEvent::M_MTE1>(pvL0AbEv);
                LoadData(pvL0BTensor[pvL0BOff].ReinterpretCast<QUANT_T>(),
                         pL1Tensor[static_cast<uint32_t>(pr) * (L1_P_SIZE / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(),
                         pDescaleL1Tensor[static_cast<uint32_t>(pr) * (L1_P_DESCALE_SIZE / sizeof(SCALE_T))],
                         ldP, ldPS);
                LoadData(pvL0ATensor[pvL0AOff].ReinterpretCast<QUANT_T>(),
                         kvL1Tensor[vL1Off].ReinterpretCast<QUANT_T>(),
                         kvDescaleL1Tensor[vSL1Off], ldV, ldVS);
                SetFlag<HardEvent::MTE1_M>(pvL0AbEv);
                WaitFlag<HardEvent::MTE1_M>(pvL0AbEv);
                Mmad(pvL0CTensor[pvL0COff],
                     pvL0ATensor[pvL0AOff].ReinterpretCast<QUANT_T>(),
                     pvL0BTensor[pvL0BOff].ReinterpretCast<QUANT_T>(),
                     ((f20 & 1U) != 0U) ? mmPVInit : mmPVAcc);
                SetFlag<HardEvent::M_MTE1>(pvL0AbEv);
                if (unlikely((f20 & 2U) != 0U)) {
                    SetFlag<HardEvent::M_FIX>(pvL0CEv);
                    WaitFlag<HardEvent::M_FIX>(pvL0CEv);
                    Fixpipe<COMPUTE_T, COMPUTE_T, CFG_ROW_MAJOR_UB>(mm2ResUB, pvL0CTensor[pvL0COff], fp2);
                    SetFlag<HardEvent::FIX_M>(pvL0CEv);
                    CrossCoreSetFlag<SM4, PIPE_FIX>(EV_C2_V2);
                    CrossCoreSetFlag<SM4, PIPE_FIX>(EV_C2_V2 + 16U);
                }
                SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + bV);

                // GMax transfer (f3)
                if (unlikely((f3 & 2U) != 0U)) {
                    const uint32_t tm3 = (f3 >> 3) & 3U;
                    const uint16_t gmEv = static_cast<uint16_t>(tm3 >> 1);
                    CrossCoreWaitFlag<SM4, PIPE_MTE1>(EV_GMAX_UB_TO_L1 + gmEv);
                    CrossCoreWaitFlag<SM4, PIPE_MTE1>(EV_GMAX_UB_TO_L1 + gmEv + 16U);
                    LocalTensor<half> peerGMax = peerGlobalMaxUB[tm3 * 128U];
                    DataCopyL1ToUB<half, VEC0>(peerGMax, localGlobalMaxL1[tm3 * 256U], gmaxP);
                    DataCopyL1ToUB<half, VEC1>(peerGMax, localGlobalMaxL1[tm3 * 256U + L1_SINGLE_GLOBAL_MAX_SIZE], gmaxP);
                    CrossCoreSetFlag<SM4, PIPE_MTE1>(EV_GMAX_L1_TO_UB + gmEv);
                    CrossCoreSetFlag<SM4, PIPE_MTE1>(EV_GMAX_L1_TO_UB + gmEv + 16U);
                    if (tm3 == 3U) {
                        CrossCoreSetFlag<SM4, PIPE_MTE1>(EV_UB_L1);
                        CrossCoreSetFlag<SM4, PIPE_MTE1>(EV_UB_L1 + 16U);
                    }
                }

                // MM1 (QK) on bK, lp (Fixpipe c0 issued BEFORE Mmad c1 for M||FIX overlap)
                const uint32_t mm1Buf = (lp >> 1) & 1U;
                const uint32_t subBlk = lp & 1U;
                const uint16_t v1Ev = static_cast<uint16_t>((mm1Buf != 0U ? 10U : 9U) + (subBlk << 4));
                const uint32_t mm1Base = mm1Buf * 32768U;
                CrossCoreWaitFlag<SM4, PIPE_FIX>(v1Ev);
                WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + bK);
                WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + ab0);
                LoadData(qkL0ATensor[a0Off].ReinterpretCast<QUANT_T>(),
                         kvL1Tensor[kL1Off].ReinterpretCast<QUANT_T>(),
                         kvDescaleL1Tensor[kSL1Off], ldK0, ldKS0);
                SetFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + ab0);
                WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + ab1);
                LoadData(qkL0ATensor[a1Off].ReinterpretCast<QUANT_T>(),
                         kvL1Tensor[kL1Off].ReinterpretCast<QUANT_T>(),
                         kvDescaleL1Tensor[kSL1Off], ldK1, ldKS1);
                SetFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + ab1);

                WaitFlag<HardEvent::FIX_M>(QK_L0C_EVENT0 + c0);
                WaitFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + ab0);
                Mmad(qkL0CTensor[c0Off], qkL0ATensor[a0Off].ReinterpretCast<QUANT_T>(),
                     qkL0BTensor[b0Off].ReinterpretCast<QUANT_T>(), mmQKInit);
                Mmad(qkL0CTensor[c0Off], qkL0ATensor[a0Off].ReinterpretCast<QUANT_T>(),
                     qkL0BTensor[b1Off].ReinterpretCast<QUANT_T>(), mmQKAcc);
                SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + ab0);
                SetFlag<HardEvent::M_FIX>(QK_L0C_EVENT0 + c0);
                WaitFlag<HardEvent::M_FIX>(QK_L0C_EVENT0 + c0);
                Fixpipe<half, COMPUTE_T, CFG_ROW_MAJOR_UB>(
                    mm1ResUB[mm1Base], qkL0CTensor[c0Off], subBlk ? fp1Sub1 : fp1Sub0);
                SetFlag<HardEvent::FIX_M>(QK_L0C_EVENT0 + c0);

                WaitFlag<HardEvent::FIX_M>(QK_L0C_EVENT0 + c1);
                WaitFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + ab1);
                Mmad(qkL0CTensor[c1Off], qkL0ATensor[a1Off].ReinterpretCast<QUANT_T>(),
                     qkL0BTensor[b0Off].ReinterpretCast<QUANT_T>(), mmQKInit);
                Mmad(qkL0CTensor[c1Off], qkL0ATensor[a1Off].ReinterpretCast<QUANT_T>(),
                     qkL0BTensor[b1Off].ReinterpretCast<QUANT_T>(), mmQKAcc);
                SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + ab1);
                SetFlag<HardEvent::M_FIX>(QK_L0C_EVENT0 + c1);
                WaitFlag<HardEvent::M_FIX>(QK_L0C_EVENT0 + c1);
                Fixpipe<half, COMPUTE_T, CFG_ROW_MAJOR_UB>(
                    mm1ResUB[mm1Base + c1Mm1Off], qkL0CTensor[c1Off], subBlk ? fp1Sub1 : fp1Sub0);
                SetFlag<HardEvent::FIX_M>(QK_L0C_EVENT0 + c1);

                SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + bK);
                CrossCoreSetFlag<SM4, PIPE_FIX>(v1Ev);

                if (++r0 == 21U) { r0 = 0U; }
                if (++r3 == 21U) { r3 = 0U; }
                if (++r20 == 21U) { r20 = 0U; }
                if (++pr == 20U) { pr = 0U; }
                ++lp;
                ++s2LoopIdx;
            }

            kvBufId = kvBuf;
            lastPaBIdx_ = 0xFFFFFFFFU;
            ring0 = r0;
            ring3 = r3;
            ring20 = r20;
            pRing = pr;
            loopCount = lp;
            tileLoopIdx = tLoop;
            tileMaxIdx = tMax;
            pscaleNum = pScale;
        }
    }

    __aicore__ inline void CopyGMaxL1ToUb(const RunInfo &runInfo)
    {
        LocalTensor<half> localGlobalMax0 = localGlobalMaxL1[runInfo.tileMaxIdx * 256];
        LocalTensor<half> localGlobalMax1 = localGlobalMaxL1[runInfo.tileMaxIdx * 256 + L1_SINGLE_GLOBAL_MAX_SIZE];
        LocalTensor<half> peerGlobalMax = peerGlobalMaxUB[runInfo.tileMaxIdx * 128];

        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = 8;
        intriParams.srcGap = 0;
        intriParams.dstGap = 0;

        DataCopyL1ToUB<half, VEC0>(peerGlobalMax, localGlobalMax0, intriParams);
        DataCopyL1ToUB<half, VEC1>(peerGlobalMax, localGlobalMax1, intriParams);
    }

private:
    __aicore__ inline void AllocEventID()
    {
        SetFlag<HardEvent::MTE1_MTE2>(Q_RES_EVENT);
        SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0);
        SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT1);
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0);
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT1);
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT2);
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT3);

        SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0);
        SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT1);
        SetFlag<HardEvent::M_MTE1>(PV_L0AB_EVENT0);
        SetFlag<HardEvent::M_MTE1>(PV_L0AB_EVENT1);

        SetFlag<HardEvent::FIX_M>(QK_L0C_EVENT0);
        SetFlag<HardEvent::FIX_M>(QK_L0C_EVENT1);
        SetFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
    }

    __aicore__ inline void FreeEventID()
    {
        WaitFlag<HardEvent::MTE1_MTE2>(Q_RES_EVENT);
        WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT1);
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT1);
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT2);
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT3);

        WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0);
        WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT1);
        WaitFlag<HardEvent::M_MTE1>(PV_L0AB_EVENT0);
        WaitFlag<HardEvent::M_MTE1>(PV_L0AB_EVENT1);

        WaitFlag<HardEvent::FIX_M>(QK_L0C_EVENT0);
        WaitFlag<HardEvent::FIX_M>(QK_L0C_EVENT1);
        WaitFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
    }

    __aicore__ inline void InitQBuffer(uint32_t batchSize, uint32_t n2Size, uint32_t gSize, uint32_t qSeqSize,
                                       uint32_t headDim, const SeqLensTool<LAYOUT_Q, SEQLEN_T> &qSeqLensTool,
                                       FaGmTensor<DATA_T, Q_FORMAT, SEQLEN_T, Q_IS_TND> &qGmTensor, __gm__ uint8_t *gm)
    {
        qGmTensor.gmTensor.SetGlobalBuffer((__gm__ DATA_T *)gm);
        if constexpr (GmLayoutParams<Q_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_BNGSD) {
            qGmTensor.offsetCalculator.Init(batchSize, n2Size, gSize, qSeqSize, headDim, qSeqLensTool.seqUsedParser);
        } else if constexpr (GmLayoutParams<Q_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_TND) {
            qGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, qSeqLensTool.cuSeqLensParser);
        }
    }

    __aicore__ inline void InitQScaleBuffer(uint32_t batchSize, uint32_t n2Size, uint32_t gSize, uint32_t qSeqSize,
                                            uint32_t headDim, const SeqLensTool<LAYOUT_Q, SEQLEN_T> &qSeqLensTool,
                                            FaGmTensor<SCALE_T, Q_SCALE_FORMAT, SEQLEN_T, Q_IS_TND> &qScaleGmTensor,
                                            __gm__ uint8_t *gm)
    {
        qScaleGmTensor.gmTensor.SetGlobalBuffer((__gm__ SCALE_T *)gm);
        if constexpr (GmLayoutParams<Q_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_BNGSD) {
            qScaleGmTensor.offsetCalculator.Init(batchSize, n2Size, gSize, qSeqSize, headDim,
                                                 qSeqLensTool.seqUsedParser);
        } else if constexpr (GmLayoutParams<Q_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_TND) {
            qScaleGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, qSeqLensTool.cuSeqLensParser);
        } else if constexpr (GmLayoutParams<Q_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_NBSGD2) {
            qScaleGmTensor.offsetCalculator.Init(n2Size, batchSize, gSize, qSeqSize, headDim,
                                                 qSeqLensTool.seqUsedParser);
        }
    }

    __aicore__ inline void InitKVBuffer(uint32_t batchSize, uint32_t kvSeqSize, uint32_t n2Size,
                                        uint32_t kvCacheBlockSize, uint32_t headDim,
                                        const SeqLensTool<LAYOUT_KV, SEQLEN_T> &kvSeqLensTool,
                                        FaGmTensor<DATA_T, KV_FORMAT, SEQLEN_T, KV_IS_TND> &kvGmTensor,
                                        __gm__ uint8_t *gm, uint64_t bnStride = 0, uint64_t n2Stride = 0)
    {
        kvGmTensor.gmTensor.SetGlobalBuffer((__gm__ DATA_T *)gm);
        if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_BNBD) {
            kvGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, headDim, blockTableGm,
                                             constInfo.maxBlockNumPerBatch, bnStride, n2Stride);
        } else if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_NZ) {
            constexpr uint32_t d0 = 32U;
            uint32_t d1 = headDim / d0;
            kvGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, d1, d0, blockTableGm,
                                             constInfo.maxBlockNumPerBatch, bnStride, n2Stride);
        } else if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_BNSD) {
            kvGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim, kvSeqLensTool.seqUsedParser);
        } else if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_TND) {
            kvGmTensor.offsetCalculator.Init(n2Size, headDim, kvSeqLensTool.cuSeqLensParser);
        }
    }

    __aicore__ inline void InitKScaleBuffer(uint32_t batchSize, uint32_t kvSeqSize, uint32_t n2Size,
                                            uint32_t kvCacheBlockSize, uint32_t headDim,
                                            const SeqLensTool<LAYOUT_KV, SEQLEN_T> &kvSeqLensTool,
                                            FaGmTensor<SCALE_T, K_SCALE_FORMAT, SEQLEN_T, KV_IS_TND> &kScaleGmTensor,
                                            __gm__ uint8_t *gm, uint64_t bnStride = 0, uint64_t n2Stride = 0)
    {
        kScaleGmTensor.gmTensor.SetGlobalBuffer((__gm__ SCALE_T *)gm);
        if constexpr (GmLayoutParams<K_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_BNBD) {
            kScaleGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, headDim, blockTableGm,
                                                 constInfo.maxBlockNumPerBatch, bnStride, n2Stride);
        } else if constexpr (GmLayoutParams<K_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_K_SCALE_PA_NZ) {
            constexpr uint32_t d0 = 32U;
            uint32_t blockSize1 = kvCacheBlockSize / 32U * 2U; // Bs/16
            kScaleGmTensor.offsetCalculator.Init(n2Size, blockSize1, headDim / 2U, d0, blockTableGm,
                                                 constInfo.maxBlockNumPerBatch, bnStride, n2Stride);
        } else if constexpr (GmLayoutParams<K_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_BNSD) {
            kScaleGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim, kvSeqLensTool.seqUsedParser);
        } else if constexpr (GmLayoutParams<K_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_TND) {
            kScaleGmTensor.offsetCalculator.Init(n2Size, headDim, kvSeqLensTool.cuSeqLensParser);
        }
    }

    __aicore__ inline void InitVScaleBuffer(uint32_t batchSize, uint32_t kvSeqSize, uint32_t n2Size,
                                            uint32_t kvCacheBlockSize, uint32_t headDim,
                                            const SeqLensTool<LAYOUT_KV, SEQLEN_T> &kvSeqLensTool,
                                            FaGmTensor<SCALE_T, V_SCALE_FORMAT, SEQLEN_T, KV_IS_TND> &vScaleGmTensor,
                                            __gm__ uint8_t *gm, uint64_t bnStride = 0, uint64_t n2Stride = 0)
    {
        vScaleGmTensor.gmTensor.SetGlobalBuffer((__gm__ SCALE_T *)gm);
        if constexpr (GmLayoutParams<V_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_BNBD) {
            // V scale groups 64 tokens per row in PA layouts.
            vScaleGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize / 64U, headDim, blockTableGm,
                                                 constInfo.maxBlockNumPerBatch, bnStride, n2Stride);
        } else if constexpr (GmLayoutParams<V_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_NZ) {
            constexpr uint32_t d0 = 32U;
            uint32_t d1 = headDim / d0;
            vScaleGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize / 64U, d1, d0, blockTableGm,
                                                 constInfo.maxBlockNumPerBatch, bnStride, n2Stride);
        } else if constexpr (GmLayoutParams<V_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_BNSD) {
            vScaleGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim, kvSeqLensTool.seqUsedParser);
        } else if constexpr (GmLayoutParams<V_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_TND) {
            vScaleGmTensor.offsetCalculator.Init(n2Size, headDim, kvSeqLensTool.cuSeqLensParser);
        }
    }

    __aicore__ inline void InitL0BufferForReduceSumBoth()
    {
        uint32_t tmpBufId = (kvBufId + 3) % 4;
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + tmpBufId);

        InitConstValueParams<uint16_t> vL1InitParams(1, static_cast<uint16_t>(PV_L0A_SIZE / 32), 0, 0x6666);
        uint32_t l1BaseOffset = tmpBufId * (L1_KV_SIZE / sizeof(DATA_T));
        Fill(kvL1Tensor[l1BaseOffset].template ReinterpretCast<uint16_t>(), vL1InitParams);

        PipeBarrier<PIPE_MTE2>();

        InitConstValueParams<uint16_t> vScaleL1InitParams(1, static_cast<uint16_t>(V_SCALE_L0A_SIZE / 32), 0, 0x7d7d);
        uint32_t vScaleL1Offset = tmpBufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        Fill(kvDescaleL1Tensor[vScaleL1Offset].template ReinterpretCast<uint16_t>(), vScaleL1InitParams);

        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + tmpBufId);
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + tmpBufId);

        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = 0;
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = (128 + 16) / 16;
        loadData2DParamsA.kStep = 256 / 64;
        loadData2DParamsA.srcStride = loadData2DParamsA.mStep;
        loadData2DParamsA.dstStride = loadData2DParamsA.mStep;
        loadData2DParamsA.ifTranspose = false;

        LoadData2DMxParams loadData2DMXParamsA;
        loadData2DMXParamsA.xStartPosition = 0;
        loadData2DMXParamsA.yStartPosition = 0;
        loadData2DMXParamsA.xStep = (128 + 16) / 16;
        loadData2DMXParamsA.yStep = 256 / 64;
        loadData2DMXParamsA.srcStride = loadData2DMXParamsA.yStep;
        loadData2DMXParamsA.dstStride = loadData2DMXParamsA.yStep;

        for (uint32_t buf = 0; buf < PV_L0AB_BUFCNT; ++buf) {
            WaitFlag<HardEvent::M_MTE1>(PV_L0AB_EVENT0 + buf);
            uint32_t pvL0AOffset = buf * (PV_L0A_SIZE / sizeof(DATA_T));
            LoadData(pvL0ATensor[pvL0AOffset].ReinterpretCast<QUANT_T>(),
                     kvL1Tensor[l1BaseOffset].ReinterpretCast<QUANT_T>(), kvDescaleL1Tensor[vScaleL1Offset],
                     loadData2DParamsA, loadData2DMXParamsA);
            SetFlag<HardEvent::M_MTE1>(PV_L0AB_EVENT0 + buf);
        }
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + tmpBufId);
    }

    __aicore__ inline void ReloadL0ReduceSumForSlot(uint32_t slot)
    {
        InitConstValueParams<uint16_t> vL1InitParams(1, static_cast<uint16_t>(PV_L0A_SIZE / 32), 0, 0x6666);
        uint32_t l1BaseOffset = slot * (L1_KV_SIZE / sizeof(DATA_T));
        Fill(kvL1Tensor[l1BaseOffset].template ReinterpretCast<uint16_t>(), vL1InitParams);

        PipeBarrier<PIPE_MTE2>();

        InitConstValueParams<uint16_t> vScaleL1InitParams(1, static_cast<uint16_t>(V_SCALE_L0A_SIZE / 32), 0, 0x7d7d);
        uint32_t vScaleL1Offset = slot * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        Fill(kvDescaleL1Tensor[vScaleL1Offset].template ReinterpretCast<uint16_t>(), vScaleL1InitParams);

        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + slot);
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + slot);

        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = 0;
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = (128 + 16) / 16;
        loadData2DParamsA.kStep = 256 / 64;
        loadData2DParamsA.srcStride = loadData2DParamsA.mStep;
        loadData2DParamsA.dstStride = loadData2DParamsA.mStep;
        loadData2DParamsA.ifTranspose = false;

        LoadData2DMxParams loadData2DMXParamsA;
        loadData2DMXParamsA.xStartPosition = 0;
        loadData2DMXParamsA.yStartPosition = 0;
        loadData2DMXParamsA.xStep = (128 + 16) / 16;
        loadData2DMXParamsA.yStep = 256 / 64;
        loadData2DMXParamsA.srcStride = loadData2DMXParamsA.yStep;
        loadData2DMXParamsA.dstStride = loadData2DMXParamsA.yStep;

        WaitFlag<HardEvent::M_MTE1>(PV_L0AB_EVENT0 + pvL0abBufId);
        uint32_t pvL0AOffset = pvL0abBufId * (PV_L0A_SIZE / sizeof(DATA_T));
        LoadData(pvL0ATensor[pvL0AOffset].ReinterpretCast<QUANT_T>(),
                 kvL1Tensor[l1BaseOffset].ReinterpretCast<QUANT_T>(), kvDescaleL1Tensor[vScaleL1Offset],
                 loadData2DParamsA, loadData2DMXParamsA);
        SetFlag<HardEvent::M_MTE1>(PV_L0AB_EVENT0 + pvL0abBufId);
    }

    __aicore__ inline uint32_t GetStackedMOffset(const RunInfo &info) const
    {
        return AttentionCommon::Align(static_cast<uint32_t>(info.actMSize), 16U);
    }

    __aicore__ inline uint32_t GetQkNStride(const RunInfo &info) const
    {
        return (info.actMSize <= 64U) ? 64U : ((info.ActMSizeAlign128() + 31U) >> 5 << 5);
    }

    __aicore__ inline void CopyQGmToL1(const RunInfo &info)
    {
        uint64_t queryL1BaseOffset = qBufId * (L1_Q_SIZE / sizeof(DATA_T));
        uint32_t dstStride = GetQkNStride(info);
        // dSize是QUANT_T的元素数, 先转换为字节数, 再转成DATA_T的元素数
        FaL1Tensor<DATA_T, L1Format::NZ> l1Tensor{.tensor = qL1Tensor[queryL1BaseOffset], .rowCount = dstStride};

        GmCoord gmCoord{.bIdx = info.bIdx,
                        .n2Idx = info.n2Idx,
                        .gS1Idx = info.gS1Idx,
                        .dIdx = 0,
                        .gS1DealSize = info.actMSize,
                        .dDealSize = headDimInt8};
        copyQueryGmToL1(l1Tensor, queryGm, gmCoord);
        if (IsStackedDualQ(info)) {
            uint32_t mOffset = GetStackedMOffset(info);
            FaL1Tensor<DATA_T, L1Format::NZ> l1ResTensor{
                .tensor = qL1Tensor[queryL1BaseOffset + mOffset * 32U], .rowCount = dstStride};
            copyQueryResidualGmToL1(l1ResTensor, queryResidualGm, gmCoord);
        }
    }

    __aicore__ inline void CopyQResGmToL1(const RunInfo &info)
    {
        uint32_t dstStride = GetQkNStride(info);
        FaL1Tensor<DATA_T, L1Format::NZ> l1ResTensor{.tensor = qResL1Tensor, .rowCount = dstStride};
        GmCoord gmCoord{.bIdx = info.bIdx,
                        .n2Idx = info.n2Idx,
                        .gS1Idx = info.gS1Idx,
                        .dIdx = 0,
                        .gS1DealSize = info.actMSize,
                        .dDealSize = headDimInt8};
        copyQueryResidualGmToL1(l1ResTensor, queryResidualGm, gmCoord);
    }

    __aicore__ inline void CopyKAndScaleSlowFallback(
        const RunInfo &info, FaL1Tensor<DATA_T, L1Format::NZ> &l1K,
        FaL1Tensor<SCALE_T, L1Format::NZ> &l1KS, uint32_t dDealScale)
    {
        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2Size,
                          .dDealSize = headDimInt8};
        copyKvGmToL1(l1K, keyGm, gmCoord);
        gmCoord.dDealSize = dDealScale;
        copyKeyScaleGmToL1(l1KS, keyScaleGm, gmCoord);
    }

    __aicore__ inline void CopyKAndScaleGmToL1Buf(RunInfo &info, uint32_t bufId)
    {
        const uint32_t curActS2 = static_cast<uint32_t>(info.actSingleLoopS2Size);
        const uint32_t curS2Idx = info.s2Idx;
        const uint32_t curBIdx = info.bIdx;
        const uint32_t curN2Idx = info.n2Idx;
        const uint32_t s2Align = (curActS2 + 31U) & ~31U;
        const uint64_t l1BaseOffset = bufId * (L1_KV_SIZE / sizeof(DATA_T));
        const uint32_t scaleOffset = bufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        const uint32_t dDealScale = constInfo.dSize >> 5;
        FaL1Tensor<DATA_T, L1Format::NZ> l1K{.tensor = kvL1Tensor[l1BaseOffset], .rowCount = s2Align};
        FaL1Tensor<SCALE_T, L1Format::NZ> l1KS{.tensor = kvDescaleL1Tensor[scaleOffset], .rowCount = s2Align};

        if constexpr (KV_FORMAT == GmFormat::PA_NZ && K_SCALE_FORMAT == GmFormat::PA_NZ_K_SCALE) {
            if (likely(paIsPow2Bs_ && curN2Idx == 0U && curActS2 == 256U && constInfo.dSize == 128U && headDimInt8 == 64U)) {
                const uint32_t blkInBatch = curS2Idx >> paBsShift_;
                const uint32_t bsRow = curS2Idx & paBsMask_;
                if (likely((bsRow + 256U) <= paBsFull_ && (bsRow & 15U) == 0U)) {
                int32_t blockIdx;
                if (curBIdx == lastPaBIdx_ && blkInBatch == lastPaBlkInBatch_) {
                    blockIdx = lastPaBlockIdx_;
                } else {
                    blockIdx = keyGm.offsetCalculator.blockTableParser.GetBlockIdx(curBIdx, blkInBatch);
                    lastPaBIdx_ = curBIdx;
                    lastPaBlkInBatch_ = blkInBatch;
                    lastPaBlockIdx_ = blockIdx;
                }
                info.paBlockIdx = blockIdx;
                const uint64_t kOff = static_cast<uint64_t>(blockIdx) * paKStrideBn_ +
                                      static_cast<uint64_t>(bsRow) * paKStrideBs_;
                const uint64_t ksOff = static_cast<uint64_t>(blockIdx) * paKsStrideBn_ +
                                       static_cast<uint64_t>(bsRow >> 4) * paKsStrideBs1_;
                DataCopyParams kP;
                if (paBsFull_ == 256U) {
                    kP.blockCount = 1U;
                    kP.blockLen = 512U;
                    kP.srcStride = 0U;
                } else {
                    kP.blockCount = 2U;
                    kP.blockLen = 256U;
                    kP.srcStride = paBsFull_ - 256U;
                }
                kP.dstStride = 0U;
                DataCopy(l1K.tensor, keyGm.gmTensor[kOff], kP);
                DataCopyParams ksP;
                ksP.blockCount = 1U;
                ksP.blockLen = 32U;
                ksP.dstStride = 0U;
                ksP.srcStride = 0U;
                DataCopy(l1KS.tensor, keyScaleGm.gmTensor[ksOff], ksP);
                return;
                }
            }
            uint32_t bsFull = static_cast<uint32_t>(keyGm.offsetCalculator.GetBlockSize());
            uint32_t blkInBatch = 0U;
            uint32_t bsRow = 0U;
            keyGm.offsetCalculator.CalcBlockAndRow(curS2Idx, blkInBatch, bsRow);
            if (likely((bsRow + curActS2) <= bsFull)) {
                int32_t blockIdx = keyGm.offsetCalculator.blockTableParser.GetBlockIdx(curBIdx, blkInBatch);
                info.paBlockIdx = blockIdx;
                copyKvGmToL1.CopySinglePaNzBlock(l1K, keyGm, blockIdx, curN2Idx, bsRow, bsFull,
                                                 curActS2, headDimInt8);
                copyKeyScaleGmToL1.CopySinglePaNzBlock(l1KS, keyScaleGm, blockIdx, curN2Idx, bsRow,
                                                       curActS2, dDealScale);
                return;
            }
        }
        info.paBlockIdx = -1;
        CopyKAndScaleSlowFallback(info, l1K, l1KS, dDealScale);
    }

    __aicore__ inline void CopyVAndScaleSlowFallback(
        const RunInfo &info, FaL1Tensor<DATA_T, L1Format::NZ> &l1V,
        FaL1Tensor<SCALE_T, L1Format::NZ> &l1VS, uint32_t vsIdx, uint32_t vsDeal)
    {
        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2Size,
                          .dDealSize = headDimInt8};
        copyKvGmToL1(l1V, valueGm, gmCoord);
        GmKvCoord vsCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = vsIdx,
                          .dIdx = 0,
                          .s2DealSize = vsDeal,
                          .dDealSize = constInfo.dSize << 1};
        copyValueScaleGmToL1(l1VS, valueScaleGm, vsCoord);
    }

    __aicore__ inline void CopyVAndScaleGmToL1(const RunInfo &info, uint32_t s2Align64)
    {
        CopyVAndScaleGmToL1Buf(info, s2Align64, kvBufId);
    }

    __aicore__ inline void CopyVAndScaleGmToL1Buf(const RunInfo &info, uint32_t s2Align64, uint32_t bufId)
    {
        const uint32_t curActS2 = static_cast<uint32_t>(info.actSingleLoopS2Size);
        const uint32_t curS2Idx = info.s2Idx;
        const uint32_t curBIdx = info.bIdx;
        const uint32_t curN2Idx = info.n2Idx;
        const uint64_t l1BaseOffset = bufId * (L1_KV_SIZE / sizeof(DATA_T));
        const uint32_t scaleOffset = bufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        const uint32_t vsDeal = s2Align64 >> 6;
        const uint32_t vsIdx = curS2Idx >> 6;
        FaL1Tensor<DATA_T, L1Format::NZ> l1V{.tensor = kvL1Tensor[l1BaseOffset], .rowCount = s2Align64};
        FaL1Tensor<SCALE_T, L1Format::NZ> l1VS{.tensor = kvDescaleL1Tensor[scaleOffset], .rowCount = vsDeal};

        if constexpr (KV_FORMAT == GmFormat::PA_NZ && V_SCALE_FORMAT == GmFormat::PA_NZ) {
            if (likely(paIsPow2Bs_ && curN2Idx == 0U && curActS2 == 256U && constInfo.dSize == 128U &&
                       headDimInt8 == 64U && info.paBlockIdx >= 0)) {
                const uint32_t bsRow = curS2Idx & paBsMask_;
                if (likely((bsRow + 256U) <= paBsFull_ && (bsRow & 63U) == 0U)) {
                const uint32_t vsBsRow = bsRow >> 6;
                const int32_t blockIdx = info.paBlockIdx;
                const uint64_t vOff = static_cast<uint64_t>(blockIdx) * paVStrideBn_ +
                                      static_cast<uint64_t>(bsRow) * paVStrideBs_;
                const uint64_t vsOff = static_cast<uint64_t>(blockIdx) * paVsStrideBn_ +
                                       static_cast<uint64_t>(vsBsRow) * paVsStrideBs_;
                DataCopyParams vP;
                if (paBsFull_ == 256U) {
                    vP.blockCount = 1U;
                    vP.blockLen = 512U;
                    vP.srcStride = 0U;
                } else {
                    vP.blockCount = 2U;
                    vP.blockLen = 256U;
                    vP.srcStride = paBsFull_ - 256U;
                }
                vP.dstStride = 0U;
                DataCopy(l1V.tensor, valueGm.gmTensor[vOff], vP);
                DataCopyParams vsP;
                if (paVsBsFull_ == 4U) {
                    vsP.blockCount = 1U;
                    vsP.blockLen = 32U;
                    vsP.srcStride = 0U;
                } else {
                    vsP.blockCount = 8U;
                    vsP.blockLen = 4U;
                    vsP.srcStride = paVsBsFull_ - 4U;
                }
                vsP.dstStride = 0U;
                DataCopy(l1VS.tensor, valueScaleGm.gmTensor[vsOff], vsP);
                return;
                }
            }
            uint32_t bsFull = static_cast<uint32_t>(valueGm.offsetCalculator.GetBlockSize());
            uint32_t blkInBatch = 0U;
            uint32_t bsRow = 0U;
            valueGm.offsetCalculator.CalcBlockAndRow(curS2Idx, blkInBatch, bsRow);
            uint32_t vsBsFull = static_cast<uint32_t>(valueScaleGm.offsetCalculator.GetBlockSize());
            uint32_t vsBlkInBatch = 0U;
            uint32_t vsBsRow = 0U;
            if (likely(vsBsFull == (bsFull >> 6))) {
                vsBlkInBatch = blkInBatch;
                vsBsRow = bsRow >> 6;
            } else {
                valueScaleGm.offsetCalculator.CalcBlockAndRow(vsIdx, vsBlkInBatch, vsBsRow);
            }
            if (likely((bsRow + curActS2) <= bsFull && (vsBsRow + vsDeal) <= vsBsFull &&
                       blkInBatch == vsBlkInBatch)) {
                int32_t blockIdx = (likely(info.paBlockIdx >= 0))
                                       ? info.paBlockIdx
                                       : valueGm.offsetCalculator.blockTableParser.GetBlockIdx(curBIdx, blkInBatch);
                copyKvGmToL1.CopySinglePaNzBlock(l1V, valueGm, blockIdx, curN2Idx, bsRow, bsFull,
                                                 curActS2, headDimInt8);
                copyValueScaleGmToL1.CopySinglePaNzBlock(l1VS, valueScaleGm, blockIdx, curN2Idx, vsBsRow,
                                                         vsBsFull, vsDeal, constInfo.dSize << 1);
                return;
            }
        }
        CopyVAndScaleSlowFallback(info, l1V, l1VS, vsIdx, vsDeal);
    }

    __aicore__ inline uint64_t GetN2TgdQScaleOffset(const RunInfo &info, uint32_t dDealSize) const
    {
        uint64_t tBase = (LAYOUT_Q == QFA_LAYOUT::TND) ? qSeqLensTool.cuSeqLensParser.GetTBase(info.bIdx)
                                                       : static_cast<uint64_t>(info.bIdx) * constInfo.s1Size;
        uint64_t totalT = (LAYOUT_Q == QFA_LAYOUT::TND) ? constInfo.t1Size
                                                        : static_cast<uint64_t>(constInfo.bSize) * constInfo.s1Size;
        return ((static_cast<uint64_t>(info.n2Idx) * totalT + tBase) * constInfo.gSize + info.gS1Idx) * dDealSize;
    }

    // copy query scale with full s1g (stacked with residual scale when IsStackedDualQ)
    __aicore__ inline void CopyQScaleGmToL1(const RunInfo &info)
    {
        uint32_t offset = qBufId * (L1_Q_DESCALE_SIZE / sizeof(SCALE_T));
        uint32_t dstStride = GetQkNStride(info);
        uint32_t dDealSize = constInfo.dSize / MXFP_GROUP_SIZE;
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = qDescaleL1Tensor[offset], .rowCount = dstStride};

        if (constInfo.qDescaleIsN2TGD == 1U) {
            uint64_t gmOff0 = GetN2TgdQScaleOffset(info, dDealSize);
            CopySingleMXScaleDNToNZ(l1Tensor.tensor, queryScaleGm.gmTensor[gmOff0], dDealSize, info.actMSize,
                                    dDealSize, dDealSize);
            if (IsStackedDualQ(info)) {
                uint32_t mOffset = GetStackedMOffset(info);
                CopySingleMXScaleDNToNZ(qDescaleL1Tensor[offset + mOffset * 4U],
                                        queryResidualScaleGm.gmTensor[gmOff0], dDealSize, info.actMSize, dDealSize,
                                        dDealSize);
            }
            return;
        }

        GmCoord gmCoord{.bIdx = info.bIdx,
                        .n2Idx = info.n2Idx,
                        .gS1Idx = info.gS1Idx,
                        .dIdx = 0,
                        .gS1DealSize = info.actMSize,
                        .dDealSize = dDealSize};
        __gm__ uint8_t *ws =
            qScaleWs + constInfo.aicIdx * QSCALE_WS_PER_CORE + qBufId * QSCALE_WS_SLOT_SIZE;
        copyQueryScaleGmToL1(l1Tensor, queryScaleGm, gmCoord, ws);
        if (IsStackedDualQ(info)) {
            uint32_t mOffset = GetStackedMOffset(info);
            FaL1Tensor<SCALE_T, L1Format::NZ> l1ResTensor{
                .tensor = qDescaleL1Tensor[offset + mOffset * 4U], .rowCount = dstStride};
            __gm__ uint8_t *wsRes =
                qScaleWs + constInfo.aicIdx * QSCALE_WS_PER_CORE + 2 * QSCALE_WS_SLOT_SIZE;
            copyQueryResidualScaleGmToL1(l1ResTensor, queryResidualScaleGm, gmCoord, wsRes);
        }
    }

    __aicore__ inline void CopyQResScaleGmToL1(const RunInfo &info)
    {
        uint32_t dstStride = GetQkNStride(info);
        uint32_t dDealSize = constInfo.dSize / MXFP_GROUP_SIZE;
        if (constInfo.qDescaleIsN2TGD == 1U) {
            uint64_t gmOff0 = GetN2TgdQScaleOffset(info, dDealSize);
            CopySingleMXScaleDNToNZ(qResDescaleL1Tensor, queryResidualScaleGm.gmTensor[gmOff0], dDealSize,
                                    info.actMSize, dDealSize, dDealSize);
            return;
        }
        FaL1Tensor<SCALE_T, L1Format::NZ> l1ResTensor{.tensor = qResDescaleL1Tensor, .rowCount = dstStride};
        GmCoord gmCoord{.bIdx = info.bIdx,
                        .n2Idx = info.n2Idx,
                        .gS1Idx = info.gS1Idx,
                        .dIdx = 0,
                        .gS1DealSize = info.actMSize,
                        .dDealSize = dDealSize};
        __gm__ uint8_t *wsRes =
            qScaleWs + constInfo.aicIdx * QSCALE_WS_PER_CORE + 2 * QSCALE_WS_SLOT_SIZE;
        copyQueryResidualScaleGmToL1(l1ResTensor, queryResidualScaleGm, gmCoord, wsRes);
    }

    // copy key scale with full s2
    __aicore__ inline void CopyKScaleGmToL1(const RunInfo &info)
    {
        uint32_t offset = kvBufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        uint32_t dstStride = info.ActSingleLoopS2SizeAlign();
        uint32_t dDealSize = constInfo.dSize / MXFP_GROUP_SIZE;
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = kvDescaleL1Tensor[offset], .rowCount = dstStride};

        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2Size,
                          .dDealSize = dDealSize};
        copyKeyScaleGmToL1(l1Tensor, keyScaleGm, gmCoord);
    }

    __aicore__ inline void LoadQToL0(const RunInfo &info)
    {
        uint32_t qkN = GetQkNStride(info);
        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = 0;
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = qkN / 16;
        loadData2DParamsA.kStep = (constInfo.dSize >> QUANT_BLOCK_ELEM_SHIFT);
        loadData2DParamsA.srcStride = loadData2DParamsA.mStep;
        loadData2DParamsA.dstStride = loadData2DParamsA.mStep;
        loadData2DParamsA.ifTranspose = false;

        LoadData2DMxParams loadData2DMxParamsA;
        loadData2DMxParamsA.xStartPosition = 0;
        loadData2DMxParamsA.yStartPosition = 0;
        loadData2DMxParamsA.xStep = qkN / 16;
        loadData2DMxParamsA.yStep = loadData2DParamsA.kStep;
        loadData2DMxParamsA.srcStride = loadData2DMxParamsA.yStep;
        loadData2DMxParamsA.dstStride = loadData2DMxParamsA.yStep;

        uint32_t qkL0Offset = qkL0abBufId * (QK_L0B_SIZE / sizeof(DATA_T));
        uint32_t qL1Offset = qBufId * (L1_Q_SIZE / sizeof(DATA_T));
        uint32_t qScaleL1Offset = qBufId * (L1_Q_DESCALE_SIZE / sizeof(SCALE_T));
        LoadData(qkL0BTensor[qkL0Offset].ReinterpretCast<QUANT_T>(), qL1Tensor[qL1Offset].ReinterpretCast<QUANT_T>(),
                 qDescaleL1Tensor[qScaleL1Offset], loadData2DParamsA, loadData2DMxParamsA);
    }

    __aicore__ inline void LoadQToL0Slot(const RunInfo &info, uint32_t bSlot)
    {
        uint32_t qkN = GetQkNStride(info);
        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = 0;
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = qkN >> 4;
        loadData2DParamsA.kStep = (constInfo.dSize >> QUANT_BLOCK_ELEM_SHIFT);
        loadData2DParamsA.srcStride = loadData2DParamsA.mStep;
        loadData2DParamsA.dstStride = loadData2DParamsA.mStep;
        loadData2DParamsA.ifTranspose = false;

        LoadData2DMxParams loadData2DMxParamsA;
        loadData2DMxParamsA.xStartPosition = 0;
        loadData2DMxParamsA.yStartPosition = 0;
        loadData2DMxParamsA.xStep = qkN >> 4;
        loadData2DMxParamsA.yStep = loadData2DParamsA.kStep;
        loadData2DMxParamsA.srcStride = loadData2DMxParamsA.yStep;
        loadData2DMxParamsA.dstStride = loadData2DMxParamsA.yStep;

        uint32_t qkL0Offset = bSlot * (QK_L0B_SIZE / sizeof(DATA_T));
        uint32_t qL1Offset = qBufId * (L1_Q_SIZE / sizeof(DATA_T));
        uint32_t qScaleL1Offset = qBufId * (L1_Q_DESCALE_SIZE / sizeof(SCALE_T));
        LoadData(qkL0BTensor[qkL0Offset].ReinterpretCast<QUANT_T>(), qL1Tensor[qL1Offset].ReinterpretCast<QUANT_T>(),
                 qDescaleL1Tensor[qScaleL1Offset], loadData2DParamsA, loadData2DMxParamsA);
    }

    __aicore__ inline void LoadQResToL0Slot(const RunInfo &info, uint32_t bSlot)
    {
        uint32_t qkN = GetQkNStride(info);
        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = 0;
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = qkN >> 4;
        loadData2DParamsA.kStep = (constInfo.dSize >> QUANT_BLOCK_ELEM_SHIFT);
        loadData2DParamsA.srcStride = loadData2DParamsA.mStep;
        loadData2DParamsA.dstStride = loadData2DParamsA.mStep;
        loadData2DParamsA.ifTranspose = false;

        LoadData2DMxParams loadData2DMxParamsA;
        loadData2DMxParamsA.xStartPosition = 0;
        loadData2DMxParamsA.yStartPosition = 0;
        loadData2DMxParamsA.xStep = qkN >> 4;
        loadData2DMxParamsA.yStep = loadData2DParamsA.kStep;
        loadData2DMxParamsA.srcStride = loadData2DMxParamsA.yStep;
        loadData2DMxParamsA.dstStride = loadData2DMxParamsA.yStep;

        uint32_t qkL0Offset = bSlot * (QK_L0B_SIZE / sizeof(DATA_T));
        LoadData(qkL0BTensor[qkL0Offset].ReinterpretCast<QUANT_T>(), qResL1Tensor.ReinterpretCast<QUANT_T>(),
                 qResDescaleL1Tensor, loadData2DParamsA, loadData2DMxParamsA);
    }

    __aicore__ inline void LoadKToL0(const RunInfo &info, uint32_t subLoop, uint32_t actS2SizeAlign)
    {
        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = subLoop * (QK_L0_S2_SPLIT_SIZE / 16);
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = actS2SizeAlign / 16;
        loadData2DParamsA.kStep = (constInfo.dSize >> QUANT_BLOCK_ELEM_SHIFT);
        loadData2DParamsA.srcStride = info.ActSingleLoopS2SizeAlign() >> 4;
        loadData2DParamsA.dstStride = actS2SizeAlign / 16;
        loadData2DParamsA.ifTranspose = false;

        LoadData2DMxParams loadData2DMxParamsA;
        loadData2DMxParamsA.xStartPosition = subLoop * (QK_L0_S2_SPLIT_SIZE / 16);
        loadData2DMxParamsA.yStartPosition = 0;
        loadData2DMxParamsA.xStep = actS2SizeAlign / 16;
        loadData2DMxParamsA.yStep = loadData2DParamsA.kStep;
        loadData2DMxParamsA.srcStride = loadData2DMxParamsA.yStep;
        loadData2DMxParamsA.dstStride = loadData2DMxParamsA.yStep;

        uint32_t qkL0Offset = qkL0abBufId * (QK_L0B_SIZE / sizeof(DATA_T));
        uint32_t kvL1Offset = kvBufId * (L1_KV_SIZE / sizeof(DATA_T));
        uint32_t kvScaleL1Offset = kvBufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        LoadData(qkL0ATensor[qkL0Offset].ReinterpretCast<QUANT_T>(), kvL1Tensor[kvL1Offset].ReinterpretCast<QUANT_T>(),
                 kvDescaleL1Tensor[kvScaleL1Offset], loadData2DParamsA, loadData2DMxParamsA);
    }

    __aicore__ inline void MatmulQK(const RunInfo &info, uint32_t actS2Size, bool initC = true)
    {
        MmadParams mmadParams;
        mmadParams.m = actS2Size;
        mmadParams.n = GetQkNStride(info);
        mmadParams.k = constInfo.dSize;
        mmadParams.cmatrixInitVal = initC;
        mmadParams.cmatrixSource = false;
        mmadParams.disableGemv = true;
        uint32_t qkL0AOffset = qkL0abBufId * (QK_L0A_SIZE / sizeof(DATA_T));
        uint32_t qkL0BOffset = qkL0abBufId * (QK_L0B_SIZE / sizeof(DATA_T));
        uint32_t qkL0COffset = qkL0cBufId * (QK_L0C_SIZE / sizeof(COMPUTE_T));
        Mmad(qkL0CTensor[qkL0COffset], qkL0ATensor[qkL0AOffset].ReinterpretCast<QUANT_T>(),
             qkL0BTensor[qkL0BOffset].ReinterpretCast<QUANT_T>(), mmadParams);
    }

    __aicore__ inline void MatmulQKWithBSlot(const RunInfo &info, uint32_t actS2Size, uint32_t bSlot, bool initC = true)
    {
        MmadParams mmadParams;
        mmadParams.m = actS2Size;
        mmadParams.n = GetQkNStride(info);
        mmadParams.k = constInfo.dSize;
        mmadParams.cmatrixInitVal = initC;
        mmadParams.cmatrixSource = false;
        mmadParams.disableGemv = true;
        uint32_t qkL0AOffset = qkL0abBufId * (QK_L0A_SIZE / sizeof(DATA_T));
        uint32_t qkL0BOffset = bSlot * (QK_L0B_SIZE / sizeof(DATA_T));
        uint32_t qkL0COffset = qkL0cBufId * (QK_L0C_SIZE / sizeof(COMPUTE_T));
        Mmad(qkL0CTensor[qkL0COffset], qkL0ATensor[qkL0AOffset].ReinterpretCast<QUANT_T>(),
             qkL0BTensor[qkL0BOffset].ReinterpretCast<QUANT_T>(), mmadParams);
    }

    __aicore__ inline void FixpipeMm1(const RunInfo &info, uint32_t subLoop, uint32_t actS2Size)
    {
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixpipeParams;
        uint32_t fixN = (info.actMSize <= 64U) ? 64U : ((info.ActMSizeAlign128() + 7U) >> 3 << 3);
        fixpipeParams.nSize = fixN;
        // 有效数据不足16行，只需输出部分行即可;L0C上的bmm1结果矩阵M方向的size大小必须是偶数
        fixpipeParams.mSize = (actS2Size + 1) >> 1 << 1;
        // L0C上matmul结果相邻连续数据片断间隔（前面一个数据块的头与后面数据块的头的间隔），单位为16 *sizeof(T)
        // 源NZ矩阵中相邻Z排布的起始地址偏移
        const bool usePacked64 = (info.actMSize <= 64U && info.actSingleLoopS2Size == 256U);
        const uint32_t dstStride = usePacked64 ? 64U : 128U;
        fixpipeParams.srcStride = ((actS2Size + 15) / 16) * 16;
        fixpipeParams.dstStride = dstStride; // mmResUb上两行之间的间隔，单位：element
        fixpipeParams.quantPre = QuantMode_t::F322F16;
        fixpipeParams.dualDstCtl = 0; // 双目标模式，按M维度拆分， M / 2 * N写入每个UB，M必须为2的倍数
        fixpipeParams.subBlockId = info.loop & 1U;

        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = (actS2Size + 1) >> 1 << 1;
        fixpipeParams.params.dstNdStride = dstStride;

        uint32_t qkL0COffset = qkL0cBufId * (QK_L0C_SIZE / sizeof(COMPUTE_T));
        uint32_t ubOffset = subLoop * QK_L0_S2_SPLIT_SIZE * dstStride;
        Fixpipe<half, COMPUTE_T, CFG_ROW_MAJOR_UB>(mm1ResUB[(((info.loop >> 1) & 1U) * 32768U) + ubOffset],
                                                   qkL0CTensor[qkL0COffset], fixpipeParams);
    }

    __aicore__ inline void CopyVScaleGmToL1(const RunInfo &info)
    {
        uint32_t offset = kvBufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = kvDescaleL1Tensor[offset],
                                                   .rowCount = info.ActSingleLoopS2SizeAlign64() / 64};

        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx / 64,
                          .dIdx = 0,
                          .s2DealSize = info.ActSingleLoopS2SizeAlign64() / 64,
                          .dDealSize = 2 * constInfo.dSize};

        copyValueScaleGmToL1(l1Tensor, valueScaleGm, gmCoord);
    }

    __aicore__ inline void LoadPToL0(const RunInfo &info)
    {
        uint32_t s2Align64 = info.ActSingleLoopS2SizeAlign64();
        uint32_t pvN = (info.actMSize <= 64U) ? 64U : 128U;
        LoadData2DParamsV2 loadData2DParamsB;
        loadData2DParamsB.mStartPosition = 0;
        loadData2DParamsB.kStartPosition = 0;
        loadData2DParamsB.mStep = (s2Align64 + 15U) >> 4;
        loadData2DParamsB.kStep = pvN / GetBlockElemCnt<QUANT_T>();

        loadData2DParamsB.srcStride = loadData2DParamsB.mStep;
        loadData2DParamsB.dstStride =
            AttentionCommon::Align(pvN, (uint32_t)GetBlockElemCnt<QUANT_T>()) >> 4;
        loadData2DParamsB.ifTranspose = true;

        LoadData2DMxParams load2DMxParamsB;
        load2DMxParamsB.xStartPosition = 0;
        load2DMxParamsB.yStartPosition = 0;
        load2DMxParamsB.xStep = pvN >> 4;
        load2DMxParamsB.yStep = (s2Align64 + 63U) >> 6;
        load2DMxParamsB.srcStride = 5;
        load2DMxParamsB.dstStride = load2DMxParamsB.yStep;

        uint32_t pvL0BOffset = pvL0abBufId * (PV_L0B_SIZE / sizeof(DATA_T));
        uint32_t pL1Offset = static_cast<uint32_t>(info.pBufIdx) * (L1_P_SIZE / sizeof(DATA_T));
        uint32_t pScaleL1Offset = static_cast<uint32_t>(info.pBufIdx) * (L1_P_DESCALE_SIZE / sizeof(SCALE_T));

        LoadData(pvL0BTensor[pvL0BOffset].ReinterpretCast<QUANT_T>(), pL1Tensor[pL1Offset].ReinterpretCast<QUANT_T>(),
                 pDescaleL1Tensor[pScaleL1Offset], loadData2DParamsB, load2DMxParamsB);
    }

    __aicore__ inline void LoadVToL0(const RunInfo &info)
    {
        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = 0;
        loadData2DParamsA.kStartPosition = 0;
        uint32_t s2Align64 = info.ActSingleLoopS2SizeAlign64();
        loadData2DParamsA.mStep = s2Align64 >> 4;
        loadData2DParamsA.kStep = (constInfo.dSize >> QUANT_BLOCK_ELEM_SHIFT);

        loadData2DParamsA.srcStride = s2Align64 >> 4;
        loadData2DParamsA.dstStride = ((constInfo.dSize + 15U) >> 4) + 1U;
        loadData2DParamsA.ifTranspose = true;

        LoadData2DMxParams load2DMxParamsA;
        load2DMxParamsA.xStartPosition = 0;
        load2DMxParamsA.yStartPosition = 0;
        load2DMxParamsA.xStep = (constInfo.dSize + 15U) >> 4;
        load2DMxParamsA.yStep =
            (s2Align64 + GetBlockElemCnt<QUANT_T>() - 1U) /
            GetBlockElemCnt<QUANT_T>(); // 2Byte分形的行数，64个V在S2方向上的元素一组对应一个2Byte分形
        load2DMxParamsA.srcStride = load2DMxParamsA.yStep;
        load2DMxParamsA.dstStride = load2DMxParamsA.yStep;

        uint32_t pvL0AOffset = pvL0abBufId * (PV_L0A_SIZE / sizeof(DATA_T));
        uint32_t kvL1Offset = kvBufId * (L1_KV_SIZE / sizeof(DATA_T));
        uint32_t vScaleL1Offset = kvBufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        LoadData(pvL0ATensor[pvL0AOffset].ReinterpretCast<QUANT_T>(), kvL1Tensor[kvL1Offset].ReinterpretCast<QUANT_T>(),
                 kvDescaleL1Tensor[vScaleL1Offset], loadData2DParamsA, load2DMxParamsA);
    }

    __aicore__ inline void MatmulPV(const RunInfo &info)
    {
        uint32_t pvN = (info.actMSize <= 64U) ? 64U : info.ActMSizeAlign128();
        MmadParams mmadParams;
        mmadParams.m = constInfo.dSize + 16;
        mmadParams.n = pvN;
        mmadParams.k = info.ActSingleLoopS2SizeAlign64();
        mmadParams.cmatrixInitVal = info.isC2Sync;
        mmadParams.cmatrixSource = false;
        mmadParams.disableGemv = true;
        uint32_t pvL0AOffset = pvL0abBufId * (PV_L0A_SIZE / sizeof(DATA_T));
        uint32_t pvL0BOffset = pvL0abBufId * (PV_L0B_SIZE / sizeof(DATA_T));
        uint32_t pvL0COffset = pvL0cBufId * (PV_L0C_SIZE / sizeof(COMPUTE_T));
        Mmad(pvL0CTensor[pvL0COffset], pvL0ATensor[pvL0AOffset].ReinterpretCast<QUANT_T>(),
             pvL0BTensor[pvL0BOffset].ReinterpretCast<QUANT_T>(), mmadParams);
    }

    __aicore__ inline void FixpipeMm2(const RunInfo &info)
    {
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixpipeParams;
        if (info.actMSize <= 64U) {
            fixpipeParams.nSize = 64U;
            fixpipeParams.dualDstCtl = 0; // Narrow-N PV: single write to VEC0 (33 KB instead of 66 KB).
            fixpipeParams.subBlockId = 0;
        } else {
            fixpipeParams.nSize = (info.ActMSizeAlign128() + 7U) >> 3 << 3;
            fixpipeParams.dualDstCtl = 2; // 双目标模式，按N维度拆分
        }
        fixpipeParams.mSize = constInfo.dSize + 1;
        fixpipeParams.srcStride = constInfo.dSize + 16;
        fixpipeParams.dstStride = 64; // mmResUb上两行之间的间隔，单位：element
        fixpipeParams.quantPre = QuantMode_t::NoQuant;

        uint32_t pvL0COffset = pvL0cBufId * (QK_L0C_SIZE / sizeof(COMPUTE_T));
        Fixpipe<COMPUTE_T, COMPUTE_T, CFG_ROW_MAJOR_UB>(mm2ResUB, pvL0CTensor[pvL0COffset], fixpipeParams);
    }
};

} // namespace QFA_KERNEL
#endif
