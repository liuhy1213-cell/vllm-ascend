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
 * \file quant_flash_attn_block_vector_dn.h
 * \brief
 */
#ifndef QUANT_FLASH_ATTN_BLOCK_VECTOR_DN_H_
#define QUANT_FLASH_ATTN_BLOCK_VECTOR_DN_H_

#include "vf/vf_softmax_dn_cast_nz_mxfp4_qs128_kvs256.h"
#include "vf/vf_softmax_dn_cast_nz_mxfp4_align_qs128_kvs32.h"
#include "vf/vf_softmax_dn_cast_nz_mxfp4_align_qs128_kvs32_multi.h"
#include "vf/vf_nd2nz_indexes_dn_mxfp4.h"
#include "vf/vf_computeScale_dn_mxfp4.h"
#include "vf/vf_updateScale_dn_mxfp4.h"
#include "vf/vf_attenOut_dn_mxfp4.h"
#include "vf/vf_onlyUpdateScale_dn_mxfp4.h"
#include "vf/vf_mm1_res_pre_padding_align_kvs32_multi.h"
#include "vf/vf_lse_dn_mxfp4.h"
#include "vf/vf_mask_dn_mxfp4.h"
#include "vf/vf_sink_dn_mxfp4.h"
#include "vf/vf_join_dual_q_mxfp4.h"

#include "quant_flash_attn_template_tiling_key.h"
#include "quant_flash_attn_common_def.h"
#include "../common/memcopy/fa_gm_tensor.h"
#include "../common/memcopy/fa_ub_tensor.h"
#include "../common/memcopy/copy_ub_to_gm.h"

using namespace AscendC;
using namespace AscendC::Impl::Detail;

namespace QFA_KERNEL {

template <QFA_LAYOUT LAYOUT_OUT>
__aicore__ inline constexpr GmFormat GetAttentionOutGmFormat()
{
    static_assert(
        (LAYOUT_OUT == QFA_LAYOUT::BSND) || (LAYOUT_OUT == QFA_LAYOUT::BNSD) || (LAYOUT_OUT == QFA_LAYOUT::TND),
        "Get OUT GmFormat fail, LAYOUT_OUT is incorrect");
    if constexpr (LAYOUT_OUT == QFA_LAYOUT::BSND) {
        return GmFormat::BSNGD;
    } else if constexpr (LAYOUT_OUT == QFA_LAYOUT::BNSD) {
        return GmFormat::BNGSD;
    } else if constexpr (LAYOUT_OUT == QFA_LAYOUT::TND) {
        return GmFormat::TNGD;
    }
}

template <QFA_LAYOUT LAYOUT_OUT>
__aicore__ inline constexpr UbFormat GetOutUbFormat()
{
    static_assert(
        (LAYOUT_OUT == QFA_LAYOUT::BNSD) || (LAYOUT_OUT == QFA_LAYOUT::BSND) || (LAYOUT_OUT == QFA_LAYOUT::TND),
        "Get OutAttention UB GmFormat fail, LAYOUT is incorrect");
    if constexpr (LAYOUT_OUT == QFA_LAYOUT::BSND || LAYOUT_OUT == QFA_LAYOUT::TND) {
        return UbFormat::S1G;
    } else if constexpr (LAYOUT_OUT == QFA_LAYOUT::BNSD) {
        return UbFormat::GS1;
    }
}

template <typename QFAT>
class QuantFlashAttnBlockVectorDn {
public:
    /* =================编译期常量的基本块信息================= */
    using OUT_T = typename QFAT::outputType;
    using SEQLEN_T = uint32_t;
    static constexpr bool SOFTMAX_DN = true;
    static constexpr bool PAGE_ATTENTION = QFAT::pageAttention;
    static constexpr bool HAS_MASK = QFAT::hasMask;

    static constexpr QFA_LAYOUT LAYOUT_Q = QFAT::qLayout;
    static constexpr QFA_LAYOUT LAYOUT_KV = QFAT::kvLayout;
    static constexpr QFA_LAYOUT LAYOUT_OUT = QFAT::outLayout;

private:
    // 初始化基础常量
    const ConstInfo &constInfo;
    const SeqLensTool<LAYOUT_Q, SEQLEN_T> &qSeqLensTool;
    const SeqLensTool<LAYOUT_KV, SEQLEN_T> &kvSeqLensTool;

    static constexpr uint16_t s1BaseSize = 128;
    static constexpr uint16_t s2BaseSize = 256;
    static constexpr uint32_t dBaseSize = 128;
    static constexpr uint32_t dVBaseSize = 128;

    static constexpr half MINNEG_VALUE = -65504;
    static constexpr uint32_t UPDATE_LEN_SIZE = 64;

    static constexpr uint32_t LOCAL_GROUP_MAX_SIZE = 128 * 128 / 32 * sizeof(half);
    static constexpr uint32_t LOCAL_GLOBAL_MAX_SIZE = 128 * sizeof(half);
    static constexpr uint32_t L1_SINGLE_GLOBAL_MAX_SIZE = 128;
    static constexpr uint32_t SINGLE_PSCALE_SPACE_SIZE = 32 * 5 * 8;
    static constexpr uint32_t SINGLE_GROUP_MAX_SPACE_SIZE = 4 * 128;

    static constexpr uint32_t mm1ResOffset = 32768U;
    static constexpr uint32_t ve1ResOffset = 256;

    // =================================UB Buffer=================================
    static constexpr uint32_t UB_S_SIZE = 128 * 256;
    static constexpr uint32_t UB_PV_SIZE = 128 * 64;
    static constexpr uint32_t UB_PSCALE_SIZE = 32 * 5 * 8;
    static constexpr uint32_t UB_ROWSUM_SIZE = 64;
    static constexpr uint32_t UB_P_SIZE = 64 * 256;
    static constexpr uint32_t UB_ATTENTIONOUT_SIZE = 128 * 64;
    static constexpr uint32_t UB_ATTENTIONTRANS_SIZE = 128 * 64 * 9 / 8;
    static constexpr uint32_t UB_MAX_SIZE = 128;
    static constexpr uint32_t UB_LOCALGROUPMAX_SIZE = 128 * 4;
    static constexpr uint32_t UB_UPDATE_SIZE = 64;
    static constexpr uint32_t UB_INDEX_SIZE = 256;
    // LSE: UpdatePScale (loop L+3) -> ComputeVec2 (loop L+20), max 17 loops apart.
    static constexpr uint32_t LSE_RING_SLOTS = 20;
    static constexpr uint32_t LSE_RING_ROW_CNT = 64;

    static constexpr uint32_t UB_S_BUFCNT = 2;
    static constexpr uint32_t UB_PV_BUFCNT = 1;
    static constexpr uint32_t UB_PSCALE_BUFCNT = 8;
    static constexpr uint32_t UB_ROWSUM_BUFCNT = 1;
    static constexpr uint32_t UB_P_BUFCNT = 2;
    static constexpr uint32_t UB_ATTENTIONOUT_BUFCNT = 1;
    static constexpr uint32_t UB_MAX_BUFCNT = 1;
    static constexpr uint32_t UB_PEER_MAX_BUFCNT = 4;
    static constexpr uint32_t UB_LOCALGLOBALMAX_BUFCNT = 4;
    static constexpr uint32_t UB_LOCALGROUPMAX_BUFCNT = 20;
    static constexpr uint32_t UB_UPDATE_BUFCNT = 4;
    static constexpr uint32_t UB_INDEX_BUFCNT = 4;
    static constexpr uint32_t UB_FD_BUFCNT = 8;
    static constexpr uint32_t INIT_OUTPUT_UB_BYTES =
        UB_S_SIZE * UB_S_BUFCNT * sizeof(half) + UB_PV_SIZE * UB_PV_BUFCNT * sizeof(float) +
        UB_ROWSUM_SIZE * UB_ROWSUM_BUFCNT * sizeof(float) + UB_ROWSUM_SIZE * UB_ROWSUM_BUFCNT * sizeof(float) +
        UB_P_SIZE * UB_P_BUFCNT * sizeof(uint8_t) + UB_ATTENTIONOUT_SIZE * UB_ATTENTIONOUT_BUFCNT * sizeof(float) +
        UB_MAX_SIZE * UB_MAX_BUFCNT * sizeof(half) + UB_MAX_SIZE * UB_MAX_BUFCNT * sizeof(half) +
        UB_LOCALGROUPMAX_SIZE * UB_LOCALGROUPMAX_BUFCNT * sizeof(half);

    LocalTensor<half> mm1ResUB;
    LocalTensor<float> mm2ResUB;
    LocalTensor<uint8_t> pscaleUB;
    LocalTensor<half> peerGlobalMaxUB;
    LocalTensor<uint8_t> vec1ResUB;
    LocalTensor<float> localRowsumUB;
    LocalTensor<float> attentionOutUB;
    LocalTensor<bfloat16_t> attentionTransUB;
    LocalTensor<float> globalRowsumUB;
    LocalTensor<half> localGroupMaxUB;
    LocalTensor<half> localGlobalMaxUB;
    LocalTensor<half> softmaxMaxUB;
    LocalTensor<float> updateScaleUB;
    LocalTensor<uint8_t> nd2nzIndexUB;
    LocalTensor<half> lseMaxRingUB;
    LocalTensor<half> sinkLaneUB;
    LocalTensor<float> sinkRowUB;
    GlobalTensor<float> sinkGm;
    bool sinkLaneValid = false;
    uint32_t sinkLaneN2 = 0;
    uint32_t sinkLaneGS1 = 0;
    uint32_t sinkLaneS1 = 0;
    uint32_t sinkLaneMSize = 0;

    LocalTensor<float> sumFDUB;
    LocalTensor<half> maxFDUB;

    // =================================L1 Buffer=================================
    static constexpr uint32_t L1_P_SIZE = 128 * 256 / 2;      // 16K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t L1_P_DESCALE_SIZE = 32 * 5 * 8; // 1.25K
    static constexpr uint32_t L1_P_BUFCNT = 20;

    LocalTensor<uint8_t> pL1Tensor;
    LocalTensor<uint8_t> pScaleL1;
    LocalTensor<half> localGlobalMaxL1;

    /* =====================GM变量==================== */

    static constexpr GmFormat OUT_FORMAT = GetAttentionOutGmFormat<LAYOUT_OUT>();

    // V2 attentionOut 变量
    static constexpr bool OUT_IS_TND = IS_TND<LAYOUT_OUT>();
    FaGmTensor<OUT_T, OUT_FORMAT, SEQLEN_T, OUT_IS_TND> outGmTensor;
    CopyAttenOutUbToGm<OUT_T, OUT_FORMAT, GetOutUbFormat<LAYOUT_OUT>()> AttenOutUbToGm;
    // LSE (float32, BNSD (B, N_q, S_phys))
    GlobalTensor<float> lseGmTensor;
    // Split-KV FlashDecode workspace tensors (when numSplits > 1).
    GlobalTensor<float> partialOutGm;
    GlobalTensor<float> partialMaxGm;
    GlobalTensor<float> partialSumGm;

    // 同步eventID
    static constexpr uint64_t SYNC_VEC1_RES_BUF0_FLAG = 0;
    static constexpr uint64_t SYNC_VEC1_RES_BUF1_FLAG = 1;
    static constexpr uint64_t SYNC_GMAX_UB_TO_L1_BUF0_FLAG = 2;
    static constexpr uint64_t SYNC_GMAX_UB_TO_L1_BUF1_FLAG = 3;
    static constexpr uint64_t SYNC_GMAX_UB_TO_L1_BUF2_FLAG = 4;
    static constexpr uint64_t SYNC_GMAX_UB_TO_L1_BUF3_FLAG = 5;
    static constexpr uint64_t SYNC_ATTN_BUF_FLAG = 6;
    static constexpr uint64_t SYNC_INIT_OUTPUT = 7;

public:
    // 初始化 Vec Block 层
    __aicore__ inline QuantFlashAttnBlockVectorDn(ConstInfo &constInfo, SeqLensTool<LAYOUT_Q, SEQLEN_T> &qSeqLensTool,
                                                  SeqLensTool<LAYOUT_KV, SEQLEN_T> &kvSeqLensTool)
        : constInfo(constInfo),
          qSeqLensTool(qSeqLensTool),
          kvSeqLensTool(kvSeqLensTool){};

    __aicore__ inline void InitInput(__gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxLse = nullptr,
                                     __gm__ uint8_t *learnableSink = nullptr)
    {
        // 初始化 attentionOut GM Buffer 及 GmTensor
        InitAttentionOutBuffer(constInfo.bSize, constInfo.n2Size, constInfo.gSize, constInfo.s1Size, constInfo.dSize,
                               qSeqLensTool, outGmTensor, attentionOut);
        if (constInfo.isSoftmaxLseEnable) {
            lseGmTensor.SetGlobalBuffer((__gm__ float *)softmaxLse);
        }
        if (constInfo.learnableSinkFlag && learnableSink != nullptr) {
            sinkGm.SetGlobalBuffer((__gm__ float *)learnableSink);
        }
    }

    __aicore__ inline void InitWorkspace(__gm__ uint8_t *userWs)
    {
        if (constInfo.numSplits > 1U && userWs != nullptr) {
            partialOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(userWs + constInfo.partialOutOffset));
            partialMaxGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(userWs + constInfo.partialMaxOffset));
            partialSumGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(userWs + constInfo.partialSumOffset));
        }
    }

    // 初始化 UB
    __aicore__ inline void InitTensors()
    {
        AllocEventID();

        // =================================L1 Tensor Init=================================
        uint32_t addrL1Start = 0; // 16K * 20 = 320K
        pL1Tensor = LocalTensor<uint8_t>(TPosition::A1, addrL1Start, L1_P_SIZE * L1_P_BUFCNT);
        addrL1Start += L1_P_SIZE * L1_P_BUFCNT;
        pScaleL1 = LocalTensor<uint8_t>(TPosition::A1, addrL1Start, L1_P_DESCALE_SIZE * L1_P_BUFCNT); // 1K * 20 = 20K

        localGlobalMaxL1 = LocalTensor<half>(TPosition::A1, 498 * 1024, 256);

        // =================================UB Tensor Init=================================
        uint32_t addrUBStart = 0;
        uint32_t addrUBReuseStart = 0;
        mm1ResUB = LocalTensor<half>(TPosition::VECCALC, addrUBStart, UB_S_SIZE * UB_S_BUFCNT);

        addrUBStart += UB_S_SIZE * UB_S_BUFCNT * sizeof(half);
        mm2ResUB = LocalTensor<float>(TPosition::VECCALC, addrUBStart, UB_PV_SIZE * UB_PV_BUFCNT);

        addrUBStart += UB_PV_SIZE * UB_PV_BUFCNT * sizeof(float);
        localRowsumUB = LocalTensor<float>(TPosition::VECCALC, addrUBStart, UB_ROWSUM_SIZE * UB_ROWSUM_BUFCNT);

        addrUBStart += UB_ROWSUM_SIZE * UB_ROWSUM_BUFCNT * sizeof(float);
        globalRowsumUB = LocalTensor<float>(TPosition::VECCALC, addrUBStart, UB_ROWSUM_SIZE * UB_ROWSUM_BUFCNT);

        addrUBStart += UB_ROWSUM_SIZE * UB_ROWSUM_BUFCNT * sizeof(float);
        vec1ResUB = LocalTensor<uint8_t>(TPosition::VECCALC, addrUBStart, UB_P_SIZE * UB_P_BUFCNT);

        addrUBReuseStart = addrUBStart;
        attentionTransUB = LocalTensor<bfloat16_t>(TPosition::VECCALC, addrUBReuseStart,
                                                   UB_ATTENTIONTRANS_SIZE * UB_ATTENTIONOUT_BUFCNT);

        addrUBReuseStart += UB_ATTENTIONTRANS_SIZE * UB_ATTENTIONOUT_BUFCNT * sizeof(bfloat16_t);
        pscaleUB = LocalTensor<uint8_t>(TPosition::VECCALC, addrUBReuseStart, UB_PSCALE_SIZE * UB_PSCALE_BUFCNT);

        addrUBReuseStart += UB_PSCALE_SIZE * UB_PSCALE_BUFCNT * sizeof(uint8_t);
        // FD-only scratch (sumFDUB + maxFDUB, 4KB) is unused by A4C4 (FD not implemented).
        sumFDUB = LocalTensor<float>(TPosition::VECCALC, addrUBReuseStart, UB_ROWSUM_SIZE * UB_FD_BUFCNT);

        addrUBReuseStart += UB_ROWSUM_SIZE * UB_FD_BUFCNT * sizeof(float);
        maxFDUB = LocalTensor<half>(TPosition::VECCALC, addrUBReuseStart, UB_MAX_SIZE * UB_FD_BUFCNT);

        addrUBStart += UB_P_SIZE * UB_P_BUFCNT * sizeof(uint8_t);
        attentionOutUB =
            LocalTensor<float>(TPosition::VECCALC, addrUBStart, UB_ATTENTIONOUT_SIZE * UB_ATTENTIONOUT_BUFCNT);

        addrUBStart += UB_ATTENTIONOUT_SIZE * UB_ATTENTIONOUT_BUFCNT * sizeof(float);
        peerGlobalMaxUB = LocalTensor<half>(TPosition::VECCALC, addrUBStart, UB_MAX_SIZE * UB_PEER_MAX_BUFCNT);

        addrUBStart += UB_MAX_SIZE * UB_PEER_MAX_BUFCNT * sizeof(half);
        softmaxMaxUB = LocalTensor<half>(TPosition::VECCALC, addrUBStart, UB_MAX_SIZE * UB_MAX_BUFCNT);

        addrUBStart += UB_MAX_SIZE * UB_MAX_BUFCNT * sizeof(half);
        localGroupMaxUB =
            LocalTensor<half>(TPosition::VECCALC, addrUBStart, UB_LOCALGROUPMAX_SIZE * UB_LOCALGROUPMAX_BUFCNT);

        addrUBStart += UB_LOCALGROUPMAX_SIZE * UB_LOCALGROUPMAX_BUFCNT * sizeof(half);
        localGlobalMaxUB = LocalTensor<half>(TPosition::VECCALC, addrUBStart, UB_MAX_SIZE * UB_LOCALGLOBALMAX_BUFCNT);

        addrUBStart += UB_MAX_SIZE * UB_LOCALGLOBALMAX_BUFCNT * sizeof(half);
        updateScaleUB = LocalTensor<float>(TPosition::VECCALC, addrUBStart, UB_UPDATE_SIZE * UB_UPDATE_BUFCNT);

        addrUBStart += UB_UPDATE_SIZE * UB_UPDATE_BUFCNT * sizeof(float);
        nd2nzIndexUB = LocalTensor<uint8_t>(TPosition::VECCALC, addrUBStart, UB_INDEX_SIZE * UB_INDEX_BUFCNT);

        addrUBStart += UB_INDEX_SIZE * UB_INDEX_BUFCNT;
        // Dedicated LSE K_new ring (persists across S2 loops; must not alias the
        // vec1ResUB reuse region written by every ComputeVec1) and sink scratch.
        uint32_t addrLseRingStart = addrUBStart;
        lseMaxRingUB = LocalTensor<half>(TPosition::VECCALC, addrLseRingStart, LSE_RING_SLOTS * LSE_RING_ROW_CNT);
        addrUBStart += LSE_RING_SLOTS * LSE_RING_ROW_CNT * sizeof(half);
        uint32_t addrSinkStart = addrUBStart;
        sinkLaneUB = LocalTensor<half>(TPosition::VECCALC, addrSinkStart, 128);
        sinkRowUB = LocalTensor<float>(TPosition::VECCALC, addrSinkStart + 128 * sizeof(half), 64);

        // ================================= Init Value =================================
        Duplicate<half>(mm1ResUB, static_cast<half>(0), 256U);
        PipeBarrier<PIPE_V>();
        Mxfp4Api::InitIndexesAndDuplicateCallVF<half>(nd2nzIndexUB, localGlobalMaxUB);
    }

    __aicore__ inline void ReleaseTensors() { FreeEventID(); }

    static __aicore__ inline int32_t ClampMaskBase(int64_t v)
    {
        if (v < -512) {
            return -512;
        }
        if (v > 512) {
            return 512;
        }
        return static_cast<int32_t>(v);
    }

    // Apply analytic causal/BAND mask to the MM1 result before the fused softmax.
    // Returns false when the entire tile is strictly inside the valid window (fast-path skip).
    __aicore__ inline bool ApplyMaskDn(const RunInfo &runInfo, uint32_t buffIdx)
    {
        if constexpr (!HAS_MASK) {
            return false;
        }
        uint32_t actS1 = static_cast<uint32_t>(runInfo.actS1Size);
        uint32_t actS2 = static_cast<uint32_t>(runInfo.actS2Size);
        uint16_t rows = static_cast<uint16_t>(runInfo.actSingleLoopS2Size);
        uint16_t actMSize = static_cast<uint16_t>(runInfo.actMSize);
        if (actS1 == 0 || actS2 == 0 || rows == 0 || actMSize == 0) {
            return false;
        }
        int64_t nextToken = static_cast<int64_t>(actS2) - static_cast<int64_t>(actS1);
        const bool isBand = (constInfo.sparseMode == 4U);
        constexpr int64_t kUnlimited = 2147483647LL;
        const bool rightUnlimited = isBand ? (constInfo.nextTokens >= kUnlimited) : true;
        const bool leftUnlimited = isBand ? (constInfo.preTokens >= kUnlimited) : true;
        int64_t s2Idx = static_cast<int64_t>(runInfo.s2Idx);
        int64_t minValidK = (s2Idx < static_cast<int64_t>(constInfo.kvSkipPrefix))
                                ? (static_cast<int64_t>(constInfo.kvSkipPrefix) - s2Idx)
                                : 0;
        int32_t minLeftMask = static_cast<int32_t>(minValidK) - 1;
        const bool isNoSparseMask = (constInfo.sparseMode == 0U);
        if constexpr (LAYOUT_Q == QFA_LAYOUT::BSND || LAYOUT_Q == QFA_LAYOUT::TND) {
            // S1G layout: M row m maps to s1 = m / gSize, g = m % gSize.
            uint32_t gSize = static_cast<uint32_t>(constInfo.gSize);
            uint32_t baseS1 = static_cast<uint32_t>(runInfo.gS1Idx) / gSize;
            uint32_t rem = static_cast<uint32_t>(runInfo.gS1Idx) % gSize;
            int64_t baseCausal = nextToken + static_cast<int64_t>(baseS1) - s2Idx;
            int64_t rightBase =
                isNoSparseMask ? 512 : (isBand ? (rightUnlimited ? 512 : (baseCausal + constInfo.nextTokens)) : baseCausal);
            int64_t leftBase = (isBand && !leftUnlimited) ? (baseCausal - constInfo.preTokens - 1) : -512;
            int64_t maxQ = static_cast<int64_t>((rem + actMSize - 1U) / gSize);
            if (minValidK == 0 && rightBase >= static_cast<int64_t>(rows) - 1 && (leftBase + maxQ) < 0) {
                return false;
            }
            LocalTensor<half> mm1 = mm1ResUB[buffIdx * mm1ResOffset];
            if (actMSize <= 64U && rows == s2BaseSize) {
                Mxfp4Api::ApplyMaskS1GVF<true>(mm1, rows, actMSize, ClampMaskBase(rightBase), ClampMaskBase(leftBase),
                                               static_cast<uint16_t>(rem), static_cast<uint16_t>(gSize), minLeftMask,
                                               nd2nzIndexUB[768]);
            } else {
                Mxfp4Api::ApplyMaskS1GVF<false>(mm1, rows, actMSize, ClampMaskBase(rightBase), ClampMaskBase(leftBase),
                                                static_cast<uint16_t>(rem), static_cast<uint16_t>(gSize), minLeftMask);
            }
            return true;
        }
        uint32_t s1Start = static_cast<uint32_t>(runInfo.gS1Idx % actS1);
        int64_t causal0 = nextToken + static_cast<int64_t>(s1Start) - s2Idx;
        int64_t rightBase0 = 0;
        if (isNoSparseMask) {
            rightBase0 = 512;
        } else if (isBand) {
            rightBase0 = rightUnlimited ? 512 : (causal0 + constInfo.nextTokens);
        } else {
            rightBase0 = causal0;
        }
        int64_t leftBase0 = (isBand && !leftUnlimited) ? (causal0 - constInfo.preTokens - 1) : -512;

        LocalTensor<half> mm1 = mm1ResUB[buffIdx * mm1ResOffset];
        if (actS1 < 128U) {
            int64_t smallRightBase = 0;
            if (isNoSparseMask || (isBand && rightUnlimited)) {
                smallRightBase = 512;
            } else {
                smallRightBase = nextToken - s2Idx + (isBand ? constInfo.nextTokens : 0);
            }
            int64_t smallLeftBase = (isBand && !leftUnlimited)
                                        ? (nextToken - s2Idx - constInfo.preTokens - 1)
                                        : -512;
            int64_t maxSmallQ = (actS1 > 0U) ? static_cast<int64_t>(actS1 - 1U) : 0;
            if (minValidK == 0 && smallRightBase >= static_cast<int64_t>(rows) - 1 &&
                (smallLeftBase + maxSmallQ) < 0) {
                return false;
            }
            if (actMSize <= 64U && rows == s2BaseSize) {
                Mxfp4Api::ApplyMaskDnVF<true, true>(mm1, rows, actMSize, 0, 0, 0, 0, 0, static_cast<uint16_t>(s1Start),
                                                    static_cast<uint16_t>(actS1), ClampMaskBase(smallRightBase),
                                                    ClampMaskBase(smallLeftBase), minLeftMask, nd2nzIndexUB[768]);
            } else {
                Mxfp4Api::ApplyMaskDnVF<true, false>(mm1, rows, actMSize, 0, 0, 0, 0, 0, static_cast<uint16_t>(s1Start),
                                                     static_cast<uint16_t>(actS1), ClampMaskBase(smallRightBase),
                                                     ClampMaskBase(smallLeftBase), minLeftMask);
            }
            return true;
        }

        bool crossing = (static_cast<uint64_t>(s1Start) + actMSize > actS1);
        if (minValidK == 0 && !crossing && rightBase0 >= static_cast<int64_t>(rows) - 1 &&
            (leftBase0 + static_cast<int64_t>(actMSize) - 1) < 0) {
            return false;
        }
        uint32_t boundary = crossing ? (actS1 - s1Start) : static_cast<uint32_t>(actMSize);
        int64_t causal1 = nextToken + static_cast<int64_t>(s1Start) - static_cast<int64_t>(actS1) - s2Idx;
        int64_t rightBase1 = 0;
        if (isNoSparseMask) {
            rightBase1 = 512;
        } else if (isBand) {
            rightBase1 = rightUnlimited ? 512 : (causal1 + constInfo.nextTokens);
        } else {
            rightBase1 = causal1;
        }
        int64_t leftBase1 = (isBand && !leftUnlimited) ? (causal1 - constInfo.preTokens - 1) : -512;
        if (actMSize <= 64U && rows == s2BaseSize) {
            Mxfp4Api::ApplyMaskDnVF<false, true>(mm1, rows, actMSize, ClampMaskBase(rightBase0), ClampMaskBase(rightBase1),
                                                 ClampMaskBase(leftBase0), ClampMaskBase(leftBase1), boundary, 0, 0, 0, 0,
                                                 minLeftMask, nd2nzIndexUB[768]);
        } else {
            Mxfp4Api::ApplyMaskDnVF<false, false>(mm1, rows, actMSize, ClampMaskBase(rightBase0), ClampMaskBase(rightBase1),
                                                  ClampMaskBase(leftBase0), ClampMaskBase(leftBase1), boundary, 0, 0, 0, 0,
                                                  minLeftMask);
        }
        return true;
    }

    __aicore__ inline void PrepareSinkLane(const RunInfo &runInfo)
    {
        if (!constInfo.learnableSinkFlag) {
            return;
        }
        uint32_t actS1 = static_cast<uint32_t>(runInfo.actS1Size);
        uint32_t actMSize = runInfo.actMSize;
        uint32_t n2 = runInfo.n2Idx;
        uint32_t baseGS1 = runInfo.gS1Idx;
        if (sinkLaneValid && sinkLaneN2 == n2 && sinkLaneGS1 == baseGS1 && sinkLaneS1 == actS1 &&
            sinkLaneMSize == actMSize) {
            return;
        }
        PipeBarrier<PIPE_ALL>();
        half lastVal = static_cast<half>(0);
        uint32_t lastG = 0xFFFFFFFFU;
        uint32_t gSize = constInfo.gSize;
        for (uint32_t j = 0; j < 128U; ++j) {
            half v = static_cast<half>(0);
            if (j < actMSize) {
                uint32_t g = 0U;
                if constexpr (LAYOUT_Q == QFA_LAYOUT::BSND || LAYOUT_Q == QFA_LAYOUT::TND) {
                    g = (baseGS1 + j) % gSize;
                } else {
                    g = (actS1 == 0U) ? 0U : ((baseGS1 + j) / actS1);
                }
                if (g >= gSize) {
                    g = gSize - 1U;
                }
                if (g != lastG) {
                    lastG = g;
                    lastVal = static_cast<half>(sinkGm.GetValue(n2 * gSize + g));
                }
                v = lastVal;
            }
            sinkLaneUB.SetValue(j, v);
        }
        PipeBarrier<PIPE_ALL>();
        sinkLaneValid = true;
        sinkLaneN2 = n2;
        sinkLaneGS1 = baseGS1;
        sinkLaneS1 = actS1;
        sinkLaneMSize = actMSize;
    }

    __aicore__ inline void AddSinkToRowsum(const RunInfo &runInfo, uint32_t rows)
    {
        if (!constInfo.learnableSinkFlag || rows == 0U) {
            return;
        }
        PipeBarrier<PIPE_ALL>();
        uint32_t slot = runInfo.pBufIdx;
        LocalTensor<half> maxUb = lseMaxRingUB[slot * LSE_RING_ROW_CNT];
        uint32_t actS1 = static_cast<uint32_t>(runInfo.actS1Size);
        uint32_t gSize = constInfo.gSize;
        uint32_t n2 = runInfo.n2Idx;
        uint64_t mStart =
            static_cast<uint64_t>(runInfo.gS1Idx) + static_cast<uint64_t>(constInfo.subBlockIdx) * 64ULL;
        for (uint32_t r = 0; r < rows; ++r) {
            uint64_t m = mStart + r;
            uint32_t g = 0U;
            if constexpr (LAYOUT_Q == QFA_LAYOUT::BSND || LAYOUT_Q == QFA_LAYOUT::TND) {
                g = static_cast<uint32_t>(m % gSize);
            } else {
                g = (actS1 == 0U) ? 0U : static_cast<uint32_t>(m / actS1);
            }
            if (g >= gSize) {
                g = gSize - 1U;
            }
            sinkRowUB.SetValue(r, sinkGm.GetValue(n2 * gSize + g));
        }
        PipeBarrier<PIPE_ALL>();
        Mxfp4Api::AddSinkTermVF(globalRowsumUB, maxUb, sinkRowUB, rows);
        PipeBarrier<PIPE_V>();
    }

    template <bool HAS_SINK, bool P_SCALE_ADAPT, bool NARROW_M64, bool CLIP_AVOID = false>
    __aicore__ inline void RunSoftmaxVec1(const RunInfo &runInfo, uint32_t buffIdx, const half pScaleThreshold,
                                          const half pScaleMinExpOffset)
    {
        if (unlikely(runInfo.isFirstS2Loop)) {
            if (likely(runInfo.actSingleLoopS2Size == s2BaseSize)) { // s2=256 softmax (128-lane independent on M)
                Mxfp4Api::softmaxWithGroupMaxQs128Kvs256CallVF<true, half, uint8_t, HAS_MASK, HAS_SINK, s2BaseSize,
                                                               s1BaseSize, P_SCALE_ADAPT, NARROW_M64, CLIP_AVOID>(
                    vec1ResUB[buffIdx * ve1ResOffset], mm1ResUB[buffIdx * mm1ResOffset],
                    GetLocalGrpMaxUbByLoopIdx(runInfo.loop), GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx),
                    nd2nzIndexUB, static_cast<half>(constInfo.scaleValue), pScaleThreshold, pScaleMinExpOffset,
                    sinkLaneUB);
            } else {
                // s2 padding 32 multi
                if (runInfo.actSingleLoopS2Size != runInfo.ActSingleLoopS2SizeAlign()) {
                    Mxfp4Api::Mm1ResPrePaddingAlignKvs32MultiCallVF<half>(
                        mm1ResUB[buffIdx * mm1ResOffset], static_cast<uint16_t>(runInfo.actSingleLoopS2Size),
                        static_cast<uint16_t>(runInfo.ActSingleLoopS2SizeAlign()));
                    PipeBarrier<PIPE_V>();
                }
                // softmax
                if (runInfo.ActSingleLoopS2SizeAlign() == AttentionCommon::BYTE_BLOCK) { // softmax_padding_32
                    Mxfp4Api::SoftmaxWithGroupMaxAlignQs128Kvs32CallVF<true, half, uint8_t, HAS_MASK, HAS_SINK,
                                                                       AttentionCommon::BYTE_BLOCK, s1BaseSize,
                                                                       CLIP_AVOID>(
                        vec1ResUB[buffIdx * ve1ResOffset], mm1ResUB[buffIdx * mm1ResOffset],
                        GetLocalGrpMaxUbByLoopIdx(runInfo.loop), GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx),
                        nd2nzIndexUB, static_cast<half>(constInfo.scaleValue), pScaleThreshold, pScaleMinExpOffset,
                        sinkLaneUB);
                } else { // softmax_padding_32_multi >= 64
                    Mxfp4Api::SoftmaxWithGroupMaxAlignQs128Kvs32MultiCallVF<true, half, uint8_t, HAS_MASK, HAS_SINK,
                                                                             s1BaseSize, CLIP_AVOID>(
                        vec1ResUB[buffIdx * ve1ResOffset], mm1ResUB[buffIdx * mm1ResOffset],
                        GetLocalGrpMaxUbByLoopIdx(runInfo.loop), GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx),
                        nd2nzIndexUB, static_cast<half>(constInfo.scaleValue),
                        static_cast<uint16_t>(runInfo.ActSingleLoopS2SizeAlign()),
                        static_cast<uint16_t>(runInfo.ActSingleLoopS2SizeAlign64()), pScaleThreshold, pScaleMinExpOffset,
                        sinkLaneUB);
                }
            }
        } else {
            if (likely(runInfo.actSingleLoopS2Size == s2BaseSize)) { // s2=256 softmax (128-lane independent on M)
                Mxfp4Api::softmaxWithGroupMaxQs128Kvs256CallVF<false, half, uint8_t, HAS_MASK, HAS_SINK, s2BaseSize,
                                                               s1BaseSize, P_SCALE_ADAPT, NARROW_M64, CLIP_AVOID>(
                    vec1ResUB[buffIdx * ve1ResOffset], mm1ResUB[buffIdx * mm1ResOffset],
                    GetLocalGrpMaxUbByLoopIdx(runInfo.loop), GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx),
                    nd2nzIndexUB, static_cast<half>(constInfo.scaleValue), pScaleThreshold, pScaleMinExpOffset,
                    sinkLaneUB);
            } else {
                // s2 padding 32 multi
                if (runInfo.actSingleLoopS2Size != runInfo.ActSingleLoopS2SizeAlign()) {
                    Mxfp4Api::Mm1ResPrePaddingAlignKvs32MultiCallVF<half>(
                        mm1ResUB[buffIdx * mm1ResOffset], static_cast<uint16_t>(runInfo.actSingleLoopS2Size),
                        static_cast<uint16_t>(runInfo.ActSingleLoopS2SizeAlign()));
                    PipeBarrier<PIPE_V>();
                }
                // softmax
                if (runInfo.ActSingleLoopS2SizeAlign() == AttentionCommon::BYTE_BLOCK) { // softmax_padding_32
                    Mxfp4Api::SoftmaxWithGroupMaxAlignQs128Kvs32CallVF<false, half, uint8_t, HAS_MASK, HAS_SINK,
                                                                       AttentionCommon::BYTE_BLOCK, s1BaseSize,
                                                                       CLIP_AVOID>(
                        vec1ResUB[buffIdx * ve1ResOffset], mm1ResUB[buffIdx * mm1ResOffset],
                        GetLocalGrpMaxUbByLoopIdx(runInfo.loop), GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx),
                        nd2nzIndexUB, static_cast<half>(constInfo.scaleValue), pScaleThreshold, pScaleMinExpOffset,
                        sinkLaneUB);
                } else { // softmax_padding_32_multi >= 64
                    Mxfp4Api::SoftmaxWithGroupMaxAlignQs128Kvs32MultiCallVF<false, half, uint8_t, HAS_MASK, HAS_SINK,
                                                                             s1BaseSize, CLIP_AVOID>(
                        vec1ResUB[buffIdx * ve1ResOffset], mm1ResUB[buffIdx * mm1ResOffset],
                        GetLocalGrpMaxUbByLoopIdx(runInfo.loop), GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx),
                        nd2nzIndexUB, static_cast<half>(constInfo.scaleValue),
                        static_cast<uint16_t>(runInfo.ActSingleLoopS2SizeAlign()),
                        static_cast<uint16_t>(runInfo.ActSingleLoopS2SizeAlign64()), pScaleThreshold, pScaleMinExpOffset,
                        sinkLaneUB);
                }
            }
        }
    }

    template <bool HAS_SINK>
    __aicore__ inline void DispatchSoftmaxVec1(const RunInfo &runInfo, uint32_t buffIdx, const half pScaleThreshold,
                                               const half pScaleMinExpOffset)
    {
        if (constInfo.pScaleMode == 1U) {
            if (runInfo.actMSize <= 64U) {
                RunSoftmaxVec1<HAS_SINK, true, true, false>(runInfo, buffIdx, pScaleThreshold, pScaleMinExpOffset);
            } else {
                RunSoftmaxVec1<HAS_SINK, true, false, false>(runInfo, buffIdx, pScaleThreshold, pScaleMinExpOffset);
            }
        } else if (constInfo.pScaleMode == 2U) {
            if (runInfo.actMSize <= 64U) {
                RunSoftmaxVec1<HAS_SINK, false, true, true>(runInfo, buffIdx, pScaleThreshold, pScaleMinExpOffset);
            } else {
                RunSoftmaxVec1<HAS_SINK, false, false, true>(runInfo, buffIdx, pScaleThreshold, pScaleMinExpOffset);
            }
        } else {
            if (runInfo.actMSize <= 64U) {
                RunSoftmaxVec1<HAS_SINK, false, true, false>(runInfo, buffIdx, pScaleThreshold, pScaleMinExpOffset);
            } else {
                RunSoftmaxVec1<HAS_SINK, false, false, false>(runInfo, buffIdx, pScaleThreshold, pScaleMinExpOffset);
            }
        }
    }

    __aicore__ inline void ComputeVec1(const RunInfo &runInfo)
    {
        uint32_t buffIdx = GetBufferIdx(runInfo.loop);
        const half pScaleThreshold =
            (constInfo.pScaleMode == 1U) ? Mxfp4Api::LOG2_TAU_OVER_C : Mxfp4Api::MIN_VALUE;
        const half pScaleMinExpOffset = Mxfp4Api::NEG_124_VALUE;
        if (runInfo.isS2FirstTilePerCore) { // 每个vector core都需要一个跨tile的同步
            WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG + runInfo.tileMaxIdx);
        }
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + buffIdx);

        // Dual-Q (q1 @ K^T + q2 @ K^T) is now accumulated directly in FP32 L0C on AIC.
        if constexpr (HAS_MASK) {
            if (ApplyMaskDn(runInfo, buffIdx)) {
                PipeBarrier<PIPE_V>();
            }
        }
        // When numSplits > 1, sinks are folded once in Phase 2 CombineSplits.
        if (constInfo.learnableSinkFlag && constInfo.numSplits <= 1U) {
            PrepareSinkLane(runInfo);
            DispatchSoftmaxVec1<true>(runInfo, buffIdx, pScaleThreshold, pScaleMinExpOffset);
        } else {
            DispatchSoftmaxVec1<false>(runInfo, buffIdx, pScaleThreshold, pScaleMinExpOffset);
        }

        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + buffIdx);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + buffIdx);

        if (likely(runInfo.actMSize > 64U && runInfo.actSingleLoopS2Size == s2BaseSize)) {
            DataCopy(pL1Tensor[(runInfo.pBufIdx) * (128 * 256 / 2)], vec1ResUB[buffIdx * ve1ResOffset],
                     {static_cast<uint16_t>(runInfo.ActSingleLoopS2SizeAlign() / 4), 8, 8, 0});
        } else {
            uint16_t halfBursts = static_cast<uint16_t>(runInfo.ActSingleLoopS2SizeAlign() / AttentionCommon::BYTE_BLOCK * 8 / 2);
            DataCopy(pL1Tensor[(runInfo.pBufIdx) * (128 * 256 / 2)], vec1ResUB[buffIdx * ve1ResOffset],
                     {halfBursts, 8, 8, 0});
            if (runInfo.actMSize > 64U) {
                DataCopy(pL1Tensor[(runInfo.pBufIdx) * (128 * 256 / 2) +
                                   runInfo.ActSingleLoopS2SizeAlign64() / AttentionCommon::BYTE_BLOCK * 8 / 2 * 256],
                         vec1ResUB[buffIdx * ve1ResOffset + BUFFER_SIZE_BYTE_16K],
                         {halfBursts, 8, 8, 0});
            }
        }
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + buffIdx);
    }

    __aicore__ inline void CopyGMaxUbToL1(const RunInfo &runInfo)
    {
        LocalTensor<half> localGlobalMax = GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx);

        if (runInfo.s2FirstStartVecCore != constInfo.subBlockIdx && runInfo.isC2Sync) {
            DataCopy(
                localGlobalMaxL1[runInfo.tileMaxIdx * 256 + (1 - constInfo.subBlockIdx) * L1_SINGLE_GLOBAL_MAX_SIZE],
                localGlobalMax, {1, 8, 0, 0});
            return;
        }

        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG + runInfo.tileMaxIdx);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG + runInfo.tileMaxIdx);

        DataCopy(localGlobalMaxL1[runInfo.tileMaxIdx * 256 + (1 - constInfo.subBlockIdx) * L1_SINGLE_GLOBAL_MAX_SIZE],
                 localGlobalMax, {1, 8, 0, 0});
    }

    __aicore__ inline void UpdatePScale(const RunInfo &runInfo)
    {
        LocalTensor<half> localGlobalMax1 = GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx);
        LocalTensor<half> localGlobalMax2 = GetPeerGlobalMaxUbByCurIdx(runInfo.tileMaxIdx);
        LocalTensor<half> softmaxMaxOld = softmaxMaxUB;
        LocalTensor<float> urs = GetUpdateScaleByCurIdx(runInfo.updateScaleNum);

        if (runInfo.s2FirstStartVecCore != constInfo.subBlockIdx && runInfo.isC2Sync) {
            if (unlikely(runInfo.curS2LoopIdx / 16 == 0)) {
                Mxfp4Api::computeOnlyScale<true, half, s1BaseSize>(localGlobalMax1, localGlobalMax2, softmaxMaxOld, urs,
                                                                   constInfo.subBlockIdx);
            } else {
                Mxfp4Api::computeOnlyScale<false, half, s1BaseSize>(localGlobalMax1, localGlobalMax2, softmaxMaxOld,
                                                                    urs, constInfo.subBlockIdx);
            }
            PipeBarrier<PIPE_V>();
            StoreLseMaxToRing(runInfo);
            return;
        }

        uint16_t firstLoop = 0;
        uint16_t secondLoop = 0;
        uint16_t firstLoopStart = 0;
        uint16_t secondLoopStart = 0;

        GetPScaleParams(runInfo, firstLoopStart, firstLoop, secondLoopStart, secondLoop);

        LocalTensor<uint8_t> pscale1 = this->pscaleUB;
        LocalTensor<uint8_t> pscale2 = this->pscaleUB[firstLoop * SINGLE_PSCALE_SPACE_SIZE];
        LocalTensor<half> localGroupMax1 = this->localGroupMaxUB[firstLoopStart * SINGLE_GROUP_MAX_SPACE_SIZE];
        LocalTensor<half> localGroupMax2 = this->localGroupMaxUB[secondLoopStart * SINGLE_GROUP_MAX_SPACE_SIZE];

        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF1_FLAG);
        if (unlikely(runInfo.curS2LoopIdx / 16 == 0)) {
            Mxfp4Api::computePscale<true, half, s1BaseSize>(pscale1, pscale2, localGroupMax1, localGroupMax2,
                                                            localGlobalMax1, localGlobalMax2, softmaxMaxOld, urs,
                                                            firstLoop, secondLoop, constInfo.subBlockIdx);
        } else {
            Mxfp4Api::computePscale<false, half, s1BaseSize>(pscale1, pscale2, localGroupMax1, localGroupMax2,
                                                             localGlobalMax1, localGlobalMax2, softmaxMaxOld, urs,
                                                             firstLoop, secondLoop, constInfo.subBlockIdx);
        }
        StoreLseMaxToRing(runInfo);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG + runInfo.tileMaxIdx);
        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG);
        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF1_FLAG);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF1_FLAG);

        DataCopy(pScaleL1[constInfo.subBlockIdx * (32 * 5 * 8) + firstLoopStart * (32 * 5 * 8)], pscale1,
                 {static_cast<uint16_t>(firstLoop), 40, 0, 40});
        if (secondLoop != 0) {
            DataCopy(pScaleL1[constInfo.subBlockIdx * (32 * 5 * 8) + secondLoopStart * (32 * 5 * 8)],
                     pscale1[firstLoop * (32 * 5 * 8)], {static_cast<uint16_t>(secondLoop), 40, 0, 40});
        }
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF1_FLAG);
    }

    __aicore__ inline void ComputeVec2(const RunInfo &runInfo)
    {
        // Narrow-N PV writes only to VEC0 when actMSize <= 64.
        if (runInfo.actMSize <= 64U && constInfo.subBlockIdx != 0) {
            return;
        }
        LocalTensor<float> urs = GetUpdateScaleByCurIdx(runInfo.updateScaleNum);

        if (unlikely(runInfo.curS2LoopIdx / 16 == 0)) {
            WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_ATTN_BUF_FLAG);
            Mxfp4Api::processUpdate<false>(attentionOutUB, mm2ResUB, urs, globalRowsumUB, localRowsumUB);
        } else {
            Mxfp4Api::processUpdate<true>(attentionOutUB, mm2ResUB, urs, globalRowsumUB, localRowsumUB);
        }

        if (unlikely(runInfo.isLastS2Loop)) {
            uint32_t vec2MBaseSize = (s1BaseSize + 1) / 2;
            uint32_t actDealMSize = runInfo.actMSize < vec2MBaseSize ? runInfo.actMSize : vec2MBaseSize;
            if (constInfo.subBlockIdx != 0) {
                actDealMSize = runInfo.actMSize < vec2MBaseSize ? 0 : (runInfo.actMSize - vec2MBaseSize);
            }
            PipeBarrier<PIPE_V>();
            if (actDealMSize != 0) {
                WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG);
                WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF1_FLAG);
                if (constInfo.numSplits > 1U) {
                    // Phase 1 Split-KV: save unnormalized FP32 [M, D=128], natural-log max K_s, and rowsum.
                    uint64_t rowBase =
                        (static_cast<uint64_t>(constInfo.curSplitIdx) * constInfo.totalMTasks + constInfo.curMTaskIdx) *
                            constInfo.mTileSize +
                        static_cast<uint64_t>(constInfo.subBlockIdx) * 64ULL;
                    LocalTensor<float> mdOutUb = mm1ResUB.template ReinterpretCast<float>();
                    LocalTensor<float> maxF32Ub = mdOutUb[64U * 128U];
                    Mxfp4Api::TransposeDM64ToMD128F32(mdOutUb, attentionOutUB);
                    PipeBarrier<PIPE_V>();
                    uint32_t slot = runInfo.pBufIdx;
                    Mxfp4Api::ConvertSplitMax(maxF32Ub, lseMaxRingUB[slot * LSE_RING_ROW_CNT], globalRowsumUB,
                                              actDealMSize);
                    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG);
                    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG);
                    DataCopyExtParams outP{1, static_cast<uint32_t>(actDealMSize * 128U * sizeof(float)), 0, 0, 0};
                    DataCopyExtParams statP{1, static_cast<uint32_t>(actDealMSize * sizeof(float)), 0, 0, 0};
                    DataCopyPad(partialOutGm[rowBase * 128ULL], mdOutUb, outP);
                    DataCopyPad(partialMaxGm[rowBase], maxF32Ub, statP);
                    DataCopyPad(partialSumGm[rowBase], globalRowsumUB, statP);
                    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG);
                    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF1_FLAG);
                    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_ATTN_BUF_FLAG);
                    return;
                }
                if (constInfo.learnableSinkFlag) {
                    AddSinkToRowsum(runInfo, actDealMSize);
                }
                LocalTensor<float> outTensorFp32Ub = attentionTransUB.template ReinterpretCast<float>();
                Mxfp4Api::processOut(outTensorFp32Ub, attentionOutUB, globalRowsumUB);
                PipeBarrier<PIPE_V>();
                LocalTensor<OUT_T> outTensorBf16Ub = attentionTransUB.template ReinterpretCast<OUT_T>();
                LocalTensor<OUT_T> attentionOutUBBf16 = attentionOutUB.template ReinterpretCast<OUT_T>();
                uint32_t columnCnt = constInfo.dSize + AttentionCommon::BYTE_BLOCK / sizeof(OUT_T);
                DataCopy(attentionOutUBBf16, outTensorBf16Ub, actDealMSize * columnCnt);
                PipeBarrier<PIPE_V>();
                if (constInfo.isSoftmaxLseEnable) {
                    ComputeLseToUb(runInfo, actDealMSize);
                }

                SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_ATTN_BUF_FLAG);
                WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_ATTN_BUF_FLAG);

                GmCoord gmCoord;
                gmCoord.bIdx = runInfo.bIdx;
                gmCoord.n2Idx = runInfo.n2Idx;
                gmCoord.gS1Idx = runInfo.gS1Idx + constInfo.subBlockIdx * vec2MBaseSize;
                gmCoord.dIdx = 0;
                gmCoord.gS1DealSize = actDealMSize;
                gmCoord.dDealSize = constInfo.dSize;

                FaUbTensor<OUT_T> ubTensor{
                    .tensor = attentionOutUBBf16, .rowCount = actDealMSize, .colCount = columnCnt};

                AttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
                if (constInfo.isSoftmaxLseEnable) {
                    WriteLseToGm(runInfo, actDealMSize);
                }
                SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG);
                SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF1_FLAG);
            }
            SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_ATTN_BUF_FLAG);
        }
    }

    __aicore__ inline void WriteEmptySplitPartials(uint32_t mTaskIdx, uint32_t splitIdx)
    {
        if (constInfo.subBlockIdx != 0) {
            return;
        }
        uint32_t rows = constInfo.mTileSize;
        uint64_t rowBase = (static_cast<uint64_t>(splitIdx) * constInfo.totalMTasks + mTaskIdx) * rows;
        LocalTensor<float> zBuf = mm1ResUB.template ReinterpretCast<float>();
        LocalTensor<float> nBuf = zBuf[128U];
        Duplicate<float>(zBuf, 0.0f, rows);
        Duplicate<float>(nBuf, -1.0e30f, rows);
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams p{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
        DataCopyPad(partialSumGm[rowBase], zBuf, p);
        DataCopyPad(partialMaxGm[rowBase], nBuf, p);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CombineSplitRow(uint32_t mTaskIdx, uint32_t mLocal, uint32_t bIdx, uint32_t n2Idx,
                                           uint32_t gIdx, uint32_t s1Idx)
    {
        uint32_t numSplits = constInfo.numSplits;
        uint32_t rows = constInfo.mTileSize;
        LocalTensor<float> accUb = mm1ResUB.template ReinterpretCast<float>();
        LocalTensor<bfloat16_t> outBfUb = accUb[256U].template ReinterpretCast<bfloat16_t>();
        LocalTensor<float> statUb = accUb[384U];
        LocalTensor<float> sumPadUb = accUb[640U];
        LocalTensor<float> maxPadUb = accUb[1152U];
        LocalTensor<float> allOutUb = accUb[2048U];

        uint64_t strideRows = static_cast<uint64_t>(constInfo.totalMTasks) * rows;
        uint64_t row0 = static_cast<uint64_t>(mTaskIdx) * rows + mLocal;
        uint32_t statSrcStride =
            (numSplits > 1U) ? static_cast<uint32_t>((strideRows - 1ULL) * sizeof(float)) : 0U;
        uint32_t outSrcStride =
            (numSplits > 1U) ? static_cast<uint32_t>((strideRows - 1ULL) * 128ULL * sizeof(float)) : 0U;
        DataCopyPadExtParams<float> padP{false, 0, 0, 0.0f};
        DataCopyExtParams statInP{static_cast<uint16_t>(numSplits), sizeof(float), statSrcStride, 0, 0};
        DataCopyExtParams outInP{static_cast<uint16_t>(numSplits), 128U * sizeof(float), outSrcStride, 0, 0};
        DataCopyPad(sumPadUb, partialSumGm[row0], statInP, padP);
        DataCopyPad(maxPadUb, partialMaxGm[row0], statInP, padP);
        DataCopyPad(allOutUb, partialOutGm[row0 * 128ULL], outInP, padP);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        float kGlobal = -1.0e30f;
        bool hasValid = false;
        // Read batched split stats from UB (numSplits <= FA_AIC_CORE_NUM = 36 <= 64).
        for (uint32_t s = 0; s < numSplits; ++s) {
            float sumS = sumPadUb.GetValue(s * 8U);
            float kS = (sumS > 0.0f) ? maxPadUb.GetValue(s * 8U) : -1.0e30f;
            statUb.SetValue(s, kS);
            statUb.SetValue(64U + s, (sumS > 0.0f) ? sumS : 0.0f);
            if (sumS > 0.0f) {
                if (!hasValid || kS > kGlobal) {
                    kGlobal = kS;
                }
                hasValid = true;
            }
        }
        uint32_t alphaCnt = numSplits;
        if (constInfo.learnableSinkFlag) {
            float sinkVal = sinkGm.GetValue(n2Idx * constInfo.gSize + gIdx);
            statUb.SetValue(numSplits, sinkVal);
            statUb.SetValue(64U + numSplits, 1.0f);
            alphaCnt = numSplits + 1U;
            if (!hasValid || sinkVal > kGlobal) {
                kGlobal = sinkVal;
            }
            hasValid = true;
        }
        if (!hasValid) {
            kGlobal = 0.0f;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        Mxfp4Api::CombineAllSplitsFusedVF((__ubuf__ bfloat16_t *)outBfUb.GetPhyAddr(),
                                          (__ubuf__ float *)statUb[192U].GetPhyAddr(),
                                          (__ubuf__ float *)allOutUb.GetPhyAddr(),
                                          (__ubuf__ float *)statUb.GetPhyAddr(), kGlobal,
                                          static_cast<uint16_t>(numSplits), static_cast<uint16_t>(alphaCnt),
                                          constInfo.isSoftmaxLseEnable);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        uint64_t outOff = outGmTensor.offsetCalculator.GetOffset(bIdx, n2Idx, gIdx, s1Idx, 0);
        DataCopyExtParams outP{1, 128U * sizeof(bfloat16_t), 0, 0, 0};
        DataCopyPad(outGmTensor.gmTensor[outOff], outBfUb, outP);
        if (constInfo.isSoftmaxLseEnable) {
            uint64_t n1 = static_cast<uint64_t>(n2Idx) * constInfo.gSize + gIdx;
            uint64_t gmOff = 0;
            if constexpr (LAYOUT_Q == QFA_LAYOUT::TND) {
                uint64_t tBase = qSeqLensTool.cuSeqLensParser.GetTBase(bIdx);
                gmOff = n1 * constInfo.t1Size + tBase + s1Idx;
            } else {
                gmOff = (static_cast<uint64_t>(bIdx) * constInfo.n2Size * constInfo.gSize + n1) * constInfo.s1Size + s1Idx;
            }
            DataCopyExtParams lseP{1, sizeof(float), 0, 0, 0};
            DataCopyPad(lseGmTensor[gmOff], statUb[192U], lseP);
        }
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    __aicore__ inline void ClearOutput()
    {
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_INIT_OUTPUT);
        InitOutputSingleCore();
        InitLseOutputSingleCore();
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_INIT_OUTPUT);
        SyncAll();
    }

    __aicore__ inline void InitLseOutputSingleCore()
    {
        if (!constInfo.isSoftmaxLseEnable) {
            return;
        }
        int64_t tSize = (LAYOUT_Q == QFA_LAYOUT::TND) ? static_cast<int64_t>(constInfo.t1Size)
                                                      : static_cast<int64_t>(constInfo.bSize) * constInfo.s1Size;
        int64_t totalOutputSize = tSize * constInfo.n2Size * constInfo.gSize;
        int64_t singleCoreSize =
            (totalOutputSize + (2 * constInfo.coreNum) - 1) / (2 * constInfo.coreNum);
        int64_t tailSize = totalOutputSize - constInfo.aivIdx * singleCoreSize;
        int64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;
        if (singleInitOutputSize <= 0) {
            return;
        }
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_INIT_OUTPUT);
        constexpr int64_t initChunkSize = INIT_OUTPUT_UB_BYTES / sizeof(float);
        int64_t dupSize = (singleInitOutputSize < initChunkSize) ? singleInitOutputSize : initChunkSize;
        LocalTensor<float> initUb = LocalTensor<float>(TPosition::VECCALC, 0, initChunkSize);
        Duplicate<float>(initUb, Mxfp4Api::LSE_INF_F32, static_cast<int32_t>(dupSize));
        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_INIT_OUTPUT);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_INIT_OUTPUT);
        int64_t yOffset = constInfo.aivIdx * singleCoreSize;
        int64_t movRound = singleInitOutputSize / initChunkSize;
        int64_t movTail = singleInitOutputSize - movRound * initChunkSize;
        DataCopyExtParams ub2GmParams{1, static_cast<uint32_t>(initChunkSize * sizeof(float)), 0, 0, 0};
        for (int64_t i = 0; i < movRound; ++i) {
            DataCopyPad(lseGmTensor[yOffset], initUb, ub2GmParams);
            yOffset += initChunkSize;
        }
        if (movTail != 0) {
            ub2GmParams.blockLen = static_cast<uint32_t>(movTail * sizeof(float));
            DataCopyPad(lseGmTensor[yOffset], initUb, ub2GmParams);
        }
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_INIT_OUTPUT);
    }

    __aicore__ inline void StoreLseMaxToRing(const RunInfo &runInfo)
    {
        if ((!constInfo.isSoftmaxLseEnable && !constInfo.learnableSinkFlag && constInfo.numSplits <= 1U) ||
            !runInfo.isLastS2Loop) {
            return;
        }
        constexpr uint32_t subMBase = 64;
        uint32_t vecMBaseIdx = constInfo.subBlockIdx * subMBase;
        if (vecMBaseIdx >= runInfo.actMSize) {
            return;
        }
        uint32_t cnt = runInfo.actMSize - vecMBaseIdx;
        if (cnt > subMBase) {
            cnt = subMBase;
        }
        uint32_t slot = runInfo.pBufIdx;
        LocalTensor<half> dst = lseMaxRingUB[slot * LSE_RING_ROW_CNT];
        LocalTensor<half> src = softmaxMaxUB[vecMBaseIdx];
        PipeBarrier<PIPE_V>();
        Mxfp4Api::CopyLseMaxToRing(dst, src, cnt);
    }

    __aicore__ inline void ComputeLseToUb(const RunInfo &runInfo, uint32_t rows)
    {
        uint32_t slot = runInfo.pBufIdx;
        LocalTensor<half> maxUb = lseMaxRingUB[slot * LSE_RING_ROW_CNT];
        LocalTensor<float> lseBase = attentionTransUB.template ReinterpretCast<float>();
        LocalTensor<float> expanded = lseBase;        // 64 rows x 8 floats (32B-aligned per row)
        LocalTensor<float> contig = lseBase[64 * 8];  // 64 floats temp
        PipeBarrier<PIPE_V>();
        Mxfp4Api::ComputeLseContig(contig, globalRowsumUB, maxUb, rows);
        PipeBarrier<PIPE_V>();
        Mxfp4Api::ExpandLseStride8(expanded, contig, rows);
    }

    __aicore__ inline void WriteLseToGm(const RunInfo &runInfo, uint32_t rows)
    {
        if (rows == 0) {
            return;
        }
        uint64_t s1Actual = qSeqLensTool.GetActualSeqLength(runInfo.bIdx);
        if (s1Actual == 0) {
            return;
        }
        if constexpr (LAYOUT_Q == QFA_LAYOUT::TND || LAYOUT_Q == QFA_LAYOUT::BSND) {
            uint64_t gSize = constInfo.gSize;
            uint64_t s1Phys = (LAYOUT_Q == QFA_LAYOUT::TND) ? constInfo.t1Size : constInfo.s1Size;
            uint64_t tBase = 0;
            if constexpr (LAYOUT_Q == QFA_LAYOUT::TND) {
                tBase = qSeqLensTool.cuSeqLensParser.GetTBase(runInfo.bIdx);
            }
            uint64_t nBatchBase = (LAYOUT_Q == QFA_LAYOUT::TND)
                                      ? 0
                                      : (static_cast<uint64_t>(runInfo.bIdx) * constInfo.n2Size * gSize);
            LocalTensor<float> lseBase = attentionTransUB.template ReinterpretCast<float>();
            uint64_t mStart = (uint64_t)runInfo.gS1Idx + (uint64_t)constInfo.subBlockIdx * 64ULL;
            uint64_t remStart = mStart % gSize;
            for (uint64_t g = 0; g < gSize; ++g) {
                uint64_t r0 = (g >= remStart) ? (g - remStart) : (g + gSize - remStart);
                if (r0 >= rows) {
                    continue;
                }
                uint64_t count = (rows - 1 - r0) / gSize + 1;
                uint64_t s1 = (mStart + r0) / gSize;
                if (s1 >= s1Actual) {
                    continue;
                }
                uint64_t n1 = nBatchBase + (uint64_t)runInfo.n2Idx * gSize + g;
                uint64_t gmOff = n1 * s1Phys + tBase + s1;
                DataCopyExtParams params;
                params.blockCount = static_cast<uint16_t>(count);
                params.blockLen = sizeof(float);
                params.srcStride = static_cast<uint32_t>(gSize - 1);
                params.dstStride = 0;
                DataCopyPad(lseGmTensor[gmOff], lseBase[r0 * 8], params);
            }
            return;
        }
        uint64_t s1Phys = constInfo.s1Size;
        uint64_t gSize = constInfo.gSize;
        uint64_t n2Size = constInfo.n2Size;
        uint64_t base = ((uint64_t)runInfo.bIdx * n2Size + runInfo.n2Idx) * gSize * s1Phys;
        LocalTensor<float> lseBase = attentionTransUB.template ReinterpretCast<float>();
        uint64_t mStart = (uint64_t)runInfo.gS1Idx + (uint64_t)constInfo.subBlockIdx * 64ULL;
        uint32_t done = 0;
        while (done < rows) {
            uint64_t m = mStart + done;
            uint64_t gIdx = m / s1Actual;
            uint64_t s1Idx = m % s1Actual;
            if (gIdx >= gSize) {
                break;
            }
            uint32_t seg = rows - done;
            uint64_t rem = s1Actual - s1Idx;
            if ((uint64_t)seg > rem) {
                seg = static_cast<uint32_t>(rem);
            }
            uint64_t gmOff = base + gIdx * s1Phys + s1Idx;
            DataCopyExtParams params;
            params.blockCount = static_cast<uint16_t>(seg);
            params.blockLen = sizeof(float);
            params.srcStride = 0;
            params.dstStride = 0;
            DataCopyPad(lseGmTensor[gmOff], lseBase[done * 8], params);
            done += seg;
        }
    }

    __aicore__ inline void InitOutputSingleCore()
    {
        int64_t tSize = OUT_IS_TND ? static_cast<int64_t>(constInfo.t1Size)
                                   : static_cast<int64_t>(constInfo.bSize) * constInfo.s1Size;

        int64_t totalOutputSize = tSize * constInfo.n2Size * constInfo.gSize * constInfo.dSizeV;
        int64_t singleCoreSize =
            (totalOutputSize + (2 * constInfo.coreNum) - 1) / (2 * constInfo.coreNum); // 2 means c:v = 1:2
        int64_t tailSize = totalOutputSize - constInfo.aivIdx * singleCoreSize;
        int64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;

        if (likely(singleInitOutputSize > 0)) {
            WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_INIT_OUTPUT);
            constexpr int64_t initChunkSize = INIT_OUTPUT_UB_BYTES / sizeof(OUT_T);
            int64_t dupSize = (singleInitOutputSize < initChunkSize) ? singleInitOutputSize : initChunkSize;
            LocalTensor<OUT_T> initUb = LocalTensor<OUT_T>(TPosition::VECCALC, 0, initChunkSize);
            Duplicate<OUT_T>(initUb, static_cast<OUT_T>(0), static_cast<int32_t>(dupSize));
            SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_INIT_OUTPUT);
            WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_INIT_OUTPUT);
            int64_t yOffset = constInfo.aivIdx * singleCoreSize;
            int64_t movRound = singleInitOutputSize / initChunkSize;
            int64_t movTail = singleInitOutputSize - movRound * initChunkSize;
            DataCopyExtParams ub2GmParams{1, static_cast<uint32_t>(initChunkSize * sizeof(OUT_T)), 0, 0, 0};
            for (int64_t i = 0; i < movRound; ++i) {
                DataCopyPad(outGmTensor.gmTensor[yOffset], initUb, ub2GmParams);
                yOffset += initChunkSize;
            }
            if (movTail != 0) {
                ub2GmParams.blockLen = static_cast<uint32_t>(movTail * sizeof(OUT_T));
                DataCopyPad(outGmTensor.gmTensor[yOffset], initUb, ub2GmParams);
            }
            SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_INIT_OUTPUT);
        }
    }

private:
    // // 同步初始化及释放
    __aicore__ inline void AllocEventID()
    {
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF1_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_ATTN_BUF_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF1_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF2_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF3_FLAG);
    }

    __aicore__ inline void FreeEventID()
    {
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF1_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_ATTN_BUF_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF1_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF2_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF3_FLAG);
    }

    // V2 attentionOut GM初始化
    __aicore__ inline void InitAttentionOutBuffer(uint32_t batchSize, uint32_t n2Size, uint32_t gSize,
                                                  uint32_t qSeqSize, uint32_t headDim,
                                                  const SeqLensTool<LAYOUT_Q, SEQLEN_T> &qSeqLensTool,
                                                  FaGmTensor<OUT_T, OUT_FORMAT, SEQLEN_T, OUT_IS_TND> &outGmTensor,
                                                  __gm__ uint8_t *attentionOut)
    {
        outGmTensor.gmTensor.SetGlobalBuffer((__gm__ OUT_T *)attentionOut);
        if constexpr (GmLayoutParams<OUT_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_BNGSD) {
            outGmTensor.offsetCalculator.Init(batchSize, n2Size, gSize, qSeqSize, headDim, qSeqLensTool.seqUsedParser);
        } else if constexpr (GmLayoutParams<OUT_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_TND) {
            outGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, qSeqLensTool.cuSeqLensParser);
        }
    }

    // buffer id 获取
    __aicore__ inline uint32_t GetBufferIdx(const uint32_t loop)
    {
        uint32_t vecNum = 2;
        uint32_t doubleBuffer = 2;
        return loop / vecNum % doubleBuffer;
    }

    __aicore__ inline LocalTensor<half> GetPeerGlobalMaxUbByCurIdx(uint32_t spaceIdx)
    {
        return peerGlobalMaxUB[spaceIdx * L1_SINGLE_GLOBAL_MAX_SIZE];
    }

    __aicore__ inline LocalTensor<half> GetLocalGlobalMaxUbByCurIdx(uint32_t spaceIdx)
    {
        return localGlobalMaxUB[spaceIdx * L1_SINGLE_GLOBAL_MAX_SIZE];
    }

    __aicore__ inline LocalTensor<half> GetLocalGrpMaxUbByLoopIdx(uint32_t loop)
    {
        uint32_t spaceIdx = loop / 2 * 2 % 20;
        return localGroupMaxUB[spaceIdx * SINGLE_GROUP_MAX_SPACE_SIZE];
    }

    __aicore__ inline LocalTensor<float> GetUpdateScaleByCurIdx(uint32_t spaceIdx)
    {
        return updateScaleUB[spaceIdx * UB_UPDATE_SIZE];
    }

    __aicore__ inline void GetPScaleParams(const RunInfo &runInfo, uint16_t &firstLoopStart, uint16_t &firstLoop,
                                           uint16_t &secondLoopStart, uint16_t &secondLoop)
    {
        uint32_t subBlockIdx = constInfo.subBlockIdx;
        uint16_t isLoopFirstTaskVecCore = (subBlockIdx == runInfo.s2FirstStartVecCore);
        uint32_t loop = runInfo.loop;
        uint32_t GROUP_MAX_SPACE_LEN = 20;
        uint32_t WHOLE_PROCESS_LOOP = 16;

        uint32_t curS2LoopIdx = runInfo.curS2LoopIdx;
        // 求单核目前为止，计算对应的第几个softmax(即第几个groupmax 8*128)（跨batch）
        // 等价groupMaxEndLoop = (loop % 2 == 0) ? ((subBlockIdx == 0) ? (loop / 2) : ((loop / 2) - 1)) : (loop / 2);
        uint32_t groupMaxEndLoop = (loop >> 1) - (subBlockIdx != 0 && loop % 2 == 0);
        // 这一轮pscale的任务loop在groupMax空间下发的groupMaxEndIdx，*2的原因是因为groupmax一片空间承载4*128
        uint32_t groupMaxEndIdx = groupMaxEndLoop * 2 % GROUP_MAX_SPACE_LEN + 1;

        // toProcessGroupMaxLoopLen 求当前FD切核对应的Tile(16个softmax是一个tile)在每个核上有占用几片groupmax(4*128)空间
        uint16_t toProcessGroupMaxLoopLen =
            (curS2LoopIdx + 1) - (curS2LoopIdx / WHOLE_PROCESS_LOOP) * WHOLE_PROCESS_LOOP + isLoopFirstTaskVecCore;
        toProcessGroupMaxLoopLen = toProcessGroupMaxLoopLen / 2 * 2;
        toProcessGroupMaxLoopLen =
            toProcessGroupMaxLoopLen < WHOLE_PROCESS_LOOP ? toProcessGroupMaxLoopLen : WHOLE_PROCESS_LOOP;
        firstLoop = (toProcessGroupMaxLoopLen / 2 + 1) / 2 * 2;
        secondLoop = toProcessGroupMaxLoopLen - firstLoop;
        int32_t firstLoopStartNotU = groupMaxEndIdx - toProcessGroupMaxLoopLen + 1;
        if (firstLoopStartNotU < 0) {
            firstLoopStart = firstLoopStartNotU + GROUP_MAX_SPACE_LEN;
            firstLoop = GROUP_MAX_SPACE_LEN - firstLoopStart;
            secondLoop = toProcessGroupMaxLoopLen - firstLoop;
            secondLoopStart = 0;
        } else {
            firstLoopStart = firstLoopStartNotU;
            secondLoopStart = firstLoopStart + firstLoop; // 向上对齐到2
        }
        // 两片groupmax空间对应其中的一个softmax任务
        firstLoop /= 2;
        secondLoop /= 2;
    }
};
} // namespace QFA_KERNEL
#endif // QUANT_FLASH_ATTN_BLOCK_VECTOR_DN_H_
