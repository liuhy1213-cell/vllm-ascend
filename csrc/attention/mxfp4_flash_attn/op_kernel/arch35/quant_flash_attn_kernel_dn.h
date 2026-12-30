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
 * \file quant_flash_attn_kernel_dn.h
 * \brief
 */

#ifndef QFA_KERNEL_DN_H
#define QFA_KERNEL_DN_H

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_vec_intf.h"
#include "kernel_cube_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "quant_flash_attn_template_tiling_key.h"
#include "quant_flash_attn_common_def.h"
#include "../common/const_def.h"

using namespace optiling;
using namespace AscendC;
using namespace AttentionCommon;

namespace QFA_KERNEL {

template <typename QFAT, typename CubeBlock, typename VectorBlock>
class QuantFlashAttnKernelDn {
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

    static constexpr uint8_t SYNC_MODE_2 = 2;
    static constexpr uint8_t SYNC_MODE_4 = 4;
    static constexpr uint16_t CROSS_CORE_SYNC_V1_C1[2] = {9, 10};
    static constexpr uint16_t CROSS_CORE_SYNC_BUF0_GMAX_UB_TO_L1 = 5;
    static constexpr uint16_t CROSS_CORE_SYNC_BUF1_GMAX_UB_TO_L1 = 6;
    static constexpr uint16_t CROSS_CORE_SYNC_BUF0_GMAX_L1_TO_UB = 7;
    static constexpr uint16_t CROSS_CORE_SYNC_BUF1_GMAX_L1_TO_UB = 8;
    static constexpr uint16_t CROSS_CORE_SYNC_PSCALE_C2_0 = 3;
    static constexpr uint16_t CROSS_CORE_SYNC_PSCALE_C2_1 = 4;
    static constexpr uint16_t CROSS_CORE_SYNC_C2_V2 = 2;
    static constexpr uint16_t CROSS_CORE_SYNC_V2_C2 = 1;
    static constexpr uint16_t CROSS_CORE_SYNC_UB_L1 = 0;

    static constexpr uint32_t PRELOAD_N = 20;
    static constexpr uint32_t DELAY_P_SCALE_N = 3;
    static constexpr uint32_t PRELOAD_TASK_CACHE_SIZE = PRELOAD_N + 1;
    static constexpr uint32_t TILE_N = 16;
    static constexpr uint32_t SUB_S2_BASE_SIZE = s2BaseSize / 2;

    ConstInfo constInfo;
    const FlashAttnTilingData *__restrict tilingData;

    // metadata
    GlobalTensor<uint32_t> faMetaDataGm;
    GlobalTensor<uint32_t> fdMetaDataGm;
    uint32_t sectionNum_ = 0;
    // fa metadata
    uint32_t curMBaseSize_ = mBaseSize;
    uint32_t totalMTasks_ = 0;
    bool isUniformSingleMPerBatch_ = false;
    // Per-(bN2, gS1) cached scalars (updated once per 256 S2 tiles, zero stack bloat)
    uint32_t cachedBN2Cur_ = 0xFFFFFFFFU;
    uint32_t cachedGS1Cur_ = 0xFFFFFFFFU;
    uint32_t cachedBIdx_ = 0;
    uint32_t cachedN2Idx_ = 0;
    uint32_t cachedS1Idx_ = 0;
    uint32_t cachedActMSize_ = 0;
    uint32_t cachedEffS2End_ = 0;
    uint32_t cachedS2LoopTimes_ = 0;
    uint32_t cachedGS1LoopTimes_ = 0;
    uint8_t ringIdx0_ = 0;
    uint8_t ringIdx3_ = PRELOAD_TASK_CACHE_SIZE - DELAY_P_SCALE_N;
    uint8_t ringIdx20_ = PRELOAD_TASK_CACHE_SIZE - PRELOAD_N;
    uint8_t createRingIdx_ = 0;
    uint8_t createPRingIdx_ = 0;
    uint32_t internalUStart_ = 0;
    uint32_t internalUEnd_ = 0;
    bool useZigzagSchedule_ = false;
    uint32_t curZigzagWave_ = 0U;
    uint32_t maxZigzagWaves_ = 0U;
    uint32_t bN2Start_ = 0;
    uint32_t bN2End_ = 0;
    uint32_t gS1OStart_ = 0;
    uint32_t gS1OEnd_ = 0;
    uint32_t s2OStart_ = 0;
    uint32_t s2OEnd_ = 0;
    uint32_t coreFirstTmpOutWsPos_ = 0;
    uint32_t s2FirstStartVecCore = 0;
    uint32_t tileLoopIdx = 1;
    uint32_t tileMaxIdx = 3;
    uint32_t updateScaleNum = 3;
    // fd metadata
    FDparams fdParams_;

    // schduler params
    uint64_t actSeqLensKv = 0;
    uint64_t actSeqLensQ = 0;
    uint32_t curS2Start = 0;
    uint32_t curS2End = 0;
    uint32_t prevBIdx = 0;
    uint32_t prevBN2Idx = 0;
    uint32_t prevGS1Idx = 0;
    uint32_t mloop = 0;
    uint32_t pscaleNum = 0;
    bool headS2Split = false;
    bool tailS2Split = false;

    SeqLensTool<LAYOUT_Q, SEQLEN_T> qSeqLensTool;
    SeqLensTool<LAYOUT_KV, SEQLEN_T> kvSeqLensTool;

    CubeBlock cubeBlock;
    VectorBlock vectorBlock;

    __aicore__ inline QuantFlashAttnKernelDn()
        : cubeBlock(constInfo, qSeqLensTool, kvSeqLensTool),
          vectorBlock(constInfo, qSeqLensTool, kvSeqLensTool){};
    __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                                __gm__ uint8_t *dequantScaleQuery, __gm__ uint8_t *dequantScaleKey,
                                __gm__ uint8_t *dequantScaleValue, __gm__ uint8_t *blockTable,
                                __gm__ uint8_t *cuSeqlensQ, __gm__ uint8_t *cuSeqlensKv, __gm__ uint8_t *seqUsedQ,
                                __gm__ uint8_t *seqUsedKv, __gm__ uint8_t *attenMask, __gm__ uint8_t *learnableSink,
                                __gm__ uint8_t *qResidual, __gm__ uint8_t *qResidualDescale,
                                __gm__ uint8_t *softmaxLse, __gm__ uint8_t *attentionOut, __gm__ uint8_t *workspace,
                                __gm__ uint8_t *fiaMetaData, const FlashAttnTilingData *__restrict tiling)
    {
        this->tilingData = tiling;

        InitConstInfo();
        constInfo.learnableSinkFlag = (learnableSink != nullptr);
        curMBaseSize_ = (constInfo.mTileSize > 0U) ? constInfo.mTileSize : mBaseSize;

        qSeqLensTool.Init(cuSeqlensQ, constInfo.qCuSeqLensSize, seqUsedQ, constInfo.qSeqUsedSize, constInfo.maxSeqlenQ);
        kvSeqLensTool.Init(cuSeqlensKv, constInfo.kvCuSeqLensSize, seqUsedKv, constInfo.kvSeqUsedSize,
                           constInfo.maxSeqlenKv);

        bool needClearOutput = true;
        if (constInfo.useInternalSchedule || fiaMetaData == nullptr) {
            constInfo.useInternalSchedule = 1U;
            needClearOutput = false;
            {
                bool allOneM = (constInfo.bSize > 0U);
                for (uint32_t b = 0; b < constInfo.bSize; ++b) {
                    uint64_t s1 = qSeqLensTool.GetActualSeqLength(b);
                    uint64_t s2 = kvSeqLensTool.GetActualSeqLength(b);
                    if ((s1 > 0ULL && s2 == 0ULL) || (LAYOUT_Q != QFA_LAYOUT::TND && s1 < constInfo.s1Size)) {
                        needClearOutput = true;
                    }
                    uint32_t mPerN2 =
                        static_cast<uint32_t>((s1 * constInfo.gSize + curMBaseSize_ - 1ULL) / curMBaseSize_);
                    if (mPerN2 != 1U) {
                        allOneM = false;
                    }
                }
                isUniformSingleMPerBatch_ = allOneM;
                if (LAYOUT_Q == QFA_LAYOUT::TND &&
                    qSeqLensTool.cuSeqLensParser.GetTBase(constInfo.bSize) < constInfo.t1Size) {
                    needClearOutput = true;
                }
            }
            totalMTasks_ = ComputeTotalMTasks();
            constInfo.totalMTasks = totalMTasks_;
            if (constInfo.numSplits > 1U) {
                uint32_t totalUnits = totalMTasks_ * constInfo.numSplits;
                internalUStart_ = (constInfo.aicIdx * totalUnits) / constInfo.coreNum;
                internalUEnd_ = ((constInfo.aicIdx + 1U) * totalUnits) / constInfo.coreNum;
                sectionNum_ = (internalUEnd_ > internalUStart_) ? (internalUEnd_ - internalUStart_) : 0U;
            } else if (HAS_MASK && totalMTasks_ >= 2U * constInfo.coreNum) {
                useZigzagSchedule_ = true;
                maxZigzagWaves_ = (totalMTasks_ + constInfo.coreNum - 1U) / constInfo.coreNum;
                sectionNum_ = (constInfo.aicIdx < totalMTasks_) ? 1U : 0U;
            } else {
                internalUStart_ = (constInfo.aicIdx * totalMTasks_) / constInfo.coreNum;
                internalUEnd_ = ((constInfo.aicIdx + 1U) * totalMTasks_) / constInfo.coreNum;
                sectionNum_ = (internalUEnd_ > internalUStart_) ? 1U : 0U;
            }
        } else {
            sectionNum_ = ((__gm__ uint32_t *)fiaMetaData)[0];
            faMetaDataGm.SetGlobalBuffer((__gm__ uint32_t *)(fiaMetaData + FA_METADATA_HEADER_OFFSET),
                                         FA_AIC_CORE_NUM * 16U * sectionNum_);
            fdMetaDataGm.SetGlobalBuffer(
                (__gm__ uint32_t *)(fiaMetaData + FA_METADATA_HEADER_OFFSET +
                                    FLASH_ATTN_METADATA_SIZE * FA_AIC_CORE_NUM * sectionNum_ * sizeof(uint32_t)),
                FA_AIV_CORE_NUM * 16U * sectionNum_);
        }

        __gm__ uint8_t *userWs = GetUserWorkspace(workspace);
        if ASCEND_IS_AIC {
            cubeBlock.InitInput(query, key, value, dequantScaleQuery, dequantScaleKey, dequantScaleValue, blockTable,
                                qResidual, qResidualDescale);
            cubeBlock.InitQScaleWorkspace(userWs);
        } else {
            vectorBlock.InitInput(attentionOut, softmaxLse, learnableSink);
            vectorBlock.InitWorkspace(userWs);
            if (!constInfo.useInternalSchedule || needClearOutput) {
                vectorBlock.ClearOutput();
            }
        }
    }

    __aicore__ inline void InitConstInfo()
    {
        if ASCEND_IS_AIC {
            constInfo.aicIdx = GetBlockIdx();
        } else {
            constInfo.aivIdx = GetBlockIdx();
            constInfo.aicIdx = GetBlockIdx() / GetSubBlockNum();
            constInfo.subBlockIdx = GetSubBlockIdx();
        }

        auto fiaBaseParams = this->tilingData->flashAttnBaseParams;
        auto fiaAttenMaskParams = this->tilingData->flashAttnAttenMaskParams;
        auto fiaPageAttentionParams = this->tilingData->flashAttnPageAttentionParams;
        auto fiaWorkspaceParams = this->tilingData->flashAttnWorkspaceParams;
        auto fiaEmptyTensorParams = this->tilingData->flashAttnEmptyTensorParams;

        constInfo.bSize = fiaBaseParams.bSize;
        constInfo.t1Size = fiaBaseParams.t1Size;
        constInfo.t2Size = fiaBaseParams.t2Size;
        constInfo.n2Size = fiaBaseParams.n2Size;
        constInfo.gSize = fiaBaseParams.gSize;
        constInfo.s1Size = fiaBaseParams.s1Size;
        constInfo.s2Size = fiaBaseParams.s2Size;
        constInfo.dSize = fiaBaseParams.dSize;
        constInfo.dSizeV = fiaBaseParams.dSizeV;
        constInfo.qCuSeqLensSize = fiaBaseParams.qCuSeqLensSize;
        constInfo.kvCuSeqLensSize = fiaBaseParams.kvCuSeqLensSize;
        constInfo.qSeqUsedSize = fiaBaseParams.qSeqUsedSize;
        constInfo.kvSeqUsedSize = fiaBaseParams.kvSeqUsedSize;

        constInfo.maxSeqlenQ =
            (fiaBaseParams.maxSeqlenQ >= 0) ? static_cast<uint64_t>(fiaBaseParams.maxSeqlenQ) : constInfo.s1Size;
        constInfo.maxSeqlenKv =
            (fiaBaseParams.maxSeqlenKv >= 0) ? static_cast<uint64_t>(fiaBaseParams.maxSeqlenKv) : constInfo.s2Size;
        constInfo.scaleValue = static_cast<float>(fiaBaseParams.scaleValue);
        constInfo.coreNum = fiaBaseParams.coreNum;

        constInfo.sparseMode = fiaAttenMaskParams.sparseMode;
        constInfo.preTokens = fiaAttenMaskParams.winLefts;
        constInfo.nextTokens = fiaAttenMaskParams.winRights;
        constInfo.attenMaskS1Size = fiaAttenMaskParams.attenMaskS1Size;
        constInfo.attenMaskS2Size = fiaAttenMaskParams.attenMaskS2Size;

        constInfo.accumOutSize = fiaWorkspaceParams.accumOutSize;
        constInfo.logSumExpSize = fiaWorkspaceParams.logSumExpSize;
        constInfo.keyStrideBn = fiaBaseParams.keyStrideBn;
        constInfo.keyStrideN2 = fiaBaseParams.keyStrideN2;
        constInfo.valueStrideBn = fiaBaseParams.valueStrideBn;
        constInfo.valueStrideN2 = fiaBaseParams.valueStrideN2;
        constInfo.kDescaleStrideBn = fiaBaseParams.kDescaleStrideBn;
        constInfo.kDescaleStrideN2 = fiaBaseParams.kDescaleStrideN2;
        constInfo.vDescaleStrideBn = fiaBaseParams.vDescaleStrideBn;
        constInfo.vDescaleStrideN2 = fiaBaseParams.vDescaleStrideN2;
        // pageAttention
        if constexpr (PAGE_ATTENTION) {
            constInfo.maxBlockNumPerBatch = fiaPageAttentionParams.maxBlockNumPerBatch;
            constInfo.blockSize = fiaPageAttentionParams.blockSize;
            constInfo.paLayoutType = fiaPageAttentionParams.paLayoutType;
        }
        // LSE
        constInfo.isSoftmaxLseEnable = fiaBaseParams.isSoftMaxLseEnable;
        constInfo.enableDualResidualQ = fiaBaseParams.enableDualResidualQ;
        constInfo.pScaleMode = fiaBaseParams.pScaleMode;
        constInfo.kvSkipPrefix = fiaBaseParams.kvSkipPrefix;
        constInfo.kvTailAlign = fiaBaseParams.kvTailAlign;
        // Zero-AICPU O(1) schedule & Split-KV FlashDecode
        constInfo.useInternalSchedule = fiaBaseParams.useInternalSchedule;
        constInfo.qDescaleIsN2TGD = fiaBaseParams.qDescaleIsN2TGD;
        constInfo.mTileSize = (fiaBaseParams.mTileSize > 0U) ? fiaBaseParams.mTileSize : mBaseSize;
        constInfo.numSplits = (fiaBaseParams.numSplits > 0U) ? fiaBaseParams.numSplits : 1U;
        constInfo.partialOutOffset = fiaBaseParams.partialOutOffset;
        constInfo.partialMaxOffset = fiaBaseParams.partialMaxOffset;
        constInfo.partialSumOffset = fiaBaseParams.partialSumOffset;
    }

    __aicore__ inline uint32_t ComputeTotalMTasks() const
    {
        if (constInfo.qSeqUsedSize == 0U && LAYOUT_Q != QFA_LAYOUT::TND) {
            uint64_t gS1 = static_cast<uint64_t>(constInfo.maxSeqlenQ) * constInfo.gSize;
            uint32_t mPerBN2 = static_cast<uint32_t>((gS1 + curMBaseSize_ - 1ULL) / curMBaseSize_);
            return constInfo.bSize * constInfo.n2Size * mPerBN2;
        }
        if (isUniformSingleMPerBatch_) {
            return constInfo.bSize * constInfo.n2Size;
        }
        // Prefix array removed to keep AIC stack compact; fall through to exact loop.
        uint32_t total = 0U;
        for (uint32_t b = 0; b < constInfo.bSize; ++b) {
            uint64_t s1 = qSeqLensTool.GetActualSeqLength(b);
            uint32_t mPerN2 = static_cast<uint32_t>((s1 * constInfo.gSize + curMBaseSize_ - 1ULL) / curMBaseSize_);
            total += mPerN2 * constInfo.n2Size;
        }
        return total;
    }

    __aicore__ inline void MapMTaskToBN2GS1(uint32_t mTaskIdx, uint32_t &bN2Out, uint32_t &gS1Out) const
    {
        if (constInfo.qSeqUsedSize == 0U && LAYOUT_Q != QFA_LAYOUT::TND) {
            uint64_t gS1 = static_cast<uint64_t>(constInfo.maxSeqlenQ) * constInfo.gSize;
            uint32_t mPerBN2 = static_cast<uint32_t>((gS1 + curMBaseSize_ - 1ULL) / curMBaseSize_);
            if (mPerBN2 == 0U) {
                bN2Out = 0U;
                gS1Out = 0U;
                return;
            }
            bN2Out = mTaskIdx / mPerBN2;
            gS1Out = mTaskIdx % mPerBN2;
            return;
        }
        if (isUniformSingleMPerBatch_) {
            bN2Out = mTaskIdx;
            gS1Out = 0U;
            return;
        }
        // Prefix array removed to keep AIC stack compact; fall through to exact loop.
        uint32_t rem = mTaskIdx;
        for (uint32_t b = 0; b < constInfo.bSize; ++b) {
            uint64_t s1 = qSeqLensTool.GetActualSeqLength(b);
            uint32_t mPerN2 = static_cast<uint32_t>((s1 * constInfo.gSize + curMBaseSize_ - 1ULL) / curMBaseSize_);
            uint32_t batchTasks = mPerN2 * constInfo.n2Size;
            if (rem < batchTasks) {
                bN2Out = b * constInfo.n2Size + rem / mPerN2;
                gS1Out = rem % mPerN2;
                return;
            }
            rem -= batchTasks;
        }
        bN2Out = constInfo.bSize * constInfo.n2Size;
        gS1Out = 0U;
    }

    __aicore__ inline void GetEffectiveKvBounds(int64_t s2Len, int64_t &kvLo, int64_t &kvHi) const
    {
        kvLo = static_cast<int64_t>(constInfo.kvSkipPrefix);
        uint32_t tailAlign = constInfo.kvTailAlign & 0xFFFFU;
        uint32_t extraFullPages = (constInfo.kvTailAlign >> 16U) & 0xFFFFU;
        if (tailAlign > 0U) {
            int64_t fullPages = s2Len / static_cast<int64_t>(tailAlign);
            int64_t fp4Pages = (fullPages > static_cast<int64_t>(extraFullPages))
                                   ? (fullPages - static_cast<int64_t>(extraFullPages))
                                   : 0;
            kvHi = fp4Pages * static_cast<int64_t>(tailAlign);
        } else {
            kvHi = s2Len;
        }
        if (kvHi < kvLo) {
            kvHi = kvLo;
        }
    }

    __aicore__ inline void CalcActiveS2RangeForTile(uint32_t bN2, uint32_t gS1, uint32_t &outStart, uint32_t &outEnd)
    {
        uint32_t bIdx = bN2 / constInfo.n2Size;
        int64_t s1Len = static_cast<int64_t>(qSeqLensTool.GetActualSeqLength(bIdx));
        int64_t s2Len = static_cast<int64_t>(kvSeqLensTool.GetActualSeqLength(bIdx));
        if (s1Len <= 0 || s2Len <= 0) {
            outStart = 0U;
            outEnd = 0U;
            return;
        }
        int64_t kvLo = 0;
        int64_t kvHi = s2Len;
        GetEffectiveKvBounds(s2Len, kvLo, kvHi);
        if (kvHi <= kvLo) {
            outStart = 0U;
            outEnd = 0U;
            return;
        }
        if constexpr (!HAS_MASK) {
            outStart = static_cast<uint32_t>(kvLo) / s2BaseSize;
            outEnd = static_cast<uint32_t>(kvHi - 1) / s2BaseSize + 1U;
            return;
        }
        int64_t preTokenLeftUp = 0;
        int64_t nextTokenLeftUp = 0;
        GetPreNextTokenLeftUp(s1Len, s2Len, preTokenLeftUp, nextTokenLeftUp);
        int64_t s1GFirstToken = static_cast<int64_t>(gS1) * static_cast<int64_t>(curMBaseSize_);
        int64_t s1GLastToken =
            AttentionCommon::Min(s1GFirstToken + static_cast<int64_t>(curMBaseSize_),
                                 s1Len * static_cast<int64_t>(constInfo.gSize)) -
            1;
        int64_t s1FirstToken = 0;
        int64_t s1LastToken = 0;
        if constexpr (LAYOUT_Q == QFA_LAYOUT::BSND || LAYOUT_Q == QFA_LAYOUT::TND) {
            s1FirstToken = s1GFirstToken / static_cast<int64_t>(constInfo.gSize);
            s1LastToken = s1GLastToken / static_cast<int64_t>(constInfo.gSize);
        } else {
            if (s1GFirstToken / s1Len == s1GLastToken / s1Len) {
                s1FirstToken = s1GFirstToken % s1Len;
                s1LastToken = s1GLastToken % s1Len;
            } else {
                s1FirstToken = 0;
                s1LastToken = s1Len - 1;
            }
        }
        int64_t s2FirstToken = (constInfo.sparseMode == 0U) ? kvLo : (s1FirstToken - preTokenLeftUp);
        int64_t s2LastToken = (constInfo.sparseMode == 0U) ? (kvHi - 1) : (s1LastToken + nextTokenLeftUp);
        if (s2FirstToken >= kvHi || s2LastToken < kvLo || s2LastToken < s2FirstToken) {
            outStart = 0U;
            outEnd = 0U;
            return;
        }
        s2FirstToken = ClipSInnerToken(s2FirstToken, kvLo, kvHi - 1);
        s2LastToken = ClipSInnerToken(s2LastToken, kvLo, kvHi - 1);
        outStart = static_cast<uint32_t>(s2FirstToken) / s2BaseSize;
        outEnd = static_cast<uint32_t>(s2LastToken) / s2BaseSize + 1U;
    }

    __aicore__ inline uint32_t GetFAMetaDataIndex(uint32_t coreIdx, uint32_t metaIdx, uint32_t sectionIdx)
    {
        // AICPU metadata format: 16 fields per AIC core, 0-indexed (no leading CORE_ENABLE).
        // Kernel field constants ( FLASH_ATTN_BN2_START_INDEX=1, etc.) are 1-based, so subtract 1.
        return FLASH_ATTN_METADATA_SIZE * FA_AIC_CORE_NUM * sectionIdx + 16U * coreIdx + metaIdx;
    }

    __aicore__ inline uint32_t GetFDMetaDataIndex(uint32_t coreIdx, uint32_t metaIdx, uint32_t sectionIdx)
    {
        return FA_FD_METADATA_SIZE * FA_AIV_CORE_NUM * sectionIdx + FA_FD_METADATA_SIZE * coreIdx + metaIdx;
    }

    __aicore__ inline void FlashAttention(uint32_t sectionIdx)
    {
        if (constInfo.aicIdx >= constInfo.coreNum) {
            return;
        }

        GetFASectionInfo(sectionIdx);
        RunInfo taskRunInfo[PRELOAD_TASK_CACHE_SIZE] = {};

        // Reset pipeline state for each section to avoid cross-section deadlock
        uint32_t createdTaskCount = 0;
        uint32_t executedTaskCount = 0;
        uint32_t validTaskCount = 0;
        mloop = 0;
        headS2Split = false;
        tailS2Split = false;
        cachedBN2Cur_ = 0xFFFFFFFFU;
        cachedGS1Cur_ = 0xFFFFFFFFU;
        prevBIdx = 0xFFFFFFFFU;
        ringIdx0_ = 0;
        ringIdx3_ = PRELOAD_TASK_CACHE_SIZE - DELAY_P_SCALE_N;
        ringIdx20_ = PRELOAD_TASK_CACHE_SIZE - PRELOAD_N;
        createRingIdx_ = 0;
        createPRingIdx_ = 0;

        uint32_t bN2Cur = bN2Start_;
        uint32_t gS1Cur = gS1OStart_;
        uint32_t s2Cur = s2OStart_;
        prevBN2Idx = 0xFFFFFFFFU;
        prevGS1Idx = 0xFFFFFFFFU;
        curS2Start = 0U;
        curS2End = 0U;
        cachedS2LoopTimes_ = 0U;
        cachedGS1LoopTimes_ = 0U;

        bool shouldDispatchTask = true;
        while (shouldDispatchTask || validTaskCount) {
            // 分发任务
            shouldDispatchTask = ShouldDispatchTask(bN2Cur, gS1Cur, s2Cur);
            if ASCEND_IS_AIC {
                if (likely(shouldDispatchTask && bN2Cur == prevBN2Idx && gS1Cur == prevGS1Idx &&
                           cachedS2LoopTimes_ != 0U && cachedGS1LoopTimes_ != 0U &&
                           executedTaskCount >= PRELOAD_N && validTaskCount == PRELOAD_N &&
                           createRingIdx_ == ringIdx0_ && s2Cur >= curS2Start + PRELOAD_N &&
                           curS2End > s2Cur + PRELOAD_TASK_CACHE_SIZE &&
                           cubeBlock.CanRunAicInteriorBurst(cachedN2Idx_, cachedActMSize_))) {
                    uint32_t s2FullEnd = cachedEffS2End_ >> 8;
                    uint32_t s2LastFast = (curS2End - 1U < s2FullEnd) ? (curS2End - 1U) : s2FullEnd;
                    if (s2LastFast >= s2Cur + PRELOAD_TASK_CACHE_SIZE &&
                        taskRunInfo[ringIdx20_].pBufIdx == createPRingIdx_) {
                        int32_t paBlkRing[PRELOAD_TASK_CACHE_SIZE];
                        uint8_t flagsRing[PRELOAD_TASK_CACHE_SIZE];
                        bool allReady = true;
                        for (uint32_t k = 0U; k < PRELOAD_TASK_CACHE_SIZE; ++k) {
                            paBlkRing[k] = taskRunInfo[k].paBlockIdx;
                            flagsRing[k] = static_cast<uint8_t>(
                                taskRunInfo[k].isC2Sync |
                                (taskRunInfo[k].isUpdatePScale << 1) |
                                (taskRunInfo[k].pscaleNum << 2) |
                                (taskRunInfo[k].tileMaxIdx << 3));
                            if (k != ringIdx0_) {
                                if (!taskRunInfo[k].isValid || taskRunInfo[k].paBlockIdx < 0 ||
                                    taskRunInfo[k].actSingleLoopS2Size != 256U) {
                                    allReady = false;
                                }
                            }
                        }
                        if (likely(allReady)) {
                            uint32_t burstStart = s2Cur;
                            uint32_t lp = executedTaskCount;
                            cubeBlock.RunAicInteriorBurst(
                                cachedBIdx_, cachedActMSize_, curS2Start, burstStart, s2LastFast,
                                paBlkRing, flagsRing,
                                ringIdx0_, ringIdx3_, ringIdx20_, createPRingIdx_,
                                lp, tileLoopIdx, tileMaxIdx, pscaleNum);
                            uint32_t burstCnt = s2LastFast - burstStart;
                            createdTaskCount += burstCnt;
                            executedTaskCount = lp;
                            createRingIdx_ = ringIdx0_;
                            s2Cur = s2LastFast;
                            uint32_t slot = ringIdx20_;
                            uint32_t pIdx = createPRingIdx_;
                            for (uint32_t k = 0U; k < PRELOAD_N; ++k) {
                                uint32_t s2k = s2LastFast - PRELOAD_N + k;
                                uint32_t loopk = createdTaskCount - PRELOAD_N + k;
                                uint8_t fk = flagsRing[slot];
                                RunInfo &dst = taskRunInfo[slot];
                                dst.loop = loopk;
                                dst.mloop = mloop;
                                dst.bIdx = cachedBIdx_;
                                dst.n2Idx = 0U;
                                dst.gS1Idx = gS1Cur * curMBaseSize_;
                                dst.s2Idx = s2k << 8;
                                dst.actMSize = static_cast<uint16_t>(cachedActMSize_);
                                dst.actSingleLoopS2Size = 256U;
                                dst.isValid = 1U;
                                dst.isFirstS2Loop = 0U;
                                dst.isLastS2Loop = 0U;
                                dst.isC2Sync = fk & 1U;
                                dst.isUpdatePScale = (fk >> 1) & 1U;
                                dst.pscaleNum = (fk >> 2) & 1U;
                                dst.tileMaxIdx = (fk >> 3) & 3U;
                                dst.pBufIdx = static_cast<uint8_t>(pIdx);
                                dst.paBlockIdx = paBlkRing[slot];
                                if (++slot == PRELOAD_TASK_CACHE_SIZE) { slot = 0U; }
                                if (++pIdx == 20U) { pIdx = 0U; }
                            }
                            taskRunInfo[createRingIdx_].isValid = 0U;
                            continue;
                        }
                    }
                }
            }
            if (shouldDispatchTask) {
                TASK_DEAL_MODE taskDealMode;
                if (likely(s2Cur > curS2Start && s2Cur < curS2End && bN2Cur == prevBN2Idx &&
                           gS1Cur == prevGS1Idx && cachedS2LoopTimes_ != 0U && cachedGS1LoopTimes_ != 0U)) {
                    taskDealMode = TASK_DEAL_MODE::CREATE_TASK;
                } else {
                    taskDealMode = GetTaskDealMode(bN2Cur, gS1Cur, s2Cur);
                }
                if (taskDealMode == TASK_DEAL_MODE::CREATE_TASK) {
                    // 创建任务
                    CreateTask(createdTaskCount, bN2Cur, gS1Cur, s2Cur, taskRunInfo);
                    createdTaskCount++;
                    validTaskCount++;
                    UpdateAxisInfo(taskDealMode, bN2Cur, gS1Cur, s2Cur);
                } else if (taskDealMode == TASK_DEAL_MODE::DEAL_ZERO) {
                    if ASCEND_IS_AIV {
                        // vectorBlock.DealZeroActSeqLen(bN2Cur);
                    }
                    UpdateAxisInfo(taskDealMode, bN2Cur, gS1Cur, s2Cur);
                    continue;
                } else {
                    UpdateAxisInfo(taskDealMode, bN2Cur, gS1Cur, s2Cur);
                    continue;
                }
            }
            // 执行任务
            if (validTaskCount) {
                ExecuteTask(executedTaskCount, taskRunInfo);
                executedTaskCount++;
                if (executedTaskCount > PRELOAD_N) {
                    validTaskCount--;
                }
            }
        }
    }

    __aicore__ inline uint32_t GetZigzagMTask(uint32_t wave) const
    {
        return (wave & 1U) ? ((wave + 1U) * constInfo.coreNum - 1U - constInfo.aicIdx)
                           : (wave * constInfo.coreNum + constInfo.aicIdx);
    }

    __aicore__ inline bool ShouldDispatchTask(uint32_t bN2Cur, uint32_t gS1Cur, uint32_t s2Cur)
    {
        if (useZigzagSchedule_) {
            return curZigzagWave_ < maxZigzagWaves_;
        }
        if (bN2Cur != bN2End_) {
            return bN2Cur < bN2End_;
        }
        if (gS1Cur != gS1OEnd_) {
            return gS1Cur < gS1OEnd_;
        }
        return s2Cur < s2OEnd_;
    }

    __aicore__ inline void CalcCurS2StartEndNoSparse(uint32_t bN2Cur, uint32_t gS1Cur)
    {
        int64_t kvLo = 0;
        int64_t kvHi = static_cast<int64_t>(actSeqLensKv);
        GetEffectiveKvBounds(static_cast<int64_t>(actSeqLensKv), kvLo, kvHi);
        if (kvHi <= kvLo) {
            curS2Start = 0U;
            curS2End = 0U;
            return;
        }
        uint32_t s2StartBase = static_cast<uint32_t>(kvLo) / s2BaseSize;
        uint32_t s2EndBase = static_cast<uint32_t>(kvHi - 1) / s2BaseSize + 1U;
        curS2Start = s2StartBase;
        curS2End = s2EndBase;

        if ((bN2Cur == bN2Start_) && (gS1Cur == gS1OStart_)) {
            headS2Split = s2OStart_ > s2StartBase;
            curS2Start = AttentionCommon::Max(s2StartBase, s2OStart_);
        }

        if ((bN2Cur == bN2End_) && (gS1Cur == gS1OEnd_)) {
            tailS2Split = s2OEnd_ != 0U;
            curS2End = s2OEnd_ > 0U ? AttentionCommon::Min(s2EndBase, s2OEnd_) : s2EndBase;
        }
    }

    __aicore__ inline void GetPreNextTokenLeftUp(int64_t actSeqLensQ, int64_t actSeqLensKv, int64_t &preTokenLeftUp,
                                                 int64_t &nextTokenLeftUp)
    {
        constexpr uint32_t SPARSE_RIGHT_DOWN_CAUSAL = 3U;
        constexpr uint32_t SPARSE_BAND = 4U;
        constexpr uint32_t SPARSE_TREE = 9U;
        preTokenLeftUp = constInfo.preTokens;
        nextTokenLeftUp = constInfo.nextTokens;
        if (constInfo.sparseMode == SPARSE_BAND) {
            preTokenLeftUp = AttentionCommon::Max(-actSeqLensQ, preTokenLeftUp);
            preTokenLeftUp = AttentionCommon::Min(preTokenLeftUp, actSeqLensKv);
            nextTokenLeftUp = AttentionCommon::Max(-actSeqLensKv, nextTokenLeftUp);
            nextTokenLeftUp = AttentionCommon::Min(nextTokenLeftUp, actSeqLensQ);
            preTokenLeftUp = actSeqLensQ - actSeqLensKv + preTokenLeftUp;
        }
        if (constInfo.sparseMode == SPARSE_RIGHT_DOWN_CAUSAL || constInfo.sparseMode == SPARSE_TREE) {
            nextTokenLeftUp = actSeqLensKv - actSeqLensQ;
        } else if (constInfo.sparseMode == SPARSE_BAND) {
            nextTokenLeftUp = actSeqLensKv - actSeqLensQ + nextTokenLeftUp;
        }
    }

    __aicore__ inline int64_t ClipSInnerToken(int64_t token, int64_t minToken, int64_t maxToken)
    {
        if (token < minToken) {
            return minToken;
        }
        if (token > maxToken) {
            return maxToken;
        }
        return token;
    }

    __aicore__ inline void CalcCurS2StartEndWithSparse(uint32_t bN2Cur, uint32_t gS1Cur)
    {
        int64_t preTokenLeftUp = 0;
        int64_t nextTokenLeftUp = 0;
        GetPreNextTokenLeftUp(actSeqLensQ, actSeqLensKv, preTokenLeftUp, nextTokenLeftUp);

        int64_t s1GFirstToken = static_cast<int64_t>(gS1Cur) * static_cast<int64_t>(curMBaseSize_);
        int64_t s1GLastToken =
            AttentionCommon::Min(s1GFirstToken + static_cast<int64_t>(curMBaseSize_),
                                 static_cast<int64_t>(actSeqLensQ) * static_cast<int64_t>(constInfo.gSize)) -
            1;
        int64_t s1FirstToken = 0;
        int64_t s1LastToken = 0;
        if constexpr (LAYOUT_Q == QFA_LAYOUT::BSND || LAYOUT_Q == QFA_LAYOUT::TND) {
            s1FirstToken = s1GFirstToken / static_cast<int64_t>(constInfo.gSize);
            s1LastToken = s1GLastToken / static_cast<int64_t>(constInfo.gSize);
        } else {
            if (s1GFirstToken / static_cast<int64_t>(actSeqLensQ) ==
                s1GLastToken / static_cast<int64_t>(actSeqLensQ)) {
                s1FirstToken = s1GFirstToken % static_cast<int64_t>(actSeqLensQ);
                s1LastToken = s1GLastToken % static_cast<int64_t>(actSeqLensQ);
            } else {
                s1FirstToken = 0;
                s1LastToken = static_cast<int64_t>(actSeqLensQ);
            }
        }

        int64_t kvLo = 0;
        int64_t kvHi = static_cast<int64_t>(actSeqLensKv);
        GetEffectiveKvBounds(static_cast<int64_t>(actSeqLensKv), kvLo, kvHi);
        if (kvHi <= kvLo) {
            curS2Start = 0U;
            curS2End = 0U;
            return;
        }
        int64_t s2FirstToken = (constInfo.sparseMode == 0U) ? kvLo : (s1FirstToken - preTokenLeftUp);
        int64_t s2LastToken = (constInfo.sparseMode == 0U) ? (kvHi - 1) : (s1LastToken + nextTokenLeftUp);
        if (s2FirstToken >= kvHi || s2LastToken < kvLo || s2LastToken < s2FirstToken) {
            curS2Start = 0U;
            curS2End = 0U;
            return;
        }
        s2FirstToken = ClipSInnerToken(s2FirstToken, kvLo, kvHi - 1);
        s2LastToken = ClipSInnerToken(s2LastToken, kvLo, kvHi - 1);

        uint32_t s2StartWithSparse = static_cast<uint32_t>(s2FirstToken) / s2BaseSize;
        uint32_t s2EndWithSparse = static_cast<uint32_t>(s2LastToken) / s2BaseSize + 1U;
        curS2Start = s2StartWithSparse;
        curS2End = s2EndWithSparse;

        if (bN2Cur == bN2Start_ && gS1Cur == gS1OStart_) {
            headS2Split = s2OStart_ > s2StartWithSparse;
            curS2Start = AttentionCommon::Max(s2StartWithSparse, s2OStart_);
        }
        if (bN2Cur == bN2End_ && gS1Cur == gS1OEnd_) {
            tailS2Split = s2OEnd_ > 0U;
            curS2End = s2OEnd_ > 0U ? AttentionCommon::Min(s2EndWithSparse, s2OEnd_) : s2EndWithSparse;
        }
    }

    __aicore__ inline void RefreshRowCache(bool isFirstTask, uint32_t bN2Cur, uint32_t gS1Cur)
    {
        uint32_t bIdx = (constInfo.n2Size == 1U) ? bN2Cur : (bN2Cur / constInfo.n2Size);
        uint32_t n2Idx = (constInfo.n2Size == 1U) ? 0U : (bN2Cur - bIdx * constInfo.n2Size);
        if (isFirstTask || prevBIdx != bIdx) {
            prevBIdx = bIdx;
            actSeqLensQ = qSeqLensTool.GetActualSeqLength(bIdx);
            actSeqLensKv = kvSeqLensTool.GetActualSeqLength(bIdx);
            cachedS2LoopTimes_ = static_cast<uint32_t>((actSeqLensKv + (s2BaseSize - 1U)) >> 8);
            uint64_t gS1Size = actSeqLensQ * constInfo.gSize;
            cachedGS1LoopTimes_ = static_cast<uint32_t>((gS1Size + curMBaseSize_ - 1ULL) / curMBaseSize_);
            int64_t effKvLo = 0;
            int64_t effKvHi = static_cast<int64_t>(actSeqLensKv);
            GetEffectiveKvBounds(static_cast<int64_t>(actSeqLensKv), effKvLo, effKvHi);
            cachedEffS2End_ = static_cast<uint32_t>(effKvHi);
        }
        cachedBIdx_ = bIdx;
        cachedN2Idx_ = n2Idx;
        uint32_t gS1Idx = gS1Cur * curMBaseSize_;
        if constexpr (LAYOUT_Q == QFA_LAYOUT::BSND || LAYOUT_Q == QFA_LAYOUT::TND) {
            cachedS1Idx_ = gS1Idx / constInfo.gSize;
        } else {
            cachedS1Idx_ = (actSeqLensQ == 0ULL) ? 0U : (gS1Idx % static_cast<uint32_t>(actSeqLensQ));
        }
        uint64_t gS1Size = actSeqLensQ * constInfo.gSize;
        uint32_t actM = curMBaseSize_;
        if ((static_cast<uint64_t>(gS1Cur + 1U) * curMBaseSize_) > gS1Size) {
            uint64_t tailM = (gS1Size > static_cast<uint64_t>(gS1Idx)) ? (gS1Size - static_cast<uint64_t>(gS1Idx)) : curMBaseSize_;
            actM = (tailM < curMBaseSize_) ? static_cast<uint32_t>(tailM) : curMBaseSize_;
        }
        cachedActMSize_ = actM;
        cachedBN2Cur_ = bN2Cur;
        cachedGS1Cur_ = gS1Cur;
        if (cachedS2LoopTimes_ != 0U && cachedGS1LoopTimes_ != 0U) {
            if constexpr (!HAS_MASK) {
                CalcCurS2StartEndNoSparse(bN2Cur, gS1Cur);
            } else {
                CalcCurS2StartEndWithSparse(bN2Cur, gS1Cur);
            }
        }
        prevBN2Idx = bN2Cur;
        prevGS1Idx = gS1Cur;
    }

    __aicore__ inline TASK_DEAL_MODE GetTaskDealMode(uint32_t bN2Cur, uint32_t gS1Cur, uint32_t s2Cur)
    {
        bool isFirstTask = (bN2Cur == bN2Start_) && (gS1Cur == gS1OStart_) && (s2Cur == s2OStart_);
        if (unlikely(isFirstTask || bN2Cur != prevBN2Idx || gS1Cur != prevGS1Idx)) {
            RefreshRowCache(isFirstTask, bN2Cur, gS1Cur);
        }
        if (unlikely(cachedS2LoopTimes_ == 0U || cachedGS1LoopTimes_ == 0U)) {
            if (gS1Cur == 0 && s2Cur == 0) {
                return TASK_DEAL_MODE::DEAL_ZERO;
            }
            return TASK_DEAL_MODE::SKIP_ZERO;
        }

        if (s2Cur < curS2Start && curS2Start < curS2End) {
            return TASK_DEAL_MODE::NOT_START;
        }

        if (s2Cur < curS2Start || s2Cur >= curS2End) {
            return TASK_DEAL_MODE::SKIP_REMAINING_S2;
        }
        if (s2Cur == curS2Start) {
            mloop++;
        }

        return TASK_DEAL_MODE::CREATE_TASK;
    }

    __aicore__ inline void ExecuteTask(uint64_t loop, RunInfo taskRunInfo[PRELOAD_TASK_CACHE_SIZE])
    {
        RunInfo &runInfo0 = taskRunInfo[ringIdx0_];
        RunInfo &runInfo3 = taskRunInfo[ringIdx3_];
        RunInfo &runInfo20 = taskRunInfo[ringIdx20_];

        if ASCEND_IS_AIC {
            if (likely(loop >= PRELOAD_N && runInfo20.isValid && runInfo0.isValid &&
                       !runInfo0.isFirstS2Loop && !runInfo0.isLastS2Loop &&
                       runInfo20.actSingleLoopS2Size == 256U && runInfo0.actSingleLoopS2Size == 256U)) {
                uint32_t bV = cubeBlock.AllocKvBuf();
                uint32_t bK = cubeBlock.AllocKvBuf();
                // Issue BOTH MTE2 DMAs upfront before waiting on AIV cross-core flags
                cubeBlock.PrefetchVAndScaleToL1Buf(runInfo20, 256U, bV);
                cubeBlock.PrefetchKAndScaleToL1Buf(runInfo0, bK);
                if (runInfo20.isC2Sync) {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_PSCALE_C2_0 + runInfo20.pscaleNum);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_PSCALE_C2_0 + runInfo20.pscaleNum + 16);
                }
                if (runInfo20.isUpdatePScale) {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2 + 16);
                }
                cubeBlock.ComputeMm2FromL1Buf(runInfo20, 256U, bV);
                if (runInfo20.isUpdatePScale) {
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2 + 16);
                }
                runInfo20.isValid = 0;

                if (loop >= DELAY_P_SCALE_N && runInfo3.isValid && runInfo3.isUpdatePScale) {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_UB_TO_L1 +
                                                              (runInfo3.tileMaxIdx >> 1));
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_UB_TO_L1 +
                                                              (runInfo3.tileMaxIdx >> 1) + 16);
                    CopyGMaxL1ToUb(runInfo3);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_L1_TO_UB +
                                                             (runInfo3.tileMaxIdx >> 1));
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_L1_TO_UB +
                                                             (runInfo3.tileMaxIdx >> 1) + 16);
                    if (runInfo3.tileMaxIdx == 3) {
                        CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_UB_L1);
                        CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_UB_L1 + 16);
                    }
                }

                uint32_t mm1ResBufId = (runInfo0.loop >> 1) & 1U;
                uint32_t subBlockIdx = runInfo0.loop & 1U;
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[mm1ResBufId] + subBlockIdx * 16);
                cubeBlock.ComputeMm1FromL1Buf(runInfo0, bK);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[mm1ResBufId] + subBlockIdx * 16);
                if (++ringIdx0_ == PRELOAD_TASK_CACHE_SIZE) { ringIdx0_ = 0; }
                if (++ringIdx3_ == PRELOAD_TASK_CACHE_SIZE) { ringIdx3_ = 0; }
                if (++ringIdx20_ == PRELOAD_TASK_CACHE_SIZE) { ringIdx20_ = 0; }
                return;
            }
        }

        if (loop >= PRELOAD_N && runInfo20.isValid) {
            if ASCEND_IS_AIC {
                if (runInfo20.isC2Sync) {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_PSCALE_C2_0 + runInfo20.pscaleNum);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_PSCALE_C2_0 + runInfo20.pscaleNum + 16);
                }
                if (runInfo20.isUpdatePScale) {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2 + 16);
                }
                ComputeMm2(runInfo20);
                if (runInfo20.isUpdatePScale) {
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2 + 16);
                }
            } else {
                if (runInfo20.isUpdatePScale) {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_C2_V2);
                    ComputeVec2(runInfo20);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V2_C2);
                }
            }
            runInfo20.isValid = 0;
        }

        if (loop >= DELAY_P_SCALE_N && runInfo3.isValid) {
            if (runInfo3.isUpdatePScale) {
                if ASCEND_IS_AIC {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_UB_TO_L1 +
                                                              (runInfo3.tileMaxIdx >> 1));
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_UB_TO_L1 +
                                                              (runInfo3.tileMaxIdx >> 1) + 16);
                    CopyGMaxL1ToUb(runInfo3);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_L1_TO_UB +
                                                             (runInfo3.tileMaxIdx >> 1));
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_L1_TO_UB +
                                                             (runInfo3.tileMaxIdx >> 1) + 16);
                    if (runInfo3.tileMaxIdx == 3) {
                        CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_UB_L1);
                        CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_UB_L1 + 16);
                    }
                } else {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_BUF0_GMAX_L1_TO_UB +
                                                           (runInfo3.tileMaxIdx >> 1));
                    UpdatePScale(runInfo3);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE3>(CROSS_CORE_SYNC_PSCALE_C2_0 + runInfo3.pscaleNum);
                }
            }
        }

        if (runInfo0.isValid) {
            uint32_t mm1ResBufId = (runInfo0.loop >> 1) & 1U;
            uint32_t subBlockIdx = runInfo0.loop & 1U;
            if ASCEND_IS_AIC {
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[mm1ResBufId] + subBlockIdx * 16);
                ComputeMm1(runInfo0);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[mm1ResBufId] + subBlockIdx * 16);
            } else {
                if (subBlockIdx == constInfo.subBlockIdx) {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V1_C1[mm1ResBufId]);
                    ComputeVec1(runInfo0);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V1_C1[mm1ResBufId]);
                }
                if (runInfo0.isUpdatePScale) {
                    if (runInfo0.tileMaxIdx == 0) {
                        CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE3>(CROSS_CORE_SYNC_UB_L1);
                    }
                    CopyGMaxUbToL1(runInfo0);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE3>(CROSS_CORE_SYNC_BUF0_GMAX_UB_TO_L1 +
                                                             (runInfo0.tileMaxIdx >> 1));
                }
            }
        }
        if (++ringIdx0_ == PRELOAD_TASK_CACHE_SIZE) { ringIdx0_ = 0; }
        if (++ringIdx3_ == PRELOAD_TASK_CACHE_SIZE) { ringIdx3_ = 0; }
        if (++ringIdx20_ == PRELOAD_TASK_CACHE_SIZE) { ringIdx20_ = 0; }
    }

    __aicore__ inline void ComputeMm1(RunInfo &runInfo) { cubeBlock.ComputeMm1(runInfo); }

    __aicore__ inline void ComputeMm2(RunInfo &runInfo) { cubeBlock.ComputeMm2(runInfo); }

    __aicore__ inline void ComputeVec1(RunInfo &runInfo) { vectorBlock.ComputeVec1(runInfo); }

    __aicore__ inline void CopyGMaxUbToL1(RunInfo &runInfo) { vectorBlock.CopyGMaxUbToL1(runInfo); }

    __aicore__ inline void CopyGMaxL1ToUb(RunInfo &runInfo) { cubeBlock.CopyGMaxL1ToUb(runInfo); }

    __aicore__ inline void UpdatePScale(RunInfo &runInfo) { vectorBlock.UpdatePScale(runInfo); }

    __aicore__ inline void ComputeVec2(RunInfo &runInfo) { vectorBlock.ComputeVec2(runInfo); }

    __aicore__ inline void CreateTask(uint64_t loop, uint32_t bN2Cur, uint32_t gS1Cur, uint32_t s2Cur,
                                      RunInfo taskRunInfo[PRELOAD_TASK_CACHE_SIZE])
    {
        RunInfo &runInfo = taskRunInfo[createRingIdx_]; // 本轮任务
        if (++createRingIdx_ == PRELOAD_TASK_CACHE_SIZE) { createRingIdx_ = 0; }
        CalcParams(loop, bN2Cur, gS1Cur, s2Cur, runInfo);
        runInfo.isValid = 1;
    }

    __aicore__ inline void CalcParams(uint64_t loop, uint32_t bN2Cur, uint32_t gS1Cur, uint32_t s2Cur, RunInfo &info)
    {
        uint32_t s2Off = s2Cur << 8;
        uint32_t curS2LoopIdx = s2Cur - curS2Start;
        uint32_t effS2End = cachedEffS2End_;
        uint16_t actS2Tile = static_cast<uint16_t>(s2BaseSize);
        if (unlikely((s2Off + s2BaseSize) > effS2End)) {
            actS2Tile = (effS2End > s2Off) ? static_cast<uint16_t>(effS2End - s2Off) : 0U;
        }
        uint8_t isFirst = static_cast<uint8_t>((loop == 0) || (s2Cur == curS2Start));
        uint8_t isLast = static_cast<uint8_t>(s2Cur + 1U == curS2End);
        uint8_t isC2 = static_cast<uint8_t>((curS2LoopIdx & (TILE_N - 1U)) == 0U);
        uint8_t isUpdP = static_cast<uint8_t>(isLast || (((curS2LoopIdx + 1U) & (TILE_N - 1U)) == 0U));

        if (unlikely(isFirst || isC2)) {
            tileLoopIdx = (tileLoopIdx + 1U) & 1U;
            tileMaxIdx = (tileMaxIdx + 1U) & 3U;
            if (++pscaleNum == 20U) { pscaleNum = 0U; }
        }

        info.loop = static_cast<uint32_t>(loop);
        info.mloop = mloop;
        info.bIdx = cachedBIdx_;
        info.n2Idx = cachedN2Idx_;
        info.gS1Idx = gS1Cur * curMBaseSize_;
        info.s2Idx = s2Off;
        info.actMSize = static_cast<uint16_t>(cachedActMSize_);
        info.actSingleLoopS2Size = actS2Tile;
        info.isFirstS2Loop = isFirst;
        info.isLastS2Loop = isLast;
        info.isUpdatePScale = isUpdP;
        info.isC2Sync = isC2;
        info.tileMaxIdx = static_cast<uint8_t>(tileMaxIdx);
        info.pscaleNum = static_cast<uint8_t>(pscaleNum >= 10U ? 1U : 0U);
        info.pBufIdx = createPRingIdx_;
        if (++createPRingIdx_ == 20U) { createPRingIdx_ = 0U; }
        info.paBlockIdx = -1;

        if ASCEND_IS_AIV {
            if (unlikely(isFirst)) {
                s2FirstStartVecCore = static_cast<uint32_t>(loop & 1ULL);
            }
            if (unlikely(isUpdP && (curS2LoopIdx >> 4) != 0U)) {
                updateScaleNum = (updateScaleNum + 1U) & 3U;
            }
            info.s1Idx = cachedS1Idx_;
            info.curS2LoopIdx = curS2LoopIdx;
            info.actS1Size = static_cast<uint32_t>(actSeqLensQ);
            info.actS2Size = static_cast<uint32_t>(actSeqLensKv);
            info.isS2FirstTilePerCore = static_cast<uint8_t>(((curS2LoopIdx & (TILE_N - 1U)) >> 1) == 0U);
            info.s2FirstStartVecCore = static_cast<uint8_t>(s2FirstStartVecCore);
            info.updateScaleNum = static_cast<uint8_t>(updateScaleNum);
            info.isS2SplitCore = 0;
            info.faTmpOutWsPos = coreFirstTmpOutWsPos_;
            if (bN2Start_ == bN2End_ && gS1OStart_ == gS1OEnd_) {
                info.isS2SplitCore = 1;
            } else if (headS2Split && (bN2Cur == bN2Start_) && (gS1Cur == gS1OStart_)) {
                info.isS2SplitCore = 1;
            } else if (tailS2Split && (bN2Cur == bN2End_) && (gS1Cur == gS1OEnd_)) {
                info.isS2SplitCore = 1;
                info.faTmpOutWsPos = headS2Split ? (info.faTmpOutWsPos + 1U) : info.faTmpOutWsPos;
            }
        }
    }

    __aicore__ inline void AdvanceNextRow(uint32_t &bN2Cur, uint32_t &gS1Cur, uint32_t &s2Cur)
    {
        if (useZigzagSchedule_) {
            s2Cur = 0U;
            ++curZigzagWave_;
            while (curZigzagWave_ < maxZigzagWaves_ && GetZigzagMTask(curZigzagWave_) >= totalMTasks_) {
                ++curZigzagWave_;
            }
            if (curZigzagWave_ < maxZigzagWaves_) {
                MapMTaskToBN2GS1(GetZigzagMTask(curZigzagWave_), bN2Cur, gS1Cur);
            }
            return;
        }
        s2Cur = 0U;
        if (gS1Cur + 1U < cachedGS1LoopTimes_) {
            gS1Cur++;
            return;
        }
        gS1Cur = 0U;
        bN2Cur++;
    }

    __aicore__ inline void UpdateAxisInfo(TASK_DEAL_MODE taskDealMode, uint32_t &bN2Cur, uint32_t &gS1Cur,
                                          uint32_t &s2Cur)
    {
        if (likely(taskDealMode == TASK_DEAL_MODE::CREATE_TASK && (s2Cur + 1U < cachedS2LoopTimes_))) {
            s2Cur++;
            return;
        }
        if (taskDealMode == TASK_DEAL_MODE::NOT_START) {
            s2Cur = curS2Start;
            return;
        }
        if (taskDealMode != TASK_DEAL_MODE::SKIP_REMAINING_S2 && (s2Cur + 1U < cachedS2LoopTimes_)) {
            s2Cur++;
            return;
        }
        AdvanceNextRow(bN2Cur, gS1Cur, s2Cur);
    }

    __aicore__ inline void GetFASectionInfo(uint32_t sectionIdx)
    {
        if (constInfo.useInternalSchedule) {
            if (constInfo.numSplits > 1U) {
                uint32_t u = internalUStart_ + sectionIdx;
                uint32_t mTask = u / constInfo.numSplits;
                uint32_t splitIdx = u % constInfo.numSplits;
                uint32_t bN2 = 0U;
                uint32_t gS1 = 0U;
                MapMTaskToBN2GS1(mTask, bN2, gS1);
                constInfo.curMTaskIdx = mTask;
                constInfo.curSplitIdx = splitIdx;
                uint32_t s2ActStart = 0U;
                uint32_t s2ActEnd = 0U;
                CalcActiveS2RangeForTile(bN2, gS1, s2ActStart, s2ActEnd);
                uint32_t actLen = (s2ActEnd > s2ActStart) ? (s2ActEnd - s2ActStart) : 0U;
                uint32_t spStart = s2ActStart + (splitIdx * actLen) / constInfo.numSplits;
                uint32_t spEnd = s2ActStart + ((splitIdx + 1U) * actLen) / constInfo.numSplits;
                bN2Start_ = bN2;
                bN2End_ = bN2;
                gS1OStart_ = gS1;
                gS1OEnd_ = gS1;
                if (spStart >= spEnd) {
                    s2OStart_ = 0U;
                    s2OEnd_ = 0U;
                    if ASCEND_IS_AIV {
                        vectorBlock.WriteEmptySplitPartials(mTask, splitIdx);
                    }
                } else {
                    s2OStart_ = spStart;
                    s2OEnd_ = spEnd;
                }
                return;
            }
            if (useZigzagSchedule_) {
                curZigzagWave_ = 0U;
                while (curZigzagWave_ < maxZigzagWaves_ && GetZigzagMTask(curZigzagWave_) >= totalMTasks_) {
                    ++curZigzagWave_;
                }
                if (curZigzagWave_ >= maxZigzagWaves_) {
                    bN2Start_ = bN2End_ = 0U;
                    gS1OStart_ = gS1OEnd_ = 0U;
                    s2OStart_ = s2OEnd_ = 0U;
                    return;
                }
                MapMTaskToBN2GS1(GetZigzagMTask(curZigzagWave_), bN2Start_, gS1OStart_);
                s2OStart_ = 0U;
                bN2End_ = constInfo.bSize * constInfo.n2Size;
                gS1OEnd_ = 0U;
                s2OEnd_ = 0U;
                return;
            }
            uint32_t uStart = internalUStart_;
            uint32_t uEnd = internalUEnd_;
            if (uStart >= uEnd) {
                bN2Start_ = bN2End_ = 0U;
                gS1OStart_ = gS1OEnd_ = 0U;
                s2OStart_ = s2OEnd_ = 0U;
                return;
            }
            MapMTaskToBN2GS1(uStart, bN2Start_, gS1OStart_);
            s2OStart_ = 0U;
            if (uEnd >= totalMTasks_) {
                bN2End_ = constInfo.bSize * constInfo.n2Size;
                gS1OEnd_ = 0U;
            } else {
                MapMTaskToBN2GS1(uEnd, bN2End_, gS1OEnd_);
            }
            s2OEnd_ = 0U;
            return;
        }
        bN2Start_ = faMetaDataGm.GetValue(GetFAMetaDataIndex(constInfo.aicIdx, FLASH_ATTN_BN2_START_INDEX, sectionIdx));
        gS1OStart_ = faMetaDataGm.GetValue(GetFAMetaDataIndex(constInfo.aicIdx, FLASH_ATTN_M_START_INDEX, sectionIdx));
        s2OStart_ = faMetaDataGm.GetValue(GetFAMetaDataIndex(constInfo.aicIdx, FLASH_ATTN_S2_START_INDEX, sectionIdx));
        bN2End_ = faMetaDataGm.GetValue(GetFAMetaDataIndex(constInfo.aicIdx, FLASH_ATTN_BN2_END_INDEX, sectionIdx));
        gS1OEnd_ = faMetaDataGm.GetValue(GetFAMetaDataIndex(constInfo.aicIdx, FLASH_ATTN_M_END_INDEX, sectionIdx));
        s2OEnd_ = faMetaDataGm.GetValue(GetFAMetaDataIndex(constInfo.aicIdx, FLASH_ATTN_S2_END_INDEX, sectionIdx));
        coreFirstTmpOutWsPos_ = faMetaDataGm.GetValue(
            GetFAMetaDataIndex(constInfo.aicIdx, FLASH_ATTN_FIRST_FD_DATA_WORKSPACE_IDX_INDEX, sectionIdx));
    }

    __aicore__ inline void CombineSplitsPhase2()
    {
        uint32_t numAiv = 2U * constInfo.coreNum;
        uint32_t totalSlots = totalMTasks_ * curMBaseSize_;
        for (uint32_t slotIdx = constInfo.aivIdx; slotIdx < totalSlots; slotIdx += numAiv) {
            uint32_t mTask = slotIdx / curMBaseSize_;
            uint32_t mLocal = slotIdx % curMBaseSize_;
            uint32_t bN2 = 0U;
            uint32_t gS1 = 0U;
            MapMTaskToBN2GS1(mTask, bN2, gS1);
            uint32_t bIdx = bN2 / constInfo.n2Size;
            uint32_t n2Idx = bN2 % constInfo.n2Size;
            uint64_t actS1 = qSeqLensTool.GetActualSeqLength(bIdx);
            uint64_t absGS1 = static_cast<uint64_t>(gS1) * curMBaseSize_ + mLocal;
            if (absGS1 >= actS1 * constInfo.gSize) {
                continue;
            }
            uint32_t gIdx = 0U;
            uint32_t s1Idx = 0U;
            if constexpr (LAYOUT_Q == QFA_LAYOUT::BSND || LAYOUT_Q == QFA_LAYOUT::TND) {
                s1Idx = static_cast<uint32_t>(absGS1 / constInfo.gSize);
                gIdx = static_cast<uint32_t>(absGS1 % constInfo.gSize);
            } else {
                gIdx = static_cast<uint32_t>(absGS1 / actS1);
                s1Idx = static_cast<uint32_t>(absGS1 % actS1);
            }
            vectorBlock.CombineSplitRow(mTask, mLocal, bIdx, n2Idx, gIdx, s1Idx);
        }
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIV {
            vectorBlock.InitTensors();
        } else {
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_UB_L1);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_UB_L1 + 16);
            cubeBlock.InitTensors();
        }
        for (uint32_t sectionIdx = 0; sectionIdx < sectionNum_; sectionIdx++) {
            if (constInfo.aicIdx < constInfo.coreNum) {
                if ASCEND_IS_AIV {
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V1_C1[0]);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V1_C1[1]);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V2_C2);
                }
                FlashAttention(sectionIdx);
                if ASCEND_IS_AIC {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2 + 16);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[0]);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[0] + 16);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[1]);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[1] + 16);
                }
            }
        }
        if (constInfo.useInternalSchedule && constInfo.numSplits > 1U) {
            if ASCEND_IS_AIV {
                PipeBarrier<PIPE_ALL>();
                SyncAll();
                CombineSplitsPhase2();
            }
        }
        if ASCEND_IS_AIV {
            vectorBlock.ReleaseTensors();
        } else {
            cubeBlock.ReleaseTensors();
        }
    }
};

} // namespace QFA_KERNEL

#endif
