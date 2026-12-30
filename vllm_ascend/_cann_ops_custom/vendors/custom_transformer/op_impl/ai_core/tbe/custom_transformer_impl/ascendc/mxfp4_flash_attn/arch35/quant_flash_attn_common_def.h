/**
 * Copyright (c) 2025 Huawei Technologies Co.,
    Ltd.
 * This program is free software,
    you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS,
    WITHOUT WARRANTIES OF ANY KIND,
    EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
    MERCHANTABILITY,
    OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_flash_attn_common_def.h
 * \brief
 */

#ifndef QUANT_FLASH_ATTN_COMMON_DEF_H_
#define QUANT_FLASH_ATTN_COMMON_DEF_H_

#include "quant_flash_attn_template_tiling_key.h"
#include "../common/memcopy/parser.h"

namespace QFA_KERNEL {

constexpr float FLOAT_ZERO = 0;
// // // BUFFER的字节数
static constexpr uint32_t BUFFER_SIZE_BYTE_32B = 32;
static constexpr uint32_t BUFFER_SIZE_BYTE_64B = 64;
static constexpr uint32_t BUFFER_SIZE_BYTE_256B = 256;
static constexpr uint32_t BUFFER_SIZE_BYTE_512B = 512;
static constexpr uint32_t BUFFER_SIZE_BYTE_1K = 1024;
static constexpr uint32_t BUFFER_SIZE_BYTE_2K = 2048;
static constexpr uint32_t BUFFER_SIZE_BYTE_4K = 4096;
static constexpr uint32_t BUFFER_SIZE_BYTE_8K = 8192;
static constexpr uint32_t BUFFER_SIZE_BYTE_16K = 16384;
static constexpr uint32_t BUFFER_SIZE_BYTE_32K = 32768;
static constexpr uint32_t BUFFER_SIZE_BYTE_64K = 65536;
static constexpr uint32_t BUFFER_SIZE_BYTE_128K = 131072;

#ifndef SET_MARK2_JSELF
#define SET_MARK2_JSELF
__aicore__ inline void set_mark(uint64_t v)
{
    __asm__ __volatile__("");
    asm volatile("MOV COND, %0\n" : "+l"(v));
    __asm__ __volatile__("");
}
#endif

struct CommonConstInfo {
    /* 轴长度 */
    uint32_t bSize = 0;
    uint64_t t1Size = 0;
    uint64_t t2Size = 0;
    uint32_t dSize = 0;
    uint32_t dSizeV = 0;
    uint32_t dBasicBlock = 0;
    uint32_t gSize = 0; /* g轴的大小 */
    uint32_t n2Size = 0;
    uint64_t s1Size = 0;          /* s1总大小 */
    uint64_t s2Size = 0;          /* s2总大小 */
    uint32_t qCuSeqLensSize = 0;  /* 用户输入的cu_seqlens_q的长度 */
    uint32_t kvCuSeqLensSize = 0; /* 用户输入的cu_seqlens_kv的长度 */
    uint32_t qSeqUsedSize = 0;    /* 用户输入的seqused_q的长度 */
    uint32_t kvSeqUsedSize = 0;   /* 用户输入的seqused_kv的长度 */
    uint64_t maxSeqlenQ = 0; /* seqUsed/cuSeq 为空时每个 batch 的实际序列长度 (区别于 s1Size 物理维) */
    uint64_t maxSeqlenKv = 0; /* seqUsed/cuSeq 为空时每个 batch 的实际序列长度 (区别于 s2Size 物理维) */

    /* FA kernel meta */
    uint32_t bN2Start = 0;
    uint32_t bN2End = 0;
    uint32_t gS1OStart = 0;
    uint32_t gS1OEnd = 0;
    uint32_t s2OStart = 0;
    uint32_t s2OEnd = 0;
    uint32_t coreFirstTmpOutWsPos = 0;

    /* mask */
    uint32_t sparseMode = 0;
    uint32_t attenMaskS1Size = 0;
    uint32_t attenMaskS2Size = 0;
    int64_t preTokens = 0;
    int64_t nextTokens = 0;
    float scaleValue = 0.0;

    /* 核信息 */
    uint32_t aicIdx = 0;
    uint32_t aivIdx = 0;
    uint8_t subBlockIdx = 0;
    uint32_t coreNum = 0;

    /* FA中间结果写出workspace信息 */
    uint32_t accumOutSize = 0;
    uint32_t logSumExpSize = 0;
    /* Paper reproduction switches: dual-residual query and P scaling mode. */
    uint8_t enableDualResidualQ = 0;
    uint8_t pScaleMode = 0;
    uint32_t kvSkipPrefix = 0;
    uint32_t kvTailAlign = 0;
    /* PA_NZ packet-packed view strides (bytes; 0 = contiguous default layout). */
    uint64_t keyStrideBn = 0;
    uint64_t keyStrideN2 = 0;
    uint64_t valueStrideBn = 0;
    uint64_t valueStrideN2 = 0;
    uint64_t kDescaleStrideBn = 0;
    uint64_t kDescaleStrideN2 = 0;
    uint64_t vDescaleStrideBn = 0;
    uint64_t vDescaleStrideN2 = 0;
    /* Zero-AICPU O(1) schedule & Split-KV FlashDecode state. */
    uint8_t useInternalSchedule = 0;
    uint8_t qDescaleIsN2TGD = 0;
    uint32_t mTileSize = 128;
    uint32_t numSplits = 1;
    uint32_t totalMTasks = 0;
    uint32_t curMTaskIdx = 0;
    uint32_t curSplitIdx = 0;
    uint64_t partialOutOffset = 0;
    uint64_t partialMaxOffset = 0;
    uint64_t partialSumOffset = 0;
};

struct PAConstInfo {
    uint32_t blockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    uint32_t paLayoutType = 0;
};

struct LseConstInfo {
    bool isSoftmaxLseEnable = false;
};

struct SinkConstInfo {
    bool learnableSinkFlag = false;
};

struct ConstInfo : CommonConstInfo, PAConstInfo, LseConstInfo, SinkConstInfo {};

struct RunInfo {
    uint32_t loop = 0;
    uint32_t mloop = 0;
    uint32_t bIdx = 0;
    uint32_t n2Idx = 0;
    uint32_t gS1Idx = 0;
    uint32_t s1Idx = 0;
    uint32_t s2Idx = 0;
    uint32_t curS2LoopIdx = 0;     // 在当前核处理的S2的循环下标
    uint32_t actS1Size = 1;        // 当前处理head的S1轴实际大小
    uint32_t actS2Size = 1;        // 当前处理head的S2轴实际大小
    uint32_t faTmpOutWsPos = 0;    // FA阶段，S2外切，需要写到workspace时，写出到第几块M*D的GM块
    int32_t paBlockIdx = -1;       // Cached PA_NZ blockIdx shared between MM1 (K) and MM2 (V)
    uint16_t actMSize = 0;         // GS1方向上的长度,当前切块M轴长度
    uint16_t actSingleLoopS2Size = 0; // 单个softmaxS2方向长度
    uint8_t isValid = 0;
    uint8_t isFirstS2Loop = 0;
    uint8_t isLastS2Loop = 0;
    uint8_t isUpdatePScale = 0;
    uint8_t isC2Sync = 0;             // s2上16个softmax是一个tile，这是每一个tile的第一个softmax 任务
    uint8_t isS2FirstTilePerCore = 0; // 16个softmax均分在两个core, 当前任务是否是分在当前core上的第一个
    uint8_t s2FirstStartVecCore = 0;  // s2上第一个softmax分给哪个vec core
    uint8_t tileMaxIdx = 0;
    uint8_t pscaleNum = 0;
    uint8_t updateScaleNum = 0;
    uint8_t pBufIdx = 0;              // loop % 20 precomputed without DIV
    uint8_t isS2SplitCore = 0;

    __aicore__ inline uint32_t ActMSizeAlign128() const
    {
        return (static_cast<uint32_t>(actMSize) + 127U) & ~127U;
    }
    __aicore__ inline uint32_t ActSingleLoopS2SizeAlign() const
    {
        return (static_cast<uint32_t>(actSingleLoopS2Size) + 31U) & ~31U;
    }
    __aicore__ inline uint32_t ActSingleLoopS2SizeAlign16() const
    {
        return (static_cast<uint32_t>(actSingleLoopS2Size) + 15U) & ~15U;
    }
    __aicore__ inline uint32_t ActSingleLoopS2SizeAlign64() const
    {
        return (static_cast<uint32_t>(actSingleLoopS2Size) + 63U) & ~63U;
    }
};
static_assert(sizeof(RunInfo) == 64U, "RunInfo must stay 64B (pow2 shift indexing)");

// kernel stream related struct
struct FDparams {
    uint32_t fdCoreEnable = 0;
    uint32_t fdBN2Idx = 0;
    uint32_t fdMIdx = 0;
    uint32_t fdS2SplitNum = 0;
    uint32_t mStart = 0;
    uint32_t mLen = 0;
    uint32_t fdWorkspaceIdx = 0;
};

template <QFA_LAYOUT LAYOUT_Q, typename SEQLEN_T>
class SeqLensTool {
public:
    ActualSeqLensParser<ActualSeqLensMode::ACCUM, SEQLEN_T, true> cuSeqLensParser;
    ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, SEQLEN_T, false> seqUsedParser;

    __aicore__ inline void Init(__gm__ uint8_t *cuSeqLensGmAddr, uint32_t cuSeqLensDims, __gm__ uint8_t *seqUsedGmAddr,
                                uint32_t seqUsedDims, uint64_t defaultSeqUsedVal)
    {
        cuSeqLensParser.Init(cuSeqLensGmAddr, cuSeqLensDims, seqUsedGmAddr, seqUsedDims);
        seqUsedParser.Init(seqUsedGmAddr, seqUsedDims, defaultSeqUsedVal);
    }

    __aicore__ inline uint64_t GetActualSeqLength(uint32_t bIdx) const
    {
        if constexpr (LAYOUT_Q == QFA_LAYOUT::TND) {
            return cuSeqLensParser.GetActualSeqLength(bIdx);
        } else {
            return seqUsedParser.GetActualSeqLength(bIdx);
        }
    }
};

} // namespace QFA_KERNEL

#endif
