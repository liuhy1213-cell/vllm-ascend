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
 * \file flash_attn_tiling_data.h
 * \brief
 */

#ifndef FLASH_ATTN_TILING_REGBASE_H_
#define FLASH_ATTN_TILING_REGBASE_H_


namespace optiling {

// #if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102))
constexpr uint32_t FA_AIC_CORE_NUM = 36;
constexpr uint32_t FA_AIV_CORE_NUM = 72;

// AICPU metadata format: 16 fields per core (FA and FD both)
constexpr uint32_t FLASH_ATTN_METADATA_SIZE = 16;
constexpr uint32_t FA_FD_METADATA_SIZE = 16;

// FA Metadata Index Definitions (0-based, matching AICPU flash_attn_metadata.h)
// No CORE_ENABLE field in AICPU format; inactive cores have all-zero data.
constexpr uint32_t FLASH_ATTN_BN2_START_INDEX = 0;
constexpr uint32_t FLASH_ATTN_M_START_INDEX = 1;
constexpr uint32_t FLASH_ATTN_S2_START_INDEX = 2;
constexpr uint32_t FLASH_ATTN_BN2_END_INDEX = 3;
constexpr uint32_t FLASH_ATTN_M_END_INDEX = 4;
constexpr uint32_t FLASH_ATTN_S2_END_INDEX = 5;
constexpr uint32_t FLASH_ATTN_FIRST_FD_DATA_WORKSPACE_IDX_INDEX = 6;

// FD Metadata Index Definitions (0-based, matching AICPU flash_attn_metadata.h)
// No CORE_ENABLE field; active state is indicated by FA_FD_M_NUM_INDEX > 0.
constexpr uint32_t FA_FD_BN2_IDX_INDEX = 0;
constexpr uint32_t FA_FD_M_IDX_INDEX = 1;
constexpr uint32_t FA_FD_WORKSPACE_IDX_INDEX = 2;
constexpr uint32_t FA_FD_WORKSPACE_NUM_INDEX = 3;
constexpr uint32_t FA_FD_M_START_INDEX = 4;
constexpr uint32_t FA_FD_M_NUM_INDEX = 5;

constexpr uint32_t FA_METADATA_HEADER_OFFSET = 16U * sizeof(uint32_t);

struct FlashAttnBaseParams {
    uint32_t bSize;
    uint32_t t1Size;
    uint32_t t2Size;
    uint32_t n2Size;
    uint32_t gSize;
    uint32_t s1Size;
    uint32_t s2Size;
    uint32_t dSize;
    uint32_t dSizeV;
    uint32_t qCuSeqLensSize;  /* 用户输入的cu_seqlens_q的长度 */
    uint32_t kvCuSeqLensSize; /* 用户输入的cu_seqlens_kv的长度 */
    uint32_t qSeqUsedSize;    /* 用户输入的seqused_q的长度 */
    uint32_t kvSeqUsedSize;   /* 用户输入的seqused_kv的长度 */
    int32_t maxSeqlenQ;       /* seqUsed/cuSeq 为空时 kernel 侧每个 batch 的实际序列长度 */
    int32_t maxSeqlenKv;      /* seqUsed/cuSeq 为空时 kernel 侧每个 batch 的实际序列长度 */
    float scaleValue;
    uint8_t isSoftMaxLseEnable;
    uint32_t coreNum;
    uint32_t outputLayout;
    // Paper reproduction switches (default 0 keeps legacy A4C4 behavior).
    uint8_t enableDualResidualQ;
    uint8_t pScaleMode;
    uint32_t kvSkipPrefix;
    uint32_t kvTailAlign;
    // PA_NZ packet-packed view strides (bytes; 0 = contiguous default layout).
    uint64_t keyStrideBn;
    uint64_t keyStrideN2;
    uint64_t valueStrideBn;
    uint64_t valueStrideN2;
    uint64_t kDescaleStrideBn;
    uint64_t kDescaleStrideN2;
    uint64_t vDescaleStrideBn;
    uint64_t vDescaleStrideN2;
    // Zero-AICPU O(1) internal scheduling & Split-KV FlashDecode parameters.
    uint8_t useInternalSchedule;
    uint8_t qDescaleIsN2TGD;
    uint32_t mTileSize;
    uint32_t numSplits;
    uint64_t partialOutOffset;
    uint64_t partialMaxOffset;
    uint64_t partialSumOffset;
};

struct FlashAttnAttenMaskParams {
    uint8_t sparseMode;
    int32_t winLefts;
    int32_t winRights;
    uint32_t attenMaskS1Size;
    uint32_t attenMaskS2Size;
    uint8_t isRowInvalid;
};

struct FlashAttnPageAttentionParams {
    uint8_t paLayoutType;
    uint32_t blockSize;
    uint32_t maxBlockNumPerBatch;
};

struct FlashAttnWorkspaceParams {
    uint32_t accumOutSize;
    uint32_t logSumExpSize;
};

struct FlashAttnEmptyTensorParams {
    uint32_t singleCoreSize;
    uint8_t needInit;
    uint64_t totalOutputSize;
    uint64_t totalSoftMaxLseOutputSize;
};

struct FlashAttnMetaData {
    uint32_t FAMetadata[FA_AIC_CORE_NUM][FLASH_ATTN_METADATA_SIZE];
    uint32_t FDMetadata[FA_AIV_CORE_NUM][FA_FD_METADATA_SIZE];
};

class FlashAttnTilingData {
public:
    FlashAttnBaseParams flashAttnBaseParams;
    FlashAttnAttenMaskParams flashAttnAttenMaskParams;
    FlashAttnPageAttentionParams flashAttnPageAttentionParams;
    FlashAttnWorkspaceParams flashAttnWorkspaceParams;
    FlashAttnEmptyTensorParams flashAttnEmptyTensorParams;
};

class QuantFlashAttnTilingData {
public:
    FlashAttnTilingData baseTiling;
    FlashAttnMetaData flashAttnMetaData;
};

} // namespace optiling
#endif
