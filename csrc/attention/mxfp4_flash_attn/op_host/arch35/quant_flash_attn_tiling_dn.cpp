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
 * \file quant_flash_attn_tiling_dn.cpp
 * \brief
 */

#include "quant_flash_attn_tiling_dn.h"
#include <map>
#include <vector>
#include <numeric>
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "log/log.h"
#include "../../../common/op_host/fia_tiling_templates_registry.h"
#include "../../op_kernel/arch35/quant_flash_attn_template_tiling_key.h"

using namespace ge;
using namespace AscendC;
namespace optiling {

void QuantFlashAttnTilingDn::InitTilingInfo(TilingInfo *tilingInfo)
{
    tilingInfo_ = static_cast<QuantFlashAttnTilingInfo *>(tilingInfo);
}

bool QuantFlashAttnTilingDn::IsCapable()
{
    if (tilingInfo_ == nullptr) {
        return false;
    }

    return true;
}

void QuantFlashAttnTilingDn::CalcScheduleMode()
{
    scheduleMode_ = ScheduleMode::BATCH_MODE;
    OP_LOGI(tilingInfo_->opName, "FIA schedule mode: %u.", static_cast<uint32_t>(scheduleMode_));
}

ge::graphStatus QuantFlashAttnTilingDn::DoOpTiling()
{
    OP_CHECK_IF(SetPlatMemoryInfo() != ge::GRAPH_SUCCESS, OP_LOGE(tilingInfo_->opName, "Set plat memory info fail."),
                return ge::GRAPH_FAILED);

    InitImplParam();
    SplitPolicy();
    FillTiling();
    CalcScheduleMode();
    CalcWorkspaceSize();
    GenTilingKey();

    if ((SetNumBlocks(numBlocks_) != ge::GRAPH_SUCCESS) || (SetTilingKey(tilingKey_) != ge::GRAPH_SUCCESS) ||
        (SetWorkspaceSize(workspaceSize_) != ge::GRAPH_SUCCESS) || (SetTilingData(tilingData_) != ge::GRAPH_SUCCESS) ||
        (SetScheduleMode(scheduleMode_) != ge::GRAPH_SUCCESS)) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantFlashAttnTilingDn::SetPlatMemoryInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(tilingInfo_->opName, "The platformInfoPtr is null!"),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    platformInfo_.aivNum = ascendcPlatform.GetCoreNumAiv();
    platformInfo_.aicNum = ascendcPlatform.GetCoreNumAic();
    platformInfo_.cvRatio = platformInfo_.aivNum / platformInfo_.aicNum;
    platformInfo_.coreNum = platformInfo_.aivNum;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, platformInfo_.ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, platformInfo_.l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, platformInfo_.l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, platformInfo_.l0aSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, platformInfo_.l0bSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, platformInfo_.l2Size);

    platformInfo_.defaultSysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    OP_LOGI(tilingInfo_->opName, "AIV:%u AIC:%u L0A:%lu L0B:%lu L0C:%lu UB:%lu L1:%lu L2:%lu", platformInfo_.aivNum,
            platformInfo_.aicNum, platformInfo_.l0aSize, platformInfo_.l0bSize, platformInfo_.l0cSize,
            platformInfo_.ubSize, platformInfo_.l1Size, platformInfo_.l2Size);

    return ge::GRAPH_SUCCESS;
}

void QuantFlashAttnTilingDn::InitImplParam()
{
}

void QuantFlashAttnTilingDn::SplitPolicy()
{
    CalcNumBlocks(platformInfo_.aicNum);
    // flashDecodeFlag_ = true; // TODO 原本是根据分核，当前先写死
}

void QuantFlashAttnTilingDn::GenTilingKey()
{
    uint8_t queryOutLayout = LAYOUT_ENUM_BSND;
    if (tilingInfo_->layoutQ == FiaLayout::BSND) {
        queryOutLayout = LAYOUT_ENUM_BSND;
    } else if (tilingInfo_->layoutQ == FiaLayout::BNSD) {
        if (tilingInfo_->layoutOut == FiaLayout::BNSD) {
            queryOutLayout = LAYOUT_ENUM_BNSD;
        } else if (tilingInfo_->layoutOut == FiaLayout::BSND) {
            queryOutLayout = LAYOUT_ENUM_BNSD_BSND;
        }
    } else if (tilingInfo_->layoutQ == FiaLayout::TND) {
        if (tilingInfo_->layoutOut == FiaLayout::TND) {
            queryOutLayout = LAYOUT_ENUM_TND;
        }
    }

    uint8_t kvStorageMode = KV_STORAGE_MODE_CONTINUE;
    if (tilingInfo_->kvStorageMode == KvStorageMode::PAGE_ATTENTION) {
        if (tilingInfo_->layoutKV == FiaLayout::BSND || tilingInfo_->layoutKV == FiaLayout::BnBsH) {
            kvStorageMode = KV_STORAGE_MODE_PA_BSND;
        } else if (tilingInfo_->layoutKV == FiaLayout::BNSD || tilingInfo_->layoutKV == FiaLayout::BnNBsD) {
            kvStorageMode = KV_STORAGE_MODE_PA_BNSD;
        } else if (tilingInfo_->layoutKV == FiaLayout::NZ) {
            kvStorageMode = KV_STORAGE_MODE_PA_NZ;
        }
    }

    bool hasMask = tilingInfo_->attnMaskFlag || (tilingInfo_->kvSkipPrefix > 0U);

    tilingKey_ = GET_TPL_TILING_KEY(queryOutLayout, kvStorageMode, hasMask);
}

void QuantFlashAttnTilingDn::CalcNumBlocks(uint32_t aicNum)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(tilingInfo_->platformInfo);
    auto aivNum = aicNum * platformInfo_.cvRatio;

    numBlocks_ = ascendcPlatform.CalcTschBlockDim(aivNum, aicNum, aivNum);
    OP_LOGI(tilingInfo_->opName, "FIA block dim: %u aiv Num: %u aic Num: %u.", numBlocks_, aivNum, aicNum);
}

static inline uint64_t AlignUpBytes(uint64_t val, uint64_t align)
{
    return (val + align - 1ULL) / align * align;
}

void QuantFlashAttnTilingDn::CalcWorkspaceSize()
{
    size_t sysWorkspaceSize = platformInfo_.defaultSysWorkspaceSize;
    // 每 AIC 3*512B：跨 head 的 Q scale gather 缓冲（qBuf 0/1 + residual）
    uint64_t qScaleBytes = AlignUpBytes(static_cast<uint64_t>(FA_AIC_CORE_NUM) * 3ULL * 512ULL, 512ULL);
    uint64_t userBytes = qScaleBytes;
    tilingData_.baseTiling.flashAttnBaseParams.partialOutOffset = 0;
    tilingData_.baseTiling.flashAttnBaseParams.partialMaxOffset = 0;
    tilingData_.baseTiling.flashAttnBaseParams.partialSumOffset = 0;

    uint32_t numSplits = tilingData_.baseTiling.flashAttnBaseParams.numSplits;
    uint32_t mTileSize = tilingData_.baseTiling.flashAttnBaseParams.mTileSize;
    if (numSplits > 1U) {
        uint64_t maxMTasksUpper = 0;
        if (tilingInfo_->layoutQ == FiaLayout::TND) {
            uint64_t qPerBatchAvg =
                (static_cast<uint64_t>(tilingInfo_->queryTSize) * tilingInfo_->gSize + mTileSize - 1ULL) / mTileSize;
            maxMTasksUpper = (qPerBatchAvg + tilingInfo_->bSize) * tilingInfo_->n2Size;
        } else {
            uint64_t mPerBN2 =
                (static_cast<uint64_t>(tilingInfo_->s1Size) * tilingInfo_->gSize + mTileSize - 1ULL) / mTileSize;
            maxMTasksUpper = static_cast<uint64_t>(tilingInfo_->bSize) * tilingInfo_->n2Size * mPerBN2;
        }
        uint64_t maxSplitRows = static_cast<uint64_t>(numSplits) * maxMTasksUpper * mTileSize;
        uint64_t partialOutOffset = qScaleBytes;
        uint64_t partialOutBytes =
            AlignUpBytes(maxSplitRows * static_cast<uint64_t>(tilingInfo_->vHeadDim) * sizeof(float), 512ULL);
        uint64_t partialMaxOffset = partialOutOffset + partialOutBytes;
        uint64_t partialMaxBytes = AlignUpBytes(maxSplitRows * sizeof(float), 512ULL);
        uint64_t partialSumOffset = partialMaxOffset + partialMaxBytes;
        uint64_t partialSumBytes = AlignUpBytes(maxSplitRows * sizeof(float), 512ULL);
        tilingData_.baseTiling.flashAttnBaseParams.partialOutOffset = partialOutOffset;
        tilingData_.baseTiling.flashAttnBaseParams.partialMaxOffset = partialMaxOffset;
        tilingData_.baseTiling.flashAttnBaseParams.partialSumOffset = partialSumOffset;
        userBytes = partialSumOffset + partialSumBytes;
    }
    workspaceSize_ = sysWorkspaceSize + userBytes;
}

void QuantFlashAttnTilingDn::FillTiling()
{
    tilingData_.baseTiling.flashAttnBaseParams.bSize = tilingInfo_->bSize;
    tilingData_.baseTiling.flashAttnBaseParams.t1Size = tilingInfo_->queryTSize;
    tilingData_.baseTiling.flashAttnBaseParams.t2Size = tilingInfo_->keyTSize;
    tilingData_.baseTiling.flashAttnBaseParams.n2Size = tilingInfo_->n2Size;
    tilingData_.baseTiling.flashAttnBaseParams.gSize = tilingInfo_->gSize;
    tilingData_.baseTiling.flashAttnBaseParams.s1Size = tilingInfo_->s1Size;
    tilingData_.baseTiling.flashAttnBaseParams.s2Size = tilingInfo_->s2Size;
    tilingData_.baseTiling.flashAttnBaseParams.dSize = tilingInfo_->qkHeadDim;
    tilingData_.baseTiling.flashAttnBaseParams.dSizeV = tilingInfo_->vHeadDim;
    tilingData_.baseTiling.flashAttnBaseParams.qCuSeqLensSize = tilingInfo_->qCuSeqLensSize;
    tilingData_.baseTiling.flashAttnBaseParams.kvCuSeqLensSize = tilingInfo_->kvCuSeqLensSize;
    tilingData_.baseTiling.flashAttnBaseParams.qSeqUsedSize = tilingInfo_->qSeqUsedSize;
    tilingData_.baseTiling.flashAttnBaseParams.kvSeqUsedSize = tilingInfo_->kvSeqUsedSize;
    /* seqUsed/cuSeq 为空时 kernel 侧每个 batch 的实际序列长度; -1 表示未提供, kernel 侧回退用 s1Size/s2Size */
    tilingData_.baseTiling.flashAttnBaseParams.maxSeqlenQ =
        (tilingInfo_->maxSeqLenQ >= 0) ? static_cast<int32_t>(tilingInfo_->maxSeqLenQ) : -1;
    tilingData_.baseTiling.flashAttnBaseParams.maxSeqlenKv =
        (tilingInfo_->maxSeqLenKv >= 0) ? static_cast<int32_t>(tilingInfo_->maxSeqLenKv) : -1;
    tilingData_.baseTiling.flashAttnBaseParams.scaleValue = tilingInfo_->softmaxScale;
    tilingData_.baseTiling.flashAttnBaseParams.isSoftMaxLseEnable = (tilingInfo_->returnSoftmaxLse > 0);
    tilingData_.baseTiling.flashAttnBaseParams.coreNum = numBlocks_;
    tilingData_.baseTiling.flashAttnBaseParams.outputLayout = (uint32_t)(tilingInfo_->layoutOut);
    tilingData_.baseTiling.flashAttnBaseParams.enableDualResidualQ = tilingInfo_->enableDualResidualQ ? 1U : 0U;
    tilingData_.baseTiling.flashAttnBaseParams.pScaleMode = static_cast<uint8_t>(tilingInfo_->pScaleMode);
    tilingData_.baseTiling.flashAttnBaseParams.kvSkipPrefix = tilingInfo_->kvSkipPrefix;
    tilingData_.baseTiling.flashAttnBaseParams.kvTailAlign = tilingInfo_->kvTailAlign;
    tilingData_.baseTiling.flashAttnBaseParams.keyStrideBn = tilingInfo_->keyStrideBn;
    tilingData_.baseTiling.flashAttnBaseParams.keyStrideN2 = tilingInfo_->keyStrideN2;
    tilingData_.baseTiling.flashAttnBaseParams.valueStrideBn = tilingInfo_->valueStrideBn;
    tilingData_.baseTiling.flashAttnBaseParams.valueStrideN2 = tilingInfo_->valueStrideN2;
    tilingData_.baseTiling.flashAttnBaseParams.kDescaleStrideBn = tilingInfo_->kDescaleStrideBn;
    tilingData_.baseTiling.flashAttnBaseParams.kDescaleStrideN2 = tilingInfo_->kDescaleStrideN2;
    tilingData_.baseTiling.flashAttnBaseParams.vDescaleStrideBn = tilingInfo_->vDescaleStrideBn;
    tilingData_.baseTiling.flashAttnBaseParams.vDescaleStrideN2 = tilingInfo_->vDescaleStrideN2;

    // Zero-AICPU O(1) internal scheduling & Split-KV FlashDecode selection.
    const uint8_t useInternal = (tilingInfo_->opParamInfo.metadata.tensor == nullptr) ? 1U : 0U;
    const int64_t effS1 =
        (tilingInfo_->layoutQ == FiaLayout::TND)
            ? ((tilingInfo_->maxSeqLenQ > 0)
                   ? tilingInfo_->maxSeqLenQ
                   : std::max<int64_t>(1, tilingInfo_->queryTSize / std::max<int64_t>(1, tilingInfo_->bSize)))
            : tilingInfo_->s1Size;
    const int64_t estGS1 = effS1 * tilingInfo_->gSize;
    // Stacked Dual-Q keeps mTileSize=64 for Decode/MTP (estGS1 <= 64); Prefill stays at mTileSize=128
    // using L0C-accumulated Dual-Q (initC=false) to preserve KV L1/L0 reuse and halve vector waves.
    const uint32_t mTileSize = (tilingInfo_->enableDualResidualQ && estGS1 <= 64) ? 64U : 128U;
    uint32_t numSplits = 1U;
    if (useInternal == 1U) {
        const int64_t mTilesPerBN2 = (estGS1 + mTileSize - 1) / mTileSize;
        const int64_t upperMTasks =
            std::max<int64_t>(1, tilingInfo_->bSize * tilingInfo_->n2Size * std::max<int64_t>(1, mTilesPerBN2));
        int64_t effS2 = (tilingInfo_->maxSeqLenKv > 0)
                            ? std::min<int64_t>(tilingInfo_->s2Size, tilingInfo_->maxSeqLenKv)
                            : tilingInfo_->s2Size;
        if (tilingInfo_->maskMode == 4 && tilingInfo_->winLeft >= 0 && tilingInfo_->winLeft < 100000000) {
            const int64_t winR =
                (tilingInfo_->winRight >= 0 && tilingInfo_->winRight < 100000000) ? tilingInfo_->winRight : 0;
            effS2 = std::min<int64_t>(effS2, effS1 + tilingInfo_->winLeft + winR);
        }
        const uint32_t tailAlign = tilingInfo_->kvTailAlign & 0xFFFFU;
        const uint32_t extraFullPages = (tilingInfo_->kvTailAlign >> 16U) & 0xFFFFU;
        if (tailAlign > 0U) {
            const int64_t fullPages = effS2 / static_cast<int64_t>(tailAlign);
            const int64_t fp4Pages = (fullPages > static_cast<int64_t>(extraFullPages))
                                         ? (fullPages - static_cast<int64_t>(extraFullPages))
                                         : 0;
            effS2 = fp4Pages * static_cast<int64_t>(tailAlign);
        }
        const int64_t estS2Tiles = (effS2 + 255) / 256;
        if (upperMTasks < static_cast<int64_t>(platformInfo_.aicNum) && estS2Tiles >= 2) {
            const uint32_t maxByCores = platformInfo_.aicNum / static_cast<uint32_t>(upperMTasks);
            uint32_t maxByTiles = static_cast<uint32_t>(estS2Tiles);
            if (upperMTasks >= 4 && estS2Tiles >= 8) {
                maxByTiles = static_cast<uint32_t>(estS2Tiles / 4);
            } else if (estS2Tiles >= 4) {
                maxByTiles = static_cast<uint32_t>(estS2Tiles / 2);
            }
            const uint32_t candSplits = std::min<uint32_t>({maxByCores, maxByTiles, FA_AIC_CORE_NUM});
            if (candSplits > 1U) {
                const int64_t tilesPerSplit = (estS2Tiles + candSplits - 1) / candSplits;
                const int64_t savedTiles = estS2Tiles - tilesPerSplit;
                if (savedTiles >= 4) {
                    numSplits = candSplits;
                }
            }
        }
    }
    tilingData_.baseTiling.flashAttnBaseParams.useInternalSchedule = useInternal;
    tilingData_.baseTiling.flashAttnBaseParams.qDescaleIsN2TGD = tilingInfo_->qDescaleIsN2TGD ? 1U : 0U;
    tilingData_.baseTiling.flashAttnBaseParams.mTileSize = mTileSize;
    tilingData_.baseTiling.flashAttnBaseParams.numSplits = numSplits;

    tilingData_.baseTiling.flashAttnAttenMaskParams.sparseMode = tilingInfo_->maskMode;
    tilingData_.baseTiling.flashAttnAttenMaskParams.winLefts = tilingInfo_->winLeft;
    tilingData_.baseTiling.flashAttnAttenMaskParams.winRights = tilingInfo_->winRight;
    tilingData_.baseTiling.flashAttnAttenMaskParams.attenMaskS1Size = (tilingInfo_->maskMode != 0) ? 2048 : 0;
    tilingData_.baseTiling.flashAttnAttenMaskParams.attenMaskS2Size = (tilingInfo_->maskMode != 0) ? 2048 : 0;
    tilingData_.baseTiling.flashAttnAttenMaskParams.isRowInvalid = true;

    tilingData_.baseTiling.flashAttnPageAttentionParams.paLayoutType = (uint8_t)(tilingInfo_->layoutKV);
    tilingData_.baseTiling.flashAttnPageAttentionParams.blockSize = tilingInfo_->blockSize;
    tilingData_.baseTiling.flashAttnPageAttentionParams.maxBlockNumPerBatch = tilingInfo_->maxBlockNumPerBatch;

    int64_t outSize = tilingInfo_->opParamInfo.attnOut.shape->GetStorageShape().GetShapeSize();
    int64_t lseSize =
        tilingInfo_->returnSoftmaxLse ? tilingInfo_->opParamInfo.lseOut.shape->GetStorageShape().GetShapeSize() : 0;
    uint32_t singleCoreSize = (outSize + platformInfo_.aivNum - 1) / (platformInfo_.aivNum);
    tilingData_.baseTiling.flashAttnEmptyTensorParams.singleCoreSize = singleCoreSize;
    tilingData_.baseTiling.flashAttnEmptyTensorParams.totalOutputSize = outSize;
    tilingData_.baseTiling.flashAttnEmptyTensorParams.totalSoftMaxLseOutputSize = lseSize;
    tilingData_.baseTiling.flashAttnEmptyTensorParams.needInit = false;
}

ge::graphStatus QuantFlashAttnTilingDn::SetTilingData(QuantFlashAttnTilingData &tilingData)
{
    QuantFlashAttnTilingData *tiling = context_->GetTilingData<QuantFlashAttnTilingData>();
    OP_CHECK_IF(tiling == nullptr, OP_LOGE(tilingInfo_->opName, "The tiling data is nullptr"), return ge::GRAPH_FAILED);
    *tiling = tilingData;
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE_FIA(Mxfp4FlashAttn, QuantFlashAttnTilingDn,
                             std::vector<int32_t>({static_cast<int32_t>(NpuArch::DAV_3510)}), 210);
REGISTER_TILING_TEMPLATE_FIA(QuantFlashAttn, QuantFlashAttnTilingDn,
                             std::vector<int32_t>({static_cast<int32_t>(NpuArch::DAV_3510)}), 210);
} // namespace optiling
