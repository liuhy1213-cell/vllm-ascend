/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_mxfp4_flash_attn.h"

#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_log.h"
#include "aclnn_mxfp4_flash_attn_inner.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

// 第一段接口：计算workspace大小
aclnnStatus aclnnMxfp4FlashAttnGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *qDescale, const aclTensor *kDescale,
    const aclTensor *vDescale, const aclTensor *blockTableOptional, const aclTensor *pScaleOptional,
    const aclTensor *cuSeqlensQOptional, const aclTensor *cuSeqlensKvOptional, const aclTensor *sequsedQOptional,
    const aclTensor *sequsedKvOptional, const aclTensor *sinksOptional, const aclTensor *attnMaskOptional,
    const aclTensor *metadataOptional, const aclTensor *qResidualOptional, const aclTensor *qResidualDescaleOptional,
    int64_t quantMode, double softmaxScale, int64_t maskMode, int64_t winLeft, int64_t winRight, int64_t maxSeqlenQ,
    int64_t maxSeqlenKV, const char *layoutQ, const char *layoutQDescale, const char *layoutKv, const char *layoutOut,
    bool returnSoftmaxLse, int64_t pScaleMode, int64_t kvSkipPrefix, int64_t kvTailAlign, const aclTensor *attnOut,
    const aclTensor *softmaxLseOptional, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    OP_LOGI("start aclnnMxfp4FlashAttnGetWorkspaceSize");
    OP_LOGI("quant_mode = %ld", static_cast<long>(quantMode));

    // sinks shape为{0}时置nullptr
    QuantFlashAttnProcessSinks(sinksOptional);

    const aclTensor *placeHolder = nullptr;
    const aclTensor *tempTensor = nullptr;
    aclnnStatus procRet = QuantFlashAttnProcessSoftmaxLse(returnSoftmaxLse, softmaxLseOptional, tempTensor, placeHolder);
    if (procRet != ACLNN_SUCCESS) {
        return procRet;
    }

    aclnnStatus ret = aclnnInnerMxfp4FlashAttnGetWorkspaceSize(
        q, k, v, qDescale, kDescale, vDescale, blockTableOptional, pScaleOptional, cuSeqlensQOptional,
        cuSeqlensKvOptional, sequsedQOptional, sequsedKvOptional, sinksOptional, attnMaskOptional, metadataOptional,
        qResidualOptional, qResidualDescaleOptional, quantMode, softmaxScale, maskMode, winLeft, winRight, maxSeqlenQ,
        maxSeqlenKV, layoutQ, layoutQDescale, layoutKv, layoutOut, returnSoftmaxLse, pScaleMode, kvSkipPrefix,
        kvTailAlign, attnOut, placeHolder, workspaceSize, executor);

    // 销毁占位符
    if (!returnSoftmaxLse) {
        aclDestroyTensor(tempTensor);
    }

    return ret;
}

// 第二段接口：执行计算
aclnnStatus aclnnMxfp4FlashAttn(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                const aclrtStream stream)
{
    return aclnnInnerMxfp4FlashAttn(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
