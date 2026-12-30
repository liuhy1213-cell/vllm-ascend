
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_INNER_MXFP4FLASH_ATTN_H_
#define ACLNN_INNER_MXFP4FLASH_ATTN_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnInnerMxfp4FlashAttnGetWorkspaceSize
 * parameters :
 * q : required
 * k : required
 * v : required
 * qDescale : required
 * kDescale : required
 * vDescale : required
 * blockTableOptional : optional
 * pScaleOptional : optional
 * cuSeqlensQOptional : optional
 * cuSeqlensKvOptional : optional
 * sequsedQOptional : optional
 * sequsedKvOptional : optional
 * sinksOptional : optional
 * attnMaskOptional : optional
 * metadataOptional : optional
 * qResidualOptional : optional
 * qResidualDescaleOptional : optional
 * quantMode : required
 * softmaxScale : optional
 * maskMode : optional
 * winLeft : optional
 * winRight : optional
 * maxSeqlenQ : optional
 * maxSeqlenKv : optional
 * layoutQOptional : optional
 * layoutQDescaleOptional : optional
 * layoutKvOptional : optional
 * layoutOutOptional : optional
 * returnSoftmaxLse : optional
 * pScaleMode : optional
 * kvSkipPrefix : optional
 * kvTailAlign : optional
 * attnOutOut : required
 * softmaxLseOutOptional : optional
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnInnerMxfp4FlashAttnGetWorkspaceSize(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *qDescale,
    const aclTensor *kDescale,
    const aclTensor *vDescale,
    const aclTensor *blockTableOptional,
    const aclTensor *pScaleOptional,
    const aclTensor *cuSeqlensQOptional,
    const aclTensor *cuSeqlensKvOptional,
    const aclTensor *sequsedQOptional,
    const aclTensor *sequsedKvOptional,
    const aclTensor *sinksOptional,
    const aclTensor *attnMaskOptional,
    const aclTensor *metadataOptional,
    const aclTensor *qResidualOptional,
    const aclTensor *qResidualDescaleOptional,
    int64_t quantMode,
    double softmaxScale,
    int64_t maskMode,
    int64_t winLeft,
    int64_t winRight,
    int64_t maxSeqlenQ,
    int64_t maxSeqlenKv,
    char *layoutQOptional,
    char *layoutQDescaleOptional,
    char *layoutKvOptional,
    char *layoutOutOptional,
    bool returnSoftmaxLse,
    int64_t pScaleMode,
    int64_t kvSkipPrefix,
    int64_t kvTailAlign,
    const aclTensor *attnOutOut,
    const aclTensor *softmaxLseOutOptional,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnInnerMxfp4FlashAttn
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnInnerMxfp4FlashAttn(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
