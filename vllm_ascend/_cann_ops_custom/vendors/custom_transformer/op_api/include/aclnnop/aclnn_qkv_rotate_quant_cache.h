
/*
 * calution: this file was generated automatically do not change it.
*/

#ifndef ACLNN_QKV_ROTATE_QUANT_CACHE_H_
#define ACLNN_QKV_ROTATE_QUANT_CACHE_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnQkvRotateQuantCacheGetWorkspaceSize
 * parameters :
 * q : required
 * k : required
 * v : required
 * qkRotationT : required
 * reciprocal : required
 * vScalesOptional : optional
 * slots : required
 * vRotationTOptional : optional
 * kSmoothOptional : optional
 * n2tgd : required
 * cacheLayout : required
 * pageTokens : required
 * numPages : required
 * pageStrideBytes : required
 * writeVScale : optional
 * kvMode : optional
 * kScaleSearch : optional
 * dualResidualQ : optional
 * qPackedOut : required
 * qScalesOut : required
 * kCacheOut : required
 * vCacheOut : required
 * kScaleCacheOut : required
 * vScaleCacheOutOptional : optional
 * qResPackedOutOptional : optional
 * qResScalesOutOptional : optional
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnQkvRotateQuantCacheGetWorkspaceSize(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *qkRotationT,
    const aclTensor *reciprocal,
    const aclTensor *vScalesOptional,
    const aclTensor *slots,
    const aclTensor *vRotationTOptional,
    const aclTensor *kSmoothOptional,
    bool n2tgd,
    int64_t cacheLayout,
    int64_t pageTokens,
    int64_t numPages,
    int64_t pageStrideBytes,
    bool writeVScale,
    int64_t kvMode,
    bool kScaleSearch,
    bool dualResidualQ,
    const aclTensor *qPackedOut,
    const aclTensor *qScalesOut,
    const aclTensor *kCacheOut,
    const aclTensor *vCacheOut,
    const aclTensor *kScaleCacheOut,
    const aclTensor *vScaleCacheOutOptional,
    const aclTensor *qResPackedOutOptional,
    const aclTensor *qResScalesOutOptional,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnQkvRotateQuantCache
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnQkvRotateQuantCache(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
