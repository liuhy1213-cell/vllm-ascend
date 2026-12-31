// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "op_kernel/qkv_rotate_quant_cache_tiling_data.h"

#include "../../aclnn_torch_adapter/mxfp4_acl_tensor.h"

#include <torch_npu/csrc/core/npu/NPUGuard.h>

#include <tuple>

namespace vllm_ascend::mxkv {

using namespace vllm_ascend::mxfp4_adpt;

inline std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> qkv_rotate_quant_cache(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, const at::Tensor& rotationT,
    const at::Tensor& reciprocal, const c10::optional<at::Tensor>& vScales, const at::Tensor& slots,
    const c10::optional<at::Tensor>& vRotationT, const c10::optional<at::Tensor>& kSmooth, at::Tensor kCache,
    at::Tensor vCache, at::Tensor kScaleCache, c10::optional<at::Tensor> vScaleCache, bool n2tgd,
    int64_t cacheLayout, int64_t pageTokens, int64_t numPages, int64_t pageStrideBytes, bool writeVScale,
    int64_t kvMode, bool kScaleSearch, bool dualResidualQ)
{
    TORCH_CHECK(query.dim() == 3 && key.dim() == 3 && value.dim() == 3,
                "QKV rotation expects TND Q/K/V inputs");
    const auto device = query.device();
    TORCH_CHECK(query.scalar_type() == at::kBFloat16 && key.scalar_type() == at::kBFloat16 &&
                    value.scalar_type() == at::kBFloat16,
                "QKV rotation expects BF16 inputs");
    TORCH_CHECK(key.device() == device && value.device() == device && rotationT.device() == device &&
                    reciprocal.device() == device && slots.device() == device && kCache.device() == device &&
                    vCache.device() == device && kScaleCache.device() == device,
                "QKV rotation inputs must be on the same device");
    const int64_t tokens = query.size(0);
    const int64_t qHeads = query.size(1);
    const int64_t headSize = query.size(2);
    const int64_t kvHeads = key.size(1);
    TORCH_CHECK(tokens == key.size(0) && tokens == value.size(0) && key.size(2) == headSize &&
                    value.size(1) == kvHeads && value.size(2) == headSize,
                "QKV rotation requires TND Q/K/V with equal token counts and head width");
    TORCH_CHECK(valid_head_size(headSize) && valid_kv_mode(kvMode),
                "QKV rotation requires head size 128 or 256 and kv_mode 0 (C4) or 1 (C8)");
    TORCH_CHECK(qHeads > 0 && kvHeads > 0 && qHeads % kvHeads == 0 && kvHeads <= MAX_CUBE_KV_HEADS,
                "QKV rotation requires positive Q heads divisible by KV heads and at most ",
                MAX_CUBE_KV_HEADS, " KV heads per rank");
    TORCH_CHECK(rotationT.dim() == 2 && rotationT.size(0) == headSize && rotationT.size(1) == headSize &&
                    rotationT.is_contiguous() && reciprocal.numel() == kvHeads * headSize && reciprocal.is_contiguous(),
                "QKV rotation requires a contiguous transposed matrix and static V scales");
    TORCH_CHECK(slots.dim() == 1 && slots.numel() == tokens &&
                    (slots.scalar_type() == at::kLong || slots.scalar_type() == at::kInt),
                "QKV rotation requires contiguous int32 or int64 slots with one entry per token");
    if (vRotationT.has_value()) {
        TORCH_CHECK(vRotationT->device() == device && vRotationT->scalar_type() == at::kBFloat16 &&
                        vRotationT->sizes() == rotationT.sizes() && vRotationT->is_contiguous(),
                    "QKV V rotation requires a contiguous BF16 square matrix matching the head width");
    }
    if (kSmooth.has_value()) {
        TORCH_CHECK(kSmooth->device() == device && kSmooth->scalar_type() == at::kBFloat16 &&
                        kSmooth->numel() == kvHeads * headSize,
                    "QKV key smoothing requires a BF16 tensor with kv_heads * head_size elements");
    }
    if (writeVScale) {
        TORCH_CHECK(vScales.has_value() && vScaleCache.has_value(),
                    "write_v_scale=True requires v_scales and v_scale_cache");
        TORCH_CHECK(vScales->device() == device && vScales->scalar_type() == at::kByte && vScales->is_contiguous() &&
                        vScales->numel() == kvHeads * headSize,
                    "QKV direct cache write requires contiguous uint8 static V scales");
    }
    TORCH_CHECK(cacheLayout >= static_cast<int64_t>(CacheLayout::PA_NZ) &&
                    cacheLayout <= static_cast<int64_t>(CacheLayout::PA_BNBD),
                "Unsupported QKV cache layout: ", cacheLayout);
    TORCH_CHECK(pageTokens > 0 && numPages > 0, "QKV paged cache requires positive page_tokens and num_pages");

    const int64_t packedD = kv_bytes_per_head_token(headSize, kvMode);
    const int64_t scaleD = headSize / SCALE_GROUP_SIZE;
    const int64_t effPitch = pageStrideBytes > 0
                                 ? pageStrideBytes
                                 : ((kCache.dim() >= 2 && kCache.stride(0) > 0)
                                        ? kCache.stride(0)
                                        : pageTokens * kvHeads * packedD);
    TORCH_CHECK(effPitch > 0, "QKV paged cache requires a positive page pitch");
    const auto checkCache = [&](const at::Tensor& cache, const char* name) {
        TORCH_CHECK(cache.device() == device && cache.scalar_type() == at::kByte && cache.dim() >= 2 &&
                        cache.size(0) == numPages && cache.stride(0) == effPitch,
                    "QKV direct cache write requires page-pitched uint8 views for ", name);
    };
    checkCache(kCache, "k_cache");
    checkCache(vCache, "v_cache");
    checkCache(kScaleCache, "k_scale_cache");
    if (vScaleCache.has_value() && vScaleCache->defined()) {
        checkCache(*vScaleCache, "v_scale_cache");
    }

    const int64_t dataSpan = (numPages - 1) * effPitch + pageTokens * kvHeads * packedD;
    const int64_t scaleSpan = (numPages - 1) * effPitch + pageTokens * kvHeads * scaleD;
    const auto makeSpan = [](const at::Tensor& cache, int64_t span) { return cache.as_strided({span}, {1}); };

    const auto byteOpts = query.options().dtype(at::kByte);
    at::Tensor qPacked = at::empty({tokens, qHeads, packedD}, byteOpts);
    at::Tensor qScales = n2tgd ? at::empty({kvHeads, tokens, qHeads / kvHeads, scaleD}, byteOpts)
                               : at::empty({tokens, qHeads, scaleD}, byteOpts);
    c10::optional<at::Tensor> qResPackedOpt = c10::nullopt;
    c10::optional<at::Tensor> qResScalesOpt = c10::nullopt;
    if (dualResidualQ) {
        qResPackedOpt = at::empty_like(qPacked);
        qResScalesOpt = at::empty_like(qScales);
    }
    at::Tensor qResPacked = dualResidualQ ? *qResPackedOpt : at::empty({0}, byteOpts);
    at::Tensor qResScales = dualResidualQ ? *qResScalesOpt : at::empty({0}, byteOpts);

    if (tokens == 0) {
        return {qPacked, qScales, qResPacked, qResScales};
    }

    const c10_npu::NPUGuard guard(device);
    const at::Tensor kCacheSpan = makeSpan(kCache, dataSpan);
    const at::Tensor vCacheSpan = makeSpan(vCache, dataSpan);
    const at::Tensor kScaleSpan = makeSpan(kScaleCache, scaleSpan);
    c10::optional<at::Tensor> vScaleSpanOpt = c10::nullopt;
    if (vScaleCache.has_value() && vScaleCache->defined()) {
        vScaleSpanOpt = makeSpan(*vScaleCache, scaleSpan);
    }

    NdTensor queryW{query};
    NdTensor keyW{key};
    NdTensor valueW{value};
    NdTensor rotationW{rotationT};
    NdTensor reciprocalW{reciprocal};
    OptNdTensor vScalesW{vScales};
    NdTensor slotsW{slots};
    OptNdTensor vRotationW{vRotationT};
    OptNdTensor kSmoothW{kSmooth};
    NdTensor qPackedW{qPacked};
    NdTensor qScalesW{qScales};
    NdTensor kCacheW{kCacheSpan};
    NdTensor vCacheW{vCacheSpan};
    NdTensor kScaleW{kScaleSpan};
    OptNdTensor vScaleW{vScaleSpanOpt};
    OptNdTensor qResPackedW{qResPackedOpt};
    OptNdTensor qResScalesW{qResScalesOpt};

    EXEC_NPU_CMD(aclnnQkvRotateQuantCache, queryW, keyW, valueW, rotationW, reciprocalW, vScalesW, slotsW, vRotationW,
                 kSmoothW, n2tgd, cacheLayout, pageTokens, numPages, effPitch, writeVScale, kvMode, kScaleSearch,
                 dualResidualQ, qPackedW, qScalesW, kCacheW, vCacheW, kScaleW, vScaleW, qResPackedW, qResScalesW);
    return {qPacked, qScales, qResPacked, qResScales};
}

}  // namespace vllm_ascend::mxkv
