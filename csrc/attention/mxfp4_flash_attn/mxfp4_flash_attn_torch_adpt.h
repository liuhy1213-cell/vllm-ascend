// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "../../aclnn_torch_adapter/mxfp4_acl_tensor.h"

#include <string>
#include <tuple>
#include <vector>

namespace vllm_ascend::mxfp4_attn {

using namespace vllm_ascend::mxfp4_adpt;

inline std::tuple<at::Tensor, at::Tensor> mxfp4_flash_attn(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& qDescale,
    const at::Tensor& kDescale, const at::Tensor& vDescale, const c10::optional<at::Tensor>& blockTable,
    const c10::optional<at::Tensor>& pScale, const c10::optional<at::Tensor>& cuSeqlensQ,
    const c10::optional<at::Tensor>& cuSeqlensKv, const c10::optional<at::Tensor>& sequsedQ,
    const c10::optional<at::Tensor>& sequsedKv, const c10::optional<at::Tensor>& sinks,
    const c10::optional<at::Tensor>& attnMask, const c10::optional<at::Tensor>& metadata,
    const c10::optional<at::Tensor>& qResidual, const c10::optional<at::Tensor>& qResidualDescale, int64_t quantMode,
    double softmaxScale, int64_t maskMode, int64_t winLeft, int64_t winRight, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
    c10::string_view layoutQ, c10::string_view layoutQDescale, c10::string_view layoutKv, c10::string_view layoutOut,
    bool returnSoftmaxLse, int64_t pScaleMode, int64_t kvSkipPrefix, int64_t kvTailAlign)
{
    TORCH_CHECK(q.dim() >= 1, "MXFP4 FlashAttention requires a query tensor with at least one dimension");
    TORCH_CHECK(q.scalar_type() == at::kByte && k.scalar_type() == at::kByte && v.scalar_type() == at::kByte,
                "MXFP4 FlashAttention expects packed uint8 query/key/value tensors");
    TORCH_CHECK(qDescale.scalar_type() == at::kByte && kDescale.scalar_type() == at::kByte &&
                    vDescale.scalar_type() == at::kByte,
                "MXFP4 FlashAttention expects uint8 E8M0 query/key/value descale tensors");

    // Output dtype is always BF16, logical head_dim = packed_last_dim * 2.
    std::vector<int64_t> outShape(q.sizes().begin(), q.sizes().end());
    outShape.back() *= 2;
    const auto bf16Opts = q.options().dtype(at::kBFloat16);
    at::Tensor attnOut = at::empty(outShape, bf16Opts);

    const auto f32Opts = q.options().dtype(at::kFloat);
    at::Tensor lseOut = at::empty({0}, f32Opts);
    if (returnSoftmaxLse) {
        const std::string layoutQStr(layoutQ);
        if (layoutQStr == "TND") {
            lseOut = at::empty({q.size(1), q.size(0)}, f32Opts);
        } else if (layoutQStr == "BNSD") {
            lseOut = at::empty({q.size(0), q.size(1), q.size(2)}, f32Opts);
        } else {
            lseOut = at::empty({q.size(0), q.size(2), q.size(1)}, f32Opts);
        }
    }

    std::string layoutQStr(layoutQ);
    std::string layoutQDescaleStr(layoutQDescale);
    std::string layoutKvStr(layoutKv);
    std::string layoutOutStr(layoutOut);
    char* layoutQPtr = const_cast<char*>(layoutQStr.c_str());
    char* layoutQDescalePtr = const_cast<char*>(layoutQDescaleStr.c_str());
    char* layoutKvPtr = const_cast<char*>(layoutKvStr.c_str());
    char* layoutOutPtr = const_cast<char*>(layoutOutStr.c_str());

    Fp4Tensor qW{q};
    Fp4Tensor kW{k};
    Fp4Tensor vW{v};
    E8m0Tensor qDescaleW{qDescale};
    E8m0Tensor kDescaleW{kDescale};
    E8m0Tensor vDescaleW{vDescale};
    OptNdTensor blockTableW{blockTable};
    OptNdTensor pScaleW{pScale};
    OptNdTensor cuSeqlensQW{cuSeqlensQ};
    OptNdTensor cuSeqlensKvW{cuSeqlensKv};
    OptNdTensor sequsedQW{sequsedQ};
    OptNdTensor sequsedKvW{sequsedKv};
    OptNdTensor sinksW{sinks};
    OptNdTensor attnMaskW{attnMask};
    OptNdTensor metadataW{metadata};
    OptFp4Tensor qResidualW{qResidual};
    OptE8m0Tensor qResidualDescaleW{qResidualDescale};
    NdTensor attnOutW{attnOut};
    c10::optional<at::Tensor> lseOpt =
        returnSoftmaxLse ? c10::optional<at::Tensor>(lseOut) : c10::nullopt;
    OptNdTensor lseW{lseOpt};

    EXEC_NPU_CMD(aclnnMxfp4FlashAttn, qW, kW, vW, qDescaleW, kDescaleW, vDescaleW, blockTableW, pScaleW, cuSeqlensQW,
                 cuSeqlensKvW, sequsedQW, sequsedKvW, sinksW, attnMaskW, metadataW, qResidualW, qResidualDescaleW,
                 quantMode, softmaxScale, maskMode, winLeft, winRight, maxSeqlenQ, maxSeqlenKv, layoutQPtr,
                 layoutQDescalePtr, layoutKvPtr, layoutOutPtr, returnSoftmaxLse, pScaleMode, kvSkipPrefix, kvTailAlign,
                 attnOutW, lseW);
    return {attnOut, lseOut};
}

}  // namespace vllm_ascend::mxfp4_attn
