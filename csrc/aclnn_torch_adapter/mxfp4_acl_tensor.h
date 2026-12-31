// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "op_api_common.h"

#include <c10/util/Optional.h>

namespace vllm_ascend::mxfp4_adpt {

inline aclTensor* create_nd_acl_tensor(const at::Tensor& tensor, aclDataType dtype)
{
    TORCH_CHECK(tensor.defined(), "Mxfp4 ACLNN input tensor must be defined");
    static const auto aclCreateTensor = GET_OP_API_FUNC(aclCreateTensor);
    TORCH_CHECK(aclCreateTensor != nullptr, "aclCreateTensor is not available in op_api library");
    const int64_t ndim = tensor.dim();
    aclTensor* result = aclCreateTensor(tensor.sizes().data(), static_cast<uint64_t>(ndim), dtype,
                                        tensor.strides().data(), 0, ACL_FORMAT_ND,
                                        tensor.sizes().data(), static_cast<uint64_t>(ndim),
                                        const_cast<void*>(tensor.data_ptr()));
    TORCH_CHECK(result != nullptr, "aclCreateTensor failed for mxfp4 operator input");
    return result;
}

inline aclDataType scalar_type_to_acl(at::ScalarType scalar_type)
{
    const aclDataType dtype = kATenScalarTypeToAclDataTypeTable[static_cast<int64_t>(scalar_type)];
    TORCH_CHECK(dtype != ACL_DT_UNDEFINED, std::string(c10::toString(scalar_type)) + " is not supported");
    return dtype;
}

// Wrappers are passed to EXEC_NPU_CMD so that mxfp4 ACLNN descriptors always use
// ACL_FORMAT_ND (the generic ConvertType picks NCL/NCHW/NCDHW for 3D/4D/5D inputs)
// and packed uint8 MXFP4/E8M0 tensors can be exposed with their logical ACL dtypes.
struct NdTensor {
    const at::Tensor& tensor;
};

struct OptNdTensor {
    const c10::optional<at::Tensor>& tensor;
};

struct Fp4Tensor {
    const at::Tensor& tensor;
};

struct OptFp4Tensor {
    const c10::optional<at::Tensor>& tensor;
};

struct E8m0Tensor {
    const at::Tensor& tensor;
};

struct OptE8m0Tensor {
    const c10::optional<at::Tensor>& tensor;
};

inline aclTensor* ConvertType(const NdTensor& wrapped)
{
    return create_nd_acl_tensor(wrapped.tensor, scalar_type_to_acl(wrapped.tensor.scalar_type()));
}

inline aclTensor* ConvertType(const OptNdTensor& wrapped)
{
    if (!wrapped.tensor.has_value() || !wrapped.tensor->defined()) {
        return nullptr;
    }
    return ConvertType(NdTensor{*wrapped.tensor});
}

inline aclTensor* ConvertType(const Fp4Tensor& wrapped)
{
    const at::Tensor& packed = wrapped.tensor;
    TORCH_CHECK(packed.defined() && packed.scalar_type() == at::kByte,
                "MXFP4 packed tensor must be a defined uint8 tensor");
    const int64_t ndim = packed.dim();
    TORCH_CHECK(ndim > 0 && ndim <= 8, "MXFP4 packed tensor ndim must be in [1, 8]");
    int64_t dims[8];
    int64_t strides[8];
    for (int64_t i = 0; i < ndim; ++i) {
        dims[i] = packed.size(i);
        strides[i] = (i + 1 < ndim) ? packed.stride(i) * 2 : packed.stride(i);
    }
    dims[ndim - 1] *= 2;
    static const auto aclCreateTensor = GET_OP_API_FUNC(aclCreateTensor);
    TORCH_CHECK(aclCreateTensor != nullptr, "aclCreateTensor is not available in op_api library");
    aclTensor* result = aclCreateTensor(dims, static_cast<uint64_t>(ndim), ACL_FLOAT4_E2M1, strides, 0, ACL_FORMAT_ND,
                                        dims, static_cast<uint64_t>(ndim), const_cast<void*>(packed.data_ptr()));
    TORCH_CHECK(result != nullptr, "aclCreateTensor failed for MXFP4 tensor");
    return result;
}

inline aclTensor* ConvertType(const OptFp4Tensor& wrapped)
{
    if (!wrapped.tensor.has_value() || !wrapped.tensor->defined()) {
        return nullptr;
    }
    return ConvertType(Fp4Tensor{*wrapped.tensor});
}

inline aclTensor* ConvertType(const E8m0Tensor& wrapped)
{
    const at::Tensor& scale = wrapped.tensor;
    TORCH_CHECK(scale.defined() && scale.scalar_type() == at::kByte,
                "E8M0 scale tensor must be a defined uint8 tensor");
    return create_nd_acl_tensor(scale, ACL_FLOAT8_E8M0);
}

inline aclTensor* ConvertType(const OptE8m0Tensor& wrapped)
{
    if (!wrapped.tensor.has_value() || !wrapped.tensor->defined()) {
        return nullptr;
    }
    return ConvertType(E8m0Tensor{*wrapped.tensor});
}

}  // namespace vllm_ascend::mxfp4_adpt
