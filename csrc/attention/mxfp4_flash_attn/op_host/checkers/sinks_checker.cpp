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
 * \file sinks_checker.cpp
 * \brief Checker for sinks parameter (文档约束: Sinks参数组)
 */

#include <map>
#include <numeric>
#include <vector>
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "log/log.h"
#include "log/error_code.h"
#include "register/op_def_registry.h"
#include "../quant_flash_attn_tiling_info.h"
#include "sinks_checker.h"

namespace optiling {
namespace quant_flash_attn {
using std::map;
using std::pair;
using std::string;
using namespace ge;
using namespace Ops::Base;

ge::graphStatus SinksChecker::CheckSinglePara(const QuantFlashAttnTilingInfo &qfaInfo)
{
    const gert::Tensor *sinksTensor = qfaInfo.opParamInfo.sinks.tensor;
    if (sinksTensor != nullptr) {
        int64_t quantMode = (qfaInfo.opParamInfo.quantMode == nullptr) ? -1 : *qfaInfo.opParamInfo.quantMode;
        OP_CHECK_IF(quantMode != QUANT_MODE_MXFP4,
                    OP_LOGE(qfaInfo.opName, "%s is currently only supported for MxFP4.", SINKS_NAME.c_str()),
                    return ge::GRAPH_FAILED);
        const gert::CompileTimeTensorDesc *sinksDesc = qfaInfo.opParamInfo.sinks.desc;
        OP_CHECK_IF(sinksDesc == nullptr || sinksDesc->GetDataType() != ge::DT_FLOAT,
                    OP_LOGE_FOR_INVALID_DTYPE(qfaInfo.opName, SINKS_NAME.c_str(), "float32", "FLOAT32"),
                    return ge::GRAPH_FAILED);
        const gert::Shape &shape = sinksTensor->GetStorageShape();
        OP_CHECK_IF(shape.GetDimNum() != 1,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(qfaInfo.opName, SINKS_NAME.c_str(),
                                                 (std::to_string(shape.GetDimNum()) + "D").c_str(), "1D"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(shape.GetDim(0) != qfaInfo.n1Size,
                    OP_LOGE(qfaInfo.opName, "sinks shape must be (Q_N=%ld,), but got (%ld,).", qfaInfo.n1Size,
                            shape.GetDim(0)),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace quant_flash_attn
} // namespace optiling
