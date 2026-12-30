#ifndef QKV_ROTATE_QUANT_CACHE_PROTO_H_
#define QKV_ROTATE_QUANT_CACHE_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(QkvRotateQuantCache)
    .INPUT(q, ge::TensorType::ALL())
    .INPUT(k, ge::TensorType::ALL())
    .INPUT(v, ge::TensorType::ALL())
    .INPUT(qk_rotation_t, ge::TensorType::ALL())
    .INPUT(reciprocal, ge::TensorType::ALL())
    .OPTIONAL_INPUT(v_scales, ge::TensorType::ALL())
    .INPUT(slots, ge::TensorType::ALL())
    .OPTIONAL_INPUT(v_rotation_t, ge::TensorType::ALL())
    .OPTIONAL_INPUT(k_smooth, ge::TensorType::ALL())
    .OUTPUT(q_packed, ge::TensorType::ALL())
    .OUTPUT(q_scales, ge::TensorType::ALL())
    .OUTPUT(k_cache, ge::TensorType::ALL())
    .OUTPUT(v_cache, ge::TensorType::ALL())
    .OUTPUT(k_scale_cache, ge::TensorType::ALL())
    .OUTPUT(v_scale_cache, ge::TensorType::ALL())
    .OUTPUT(q_res_packed, ge::TensorType::ALL())
    .OUTPUT(q_res_scales, ge::TensorType::ALL())
    .REQUIRED_ATTR(n2tgd, Bool)
    .REQUIRED_ATTR(cache_layout, Int)
    .REQUIRED_ATTR(page_tokens, Int)
    .REQUIRED_ATTR(num_pages, Int)
    .REQUIRED_ATTR(page_stride_bytes, Int)
    .ATTR(write_v_scale, Bool, true)
    .ATTR(kv_mode, Int, 0)
    .ATTR(k_scale_search, Bool, true)
    .ATTR(dual_residual_q, Bool, false)
    .OP_END_FACTORY_REG(QkvRotateQuantCache);

}

#endif
