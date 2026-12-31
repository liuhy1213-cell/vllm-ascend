// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "arch35/qkv_rotate_quant_cache_kernel_arch35.h"
#include "qkv_rotate_quant_cache_template_tiling_key.h"

// HEAD_DIM selects the Q/K/V head width (128 or 256) and KV_MODE the KV cache
// element format (QKV_KV_MODE_C4 packs two E2M1 values per byte, QKV_KV_MODE_C8
// stores one E4M3 value per byte).
template <int TILE_SIZE, int CACHE_MODE, bool WRITE_V_SCALE, int HEAD_DIM, int KV_MODE>
__global__ __aicore__ void qkv_rotate_quant_cache(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR qk_rotation_t,
                                                  GM_ADDR reciprocal, GM_ADDR v_scales, GM_ADDR slots,
                                                  GM_ADDR v_rotation_t, GM_ADDR k_smooth, GM_ADDR q_packed,
                                                  GM_ADDR q_scales, GM_ADDR k_cache, GM_ADDR v_cache,
                                                  GM_ADDR k_scale_cache, GM_ADDR v_scale_cache, GM_ADDR q_res_packed,
                                                  GM_ADDR q_res_scales, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  REGISTER_TILING_DEFAULT(QkvRotateQuantCacheTilingData);
  InitSocState();
  constexpr uint32_t rows = TILE_SIZE == QKV_TILE_32 ? TINY_TILE_ROWS : SMALL_TILE_ROWS << TILE_SIZE;
  constexpr KvMode mode = KV_MODE == QKV_KV_MODE_C8 ? KvMode::C8 : KvMode::C4;
  GET_TILING_DATA_PTR_WITH_STRUCT(QkvRotateQuantCacheTilingData, data, tiling);
  QkvRotateQuantCacheKernel<HEAD_DIM, mode> kernel;
  kernel.Init({q, k, v, reciprocal, v_scales, slots, k_smooth, q_packed, q_scales, k_cache, v_cache, k_scale_cache,
               v_scale_cache, q_res_packed, q_res_scales},
              data->tokens, data->q_heads, data->kv_heads, data->page_stride_bytes, data->slot_capacity, data->flags,
              data->core_split, data->sparse_core_split);
  constexpr auto kind = static_cast<CacheLayout>(CACHE_MODE);
  kernel.template Process<rows, kind, WRITE_V_SCALE>(qk_rotation_t, v_rotation_t, (data->flags & V_ROTATION_FLAG) != 0);
}
