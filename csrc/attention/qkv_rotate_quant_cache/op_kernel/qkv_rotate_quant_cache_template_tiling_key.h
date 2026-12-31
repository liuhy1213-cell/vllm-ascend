// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "ascendc/host_api/tiling/template_argument.h"

#define QKV_TILE_64 0
#define QKV_TILE_128 1
#define QKV_TILE_32 3
#define QKV_CACHE_NZ 0
#define QKV_CACHE_BBND 1
#define QKV_CACHE_BNBD 2
#define QKV_HEAD_DIM_128 128
#define QKV_HEAD_DIM_256 256
#define QKV_KV_MODE_C4 0
#define QKV_KV_MODE_C8 1

ASCENDC_TPL_ARGS_DECL(QkvRotateQuantCache,
                      ASCENDC_TPL_UINT_DECL(TILE_SIZE, 2, ASCENDC_TPL_UI_LIST, QKV_TILE_64, QKV_TILE_128,
                                            QKV_TILE_32),
                      ASCENDC_TPL_UINT_DECL(CACHE_MODE, 2, ASCENDC_TPL_UI_LIST, QKV_CACHE_NZ, QKV_CACHE_BBND,
                                            QKV_CACHE_BNBD),
                      ASCENDC_TPL_BOOL_DECL(WRITE_V_SCALE, 0, 1),
                      ASCENDC_TPL_UINT_DECL(HEAD_DIM, 2, ASCENDC_TPL_UI_LIST, QKV_HEAD_DIM_128, QKV_HEAD_DIM_256),
                      ASCENDC_TPL_UINT_DECL(KV_MODE, 2, ASCENDC_TPL_UI_LIST, QKV_KV_MODE_C4, QKV_KV_MODE_C8));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(TILE_SIZE, ASCENDC_TPL_UI_LIST, QKV_TILE_64, QKV_TILE_128,
                                                          QKV_TILE_32),
                                     ASCENDC_TPL_UINT_SEL(CACHE_MODE, ASCENDC_TPL_UI_LIST, QKV_CACHE_NZ,
                                                          QKV_CACHE_BBND, QKV_CACHE_BNBD),
                                     ASCENDC_TPL_BOOL_SEL(WRITE_V_SCALE, 0, 1),
                                     ASCENDC_TPL_UINT_SEL(HEAD_DIM, ASCENDC_TPL_UI_LIST, QKV_HEAD_DIM_128,
                                                          QKV_HEAD_DIM_256),
                                     ASCENDC_TPL_UINT_SEL(KV_MODE, ASCENDC_TPL_UI_LIST, QKV_KV_MODE_C4,
                                                          QKV_KV_MODE_C8)));
