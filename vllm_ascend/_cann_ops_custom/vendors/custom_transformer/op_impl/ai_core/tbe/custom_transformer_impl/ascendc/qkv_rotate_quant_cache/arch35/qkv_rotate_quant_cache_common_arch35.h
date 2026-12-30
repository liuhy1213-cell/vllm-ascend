// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "../qkv_rotate_quant_cache_tiling_data.h"
#include "kernel_operator.h"

namespace vllm_ascend::mxkv {
using namespace AscendC;

constexpr uint32_t kVectorSubBlocks = 2;
constexpr uint32_t kSlots = 2;
constexpr uint32_t kInnerTile = 64;
constexpr uint32_t kFractal = 16;
constexpr uint32_t kGroupSize = SCALE_GROUP_SIZE;
// Head widths the arch35 kernels are instantiated for; a 128-wide row fills
// one 128-lane register, a 256-wide row two of them.
constexpr uint32_t kNarrowHead = 128;
constexpr uint32_t kWideHead = 256;
constexpr uint32_t kPaddedScaleBytes = CACHE_DMA_BYTES;
constexpr uint32_t kScalePairBytes = 2;
constexpr uint32_t kFlagReady = 0;
constexpr uint32_t kFlagFree = kFlagReady + kSlots;
constexpr uint32_t kFlagSmoothReady = 4;
constexpr uint32_t kAiv1FlagOffset = 16;
constexpr uint32_t kCrossCoreMode = 4;

// Geometry derived from the head width and the KV element format. C4 packs two
// E2M1 values per byte and C8 stores one E4M3 value per byte; both share one
// E8M0 scale per kGroupSize channels.
template <uint32_t Dim, KvMode Mode>
struct QkvFormat {
  static_assert(valid_head_size(Dim), "qkv_rotate_quant_cache supports head sizes 128 and 256");
  static constexpr uint32_t kWidth = Dim;
  static constexpr uint32_t kPackedWidth = Mode == KvMode::C4 ? Dim / 2 : Dim;
  static constexpr uint32_t kScalesPerRow = Dim / kGroupSize;
  static constexpr uint32_t kScalePairs = kScalesPerRow / kScalePairBytes;
  static constexpr uint32_t kScaleBankBytes = kScalePairs * kPaddedScaleBytes;
};

template <uint32_t Rows, uint32_t Dim>
struct TileLayout {
  static constexpr uint32_t halfRows = Rows / kVectorSubBlocks;
  static constexpr uint32_t accumSlots = Rows == TINY_TILE_ROWS ? 1 : kSlots;
  static constexpr uint32_t inputElements = halfRows * Dim;
  static constexpr uint32_t inputBytes = inputElements * sizeof(bfloat16_t);
  static constexpr uint32_t packedOffset = kSlots * inputBytes;
};

}  // namespace vllm_ascend::mxkv
