#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""C8-MXFP (MXFP8) KV cache attention backend (QFA dual-operator interface).

Installed per layer by the ModelSlim C8 quantization method
(quantization/methods/kv_cache/mxfp_c8.py) instead of being resolved through
the backend registry: create_weights assigns ``layer.attn_backend`` and swaps
``layer.impl.__class__``, so importing this module is only required on the
C8 path. Also carries the KV cache layout primitives (packet-packed page
layout, scale-cache shapes, PA_NZ scatter/fill, strided view construction)
shared by the backend and the model runner.
"""

import math
import os
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm.config import VllmConfig
from vllm.v1.attention.backend import (  # type: ignore
    AttentionCGSupport,
    AttentionLayer,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
    AscendMetadata,
)
from vllm_ascend import envs
from vllm.utils.torch_utils import direct_register_custom_op
from cann_ops_transformer.ops import quant_flash_attn as _qfa_op
import vllm_ascend.ops.triton.mxfp_quant_scatter as _mxfp_qs_mod
import vllm_ascend.ops.triton.sink as _sink_mod
from vllm_ascend.attention.utils import enable_dcp, enable_pcp, notify_kv_cache_written

ENABLE_K2_SINK_MX = True
K2_MAX_TOKENS = 8192
ENABLE_K5_Q_KV = True
K5_MAX_TOKENS = 480
ENABLE_HADAMARD_K2_K5 = True

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _c8_hadamard128_qk_kernel(
        q_ptr,
        q_out_ptr,
        k_ptr,
        k_out_ptr,
        h_ptr,
        q_rows,
        k_rows,
        q_blocks,
        scale,
        BLOCK_M: tl.constexpr,
        ROTATE_K: tl.constexpr,
    ):
        """Fused Q+K Hadamard-128 rotation on Cube (BF16 exact +/-1 operands, FP32 acc)."""
        pid = tl.program_id(0)
        d = tl.arange(0, 128)
        h = tl.load(h_ptr + d[:, None] * 128 + d[None, :])
        if pid < q_blocks:
            r = pid * BLOCK_M + tl.arange(0, BLOCK_M)
            mask = r < q_rows
            offs = r[:, None].to(tl.int64) * 128 + d[None, :]
            x = tl.load(q_ptr + offs, mask=mask[:, None], other=0.0)
            y = (tl.dot(x, h, out_dtype=tl.float32) * scale).to(tl.bfloat16)
            tl.store(q_out_ptr + offs, y, mask=mask[:, None])
        elif ROTATE_K:
            k_pid = pid - q_blocks
            r = k_pid * BLOCK_M + tl.arange(0, BLOCK_M)
            mask = r < k_rows
            offs = r[:, None].to(tl.int64) * 128 + d[None, :]
            x = tl.load(k_ptr + offs, mask=mask[:, None], other=0.0)
            y = (tl.dot(x, h, out_dtype=tl.float32) * scale).to(tl.bfloat16)
            tl.store(k_out_ptr + offs, y, mask=mask[:, None])

except Exception:
    _c8_hadamard128_qk_kernel = None


def is_mxfp4_kv_enabled() -> bool:
    """Return True when native MXFP4 KV cache ops (vllm_ascend.ops.mxfp4_ops) are enabled."""
    try:
        from vllm_ascend.ascend_config import get_ascend_config

        if getattr(get_ascend_config(), "enable_mxfp4_kv", False):
            return True
    except Exception:
        pass
    return bool(envs.VLLM_ASCEND_MXFP4_KV)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    record_attention_compute_start,
)
from vllm_ascend.utils import uses_kv_pool_connector, uses_mooncake_connector

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheSpec


# KV cache MXFP8 scale layouts, PA_NZ flavor (QFA layout_kv="PA_NZ"; golden
# reference: quant_flash_attn_golden.py "PA_NZ: fp8=[Bn,N,D//32,Bs,32],
# Kscale=[Bn,N,Bs//16,D//64,16,2], Vscale=[Bn,N,D//16,Bs//64,16,2]"). The
# One kernel block owns [K | K_scale | V | V_scale | padding]. All four
# views share the physical block pitch. Scale tensors retain their own
# six-dimensional shape; operator stride support requires NPU validation.
# The trailing 2 stores even/odd 32-element MX scale groups.
# K scale token:  [num_tokens, num_kv_heads, head_dim // 64, 2]
# K scale cache:  [num_blocks, num_kv_heads, block_size // 16, head_dim // 64, 16, 2]
# V scale token (axis=0 quant): [cdiv(num_tokens, 64), num_kv_heads, head_dim, 2]
# V scale cache:  [num_blocks, num_kv_heads, head_dim // 16, block_size // 64, 16, 2]
MXFP_KV_SCALE_GROUP_SIZE = 64
MXFP_KV_SCALE_VALUES_PER_GROUP = 2
MXFP_KV_NZ_DIM_FRAG = 32
MXFP_K_SCALE_NZ_TOKEN_FRAG = 16
MXFP_V_SCALE_NZ_DIM_FRAG = 16
# Unified per-block scale bytes: num_kv_heads * block_size * head_dim / MXFP8_GROUP_SIZE (K and V).
MXFP8_GROUP_SIZE = 32
# E8M0 scale elements are always 1 byte in KV cache budgeting.
MXFP_SCALE_DTYPE_SIZE = 1


def validate_mxfp_k_scale_head_dim(head_dim: int) -> None:
    if head_dim % MXFP_KV_SCALE_GROUP_SIZE != 0:
        raise ValueError(
            f"C8_MXFP K scale cache requires head_dim divisible by {MXFP_KV_SCALE_GROUP_SIZE}, got {head_dim}."
        )


def validate_mxfp_v_scale_block_size(block_size: int) -> None:
    if block_size % MXFP_KV_SCALE_GROUP_SIZE != 0:
        raise ValueError(
            f"C8_MXFP V scale cache requires block_size divisible by {MXFP_KV_SCALE_GROUP_SIZE}, got {block_size}."
        )


def mxfp_kv_scale_groups(head_dim: int) -> int:
    validate_mxfp_k_scale_head_dim(head_dim)
    return head_dim // MXFP_KV_SCALE_GROUP_SIZE


def mxfp_kv_block_scale_groups(block_size: int) -> int:
    validate_mxfp_v_scale_block_size(block_size)
    return block_size // MXFP_KV_SCALE_GROUP_SIZE


def mxfp_k_scale_page_bytes(num_kv_heads: int, block_size: int, head_dim: int) -> int:
    """Bytes per block for k_scale cache."""
    validate_mxfp_k_scale_head_dim(head_dim)
    return num_kv_heads * block_size * head_dim // MXFP8_GROUP_SIZE


def mxfp_v_scale_page_bytes(num_kv_heads: int, block_size: int, head_dim: int) -> int:
    """Bytes per block for v_scale cache."""
    validate_mxfp_v_scale_block_size(block_size)
    return num_kv_heads * block_size * head_dim // MXFP8_GROUP_SIZE


def mxfp_k_scale_cache_shape(
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[int, int, int, int, int, int]:
    return (
        num_blocks,
        num_kv_heads,
        block_size // MXFP_K_SCALE_NZ_TOKEN_FRAG,
        mxfp_kv_scale_groups(head_dim),
        MXFP_K_SCALE_NZ_TOKEN_FRAG,
        MXFP_KV_SCALE_VALUES_PER_GROUP,
    )


def mxfp_v_scale_cache_shape(
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[int, int, int, int, int, int]:
    if head_dim <= 0 or head_dim % MXFP_KV_NZ_DIM_FRAG:
        raise ValueError(f"MXFP V head_dim must be a positive multiple of 32, got {head_dim}.")
    return (
        num_blocks,
        num_kv_heads,
        head_dim // MXFP_V_SCALE_NZ_DIM_FRAG,
        mxfp_kv_block_scale_groups(block_size),
        MXFP_V_SCALE_NZ_DIM_FRAG,
        MXFP_KV_SCALE_VALUES_PER_GROUP,
    )


def mxfp_kv_page_size_bytes(
    block_size: int,
    num_kv_heads: int,
    k_dim: int,
    v_dim: int,
    kv_dtype_size: int,
) -> int:
    """Bytes per KV cache page for C8_MXFP (FP8 K/V tensors + E8M0 scale caches)."""
    kv_bytes = block_size * num_kv_heads * (k_dim + v_dim) * kv_dtype_size
    scale_bytes = (
        mxfp_k_scale_page_bytes(num_kv_heads, block_size, k_dim)
        + mxfp_v_scale_page_bytes(num_kv_heads, block_size, v_dim)
    ) * MXFP_SCALE_DTYPE_SIZE
    return kv_bytes + scale_bytes


def mxfp_packet_section_sizes(num_kv_heads: int, block_size: int, k_dim: int, v_dim: int, *, force_mxfp8: bool = False) -> tuple[int, int, int, int]:
    """Byte sizes in physical order: K, K_scale, V, V_scale."""
    if num_kv_heads <= 0:
        raise ValueError("MXFP cache requires at least one KV head.")
    mxfp_v_scale_cache_shape(1, block_size, num_kv_heads, v_dim)
    if is_mxfp4_kv_enabled() and not force_mxfp8:
        if k_dim % 64 != 0 or v_dim % 64 != 0:
            raise ValueError(f"MXFP4 KV cache requires head dims divisible by 64, got k={k_dim}, v={v_dim}.")
        k_elem_bytes = k_dim // 2
        v_elem_bytes = v_dim // 2
    else:
        k_elem_bytes = k_dim
        v_elem_bytes = v_dim
    return (
        num_kv_heads * block_size * k_elem_bytes,
        mxfp_k_scale_page_bytes(num_kv_heads, block_size, k_dim),
        num_kv_heads * block_size * v_elem_bytes,
        mxfp_v_scale_page_bytes(num_kv_heads, block_size, v_dim),
    )


def mxfp_packet_size_bytes(num_kv_heads: int, block_size: int, k_dim: int, v_dim: int) -> int:
    return sum(mxfp_packet_section_sizes(num_kv_heads, block_size, k_dim, v_dim))


def mxfp_cache_spec(
    spec: "FullAttentionSpec | SlidingWindowSpec",
    *,
    force_mxfp8: bool = False,
) -> "FullAttentionSpec | SlidingWindowSpec":
    """Budget scales through upstream state_content_bytes, preserving real D."""
    k_dim, v_dim = spec.head_size, spec.head_size_v
    if spec.tokens_per_state != 1 or spec.num_heads != spec.num_kv_heads:
        raise ValueError("MXFP cache requires one stored state per token and one slot per KV head.")
    mxfp_packet_section_sizes(spec.num_kv_heads, spec.block_size, k_dim, v_dim, force_mxfp8=force_mxfp8)
    result = replace(
        spec,
        dtype=torch.float8_e4m3fn,
        state_content_bytes=((k_dim + v_dim) // 2 if (is_mxfp4_kv_enabled() and not force_mxfp8) else (k_dim + v_dim)) + (k_dim + v_dim) // MXFP8_GROUP_SIZE,
    )
    if result.page_size_padded is not None and result.page_size_padded < result.unpadded_page_size_bytes:
        raise ValueError("MXFP padded page is smaller than its K/V and scale payload.")
    return result


def is_mxfp_cache_spec(spec: "KVCacheSpec") -> bool:
    """Whether ``spec`` describes an MXFP8 packet-packed KV cache.

    ``--kv-cache-dtype mxfp8`` is a global switch, but
    ``--kv-cache-dtype-skip-layers`` keeps some layers (every sliding window
    layer, plus a sliding-window draft model) on the model dtype. vLLM
    promotes those ``SlidingWindowSpec`` entries to ``FullAttentionSpec``
    whenever the layers share one block pool -- the hybrid KV cache manager
    does it, and so does ``unify_hybrid_kv_cache_specs`` when it is disabled for
    a hybrid model -- so ``type(spec) is FullAttentionSpec`` alone also matches
    BF16 layers. ``mxfp_cache_spec`` is what marks a layer as MXFP8, and it
    rewrites the dtype, so test the dtype instead of the global flag.
    """
    return type(spec) in (FullAttentionSpec, SlidingWindowSpec) and spec.dtype == torch.float8_e4m3fn


def mxfp_paged_cache_views(
    raw_tensor: torch.Tensor,
    num_kernel_blocks: int,
    num_kv_heads: int,
    k_dim: int,
    v_dim: int,
    block_size: int,
    *,
    page_stride_bytes: int | None = None,
    force_mxfp8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct four views without allocating a temporary cache tensor."""
    if raw_tensor.ndim != 1 or raw_tensor.dtype != torch.int8 or raw_tensor.stride(0) != 1:
        raise ValueError("MXFP raw cache must be a contiguous 1-D int8 view.")
    if num_kernel_blocks <= 0:
        raise ValueError("MXFP cache requires at least one kernel block.")
    k_bytes, ks_bytes, v_bytes, vs_bytes = mxfp_packet_section_sizes(num_kv_heads, block_size, k_dim, v_dim, force_mxfp8=force_mxfp8)
    payload_bytes = k_bytes + ks_bytes + v_bytes + vs_bytes
    pitch = payload_bytes if page_stride_bytes is None else page_stride_bytes
    if pitch < payload_bytes or raw_tensor.numel() < num_kernel_blocks * pitch:
        raise ValueError("MXFP raw cache or physical page pitch is smaller than the payload.")
    use_fp4 = is_mxfp4_kv_enabled() and not force_mxfp8
    k_packed_dim = (k_dim // 2) if use_fp4 else k_dim
    v_packed_dim = (v_dim // 2) if use_fp4 else v_dim
    shapes = (
        (num_kernel_blocks, num_kv_heads, k_packed_dim // MXFP_KV_NZ_DIM_FRAG, block_size, MXFP_KV_NZ_DIM_FRAG),
        (num_kernel_blocks, num_kv_heads, v_packed_dim // MXFP_KV_NZ_DIM_FRAG, block_size, MXFP_KV_NZ_DIM_FRAG),
        mxfp_k_scale_cache_shape(num_kernel_blocks, block_size, num_kv_heads, k_dim),
        mxfp_v_scale_cache_shape(num_kernel_blocks, block_size, num_kv_heads, v_dim),
    )
    offsets = (0, k_bytes + ks_bytes, k_bytes, k_bytes + ks_bytes + v_bytes)
    kv_dt = torch.uint8 if use_fp4 else torch.float8_e4m3fn
    dtypes = (kv_dt, kv_dt, torch.uint8, torch.uint8)
    views = []
    for shape, offset, dtype in zip(shapes, offsets, dtypes):
        # All elements are one byte. as_strided uses an absolute storage offset,
        # even when raw_tensor is a slice of an aligned/shared allocation.
        strides = (pitch, *(math.prod(shape[i + 1 :]) for i in range(1, len(shape))))
        views.append(
            torch.as_strided(
                raw_tensor.view(dtype), shape, strides, storage_offset=raw_tensor.storage_offset() + offset
            )
        )
    return tuple(views)


def mxfp_cache_views_for_spec(
    raw_tensor: torch.Tensor,
    spec: "FullAttentionSpec",
    kernel_block_size: int,
    *,
    force_mxfp8: bool = False,
):
    """Translate scheduler pages (including padding) into kernel block views."""
    if kernel_block_size <= 0 or spec.block_size % kernel_block_size:
        raise ValueError("MXFP scheduler block must contain a whole number of kernel blocks.")
    ratio = spec.block_size // kernel_block_size
    page_bytes = spec.page_size_bytes
    if page_bytes % ratio or raw_tensor.numel() % page_bytes:
        raise ValueError("MXFP raw allocation and physical pitch must contain whole pages.")
    return mxfp_paged_cache_views(
        raw_tensor,
        raw_tensor.numel() // page_bytes * ratio,
        spec.num_kv_heads,
        spec.head_size,
        spec.head_size_v,
        kernel_block_size,
        page_stride_bytes=page_bytes // ratio,
        force_mxfp8=force_mxfp8,
    )


def scatter_mxfp_pa_nz_kv_cache(
    quant_key: torch.Tensor,
    quant_value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Scatter quantized K/V into the packet-packed paged caches (QFA PA_NZ).

    ``key_cache``/``value_cache`` are the 5-D PA_NZ strided views built by
    :func:`mxfp_paged_cache_views`: ``(kernel_blocks, num_head, head_size//32,
    block_size, 32)`` with dim0 stride equal to the packet size. The
    operator's tiling reads that dim0 stride as the block stride
    (ScatterPaKvCache scenario 1), so it writes each kernel block's K/V into
    the right packet section.

    Scenario 1 of the ScatterPaKvCache contract::

        key/value   [batch * seq_len, num_head, head_size]
        key/valueCache
                    [num_blocks, num_head, head_size // last_dim, block_size, last_dim]
        slotMapping [batch * seq_len]
        cacheMode   "PA_NZ"
        last_dim = 32 / sizeof(dtype)     -> 32 for any 1-byte dtype
        (head_size * sizeof(dtype)) % 32 == 0

    A scheduler slot maps to a kernel block by ``slot // kernel_block_size``
    (a hybrid scheduler block of 4096 tokens spans exactly 8 kernel blocks,
    so the division lands on the right kernel-block row). Both sides go
    through int8 views: the operator accepts FLOAT8_E4M3FN only on
    950PR/950DT, while INT8 is accepted everywhere and writes identical
    bytes. Negative slots (PAD_SLOT_ID) are skipped by the operator itself,
    keeping the shapes static for graph capture.
    """
    if slot_mapping.numel() == 0:
        return

    def _as_bytes(t: torch.Tensor) -> torch.Tensor:
        # Bitcast for scatter only: FP8 values are not requantized to INT8.
        # Same-itemsize dtype views are legal on strided tensors.
        return t if t.dtype == torch.int8 else t.view(torch.int8)

    torch_npu.npu_scatter_pa_kv_cache(
        key=_as_bytes(quant_key),
        value=_as_bytes(quant_value),
        key_cache=_as_bytes(key_cache),
        value_cache=_as_bytes(value_cache),
        slot_mapping=slot_mapping,
        cache_mode="PA_NZ",
    )


def fill_mxfp_v_scale_cache(value_scale: torch.Tensor, value_scale_cache: torch.Tensor) -> None:
    """Broadcast V's static per-channel E8M0 scale over its whole paged cache.

    ``value_scale`` is the checkpoint's flat ``(num_kv_heads * head_dim,)``
    E8M0 byte vector, ``value_scale_cache`` the PA_NZ 6-D cache
    ``[num_blocks, num_kv_heads, head_dim // 16, block_size // 64, 16, 2]``.
    Reshaping the source to ``(num_kv_heads, head_dim // 16, 1, 16, 1)`` lines
    its channel axis up with the cache's fragment split and lets the block,
    token-group and even/odd axes broadcast. Head count and V head dim are
    read from the cache so a model whose V head dim differs from Q/K's stays
    correct. Fill the whole cache at allocation, then refill only newly
    assigned physical pages before attention. Hybrid Mamba groups can
    overwrite these bytes while they own a page; static checkpoint scales
    do not imply a permanent value in shared backing storage.
    """
    num_kv_heads = value_scale_cache.shape[1]
    v_dim_frags = value_scale_cache.shape[2]
    v_dim_frag_size = value_scale_cache.shape[4]
    value_scale_cache.copy_(value_scale.view(num_kv_heads, v_dim_frags, 1, v_dim_frag_size, 1))


def scatter_mxfp_k_scale_cache(
    key_scale: torch.Tensor,
    key_scale_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Scatter per-token K scales into the paged K-scale cache.

    ``key_scale`` shape: ``[num_tokens, num_kv_heads, head_dim // 64, 2]``
    (any 1-byte dtype; callers pass a uint8 view of the E8M0 scale).
    ``key_scale_cache`` shape (PA_NZ): ``[num_blocks, num_kv_heads,
    block_size // 16, head_dim // 64, 16, 2]``.

    The writer reads this cache group's raw ``slot_mapping`` and decomposes
    addresses in-kernel. Capture safe: no host-device sync or index tensors.

    Padded rows are clamped to slot 0 in-kernel and written there: slot 0
    belongs to block 0, the null block BlockPool never hands to a request, so
    only dummy padding requests (whose output is discarded) read it back.
    """
    if slot_mapping.numel() == 0:
        return

    # NPU IndexPut can copy back this strided view, overwriting asynchronous
    # KV transfers to other requests' cache pages. Write only addressed bytes.
    from vllm_ascend.ops.triton.mxfp_k_scale import scatter_k_scales

    scatter_k_scales(key_scale, key_scale_cache, slot_mapping)


class AscendC8MXFPAttentionBackend(AscendAttentionBackend):
    """Backend for C8-MXFP KV cache layers (QFA dual-operator interface).

    C8-MXFP QFA requires 512-token pages (the D=256 requirement doc allows
    512/1024). This must not be advertised by the generic backend because
    hybrid BF16 models (e.g. Qwen3.5/3.6 linear-attention mixes) use its
    128-token logical block layout when reshaping their KV cache.
    """

    @staticmethod
    def get_impl_cls() -> type["AscendC8MXFPAttentionBackendImpl"]:
        if enable_pcp() or enable_dcp():
            raise NotImplementedError("C8_MXFP attention does not support PCP/DCP yet.")
        return AscendC8MXFPAttentionBackendImpl

    @staticmethod
    def get_builder_cls() -> type["AscendC8MXFPMetadataBuilder"]:
        if enable_pcp() or enable_dcp():
            raise NotImplementedError("C8_MXFP attention does not support PCP/DCP yet.")
        return AscendC8MXFPMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int]:
        # Keep 512 first as preferred default; 256 allows C4+C8 HMA (Full=512, SWA=256)
        # to retain 512-token prefix-cache hit granularity.
        return [512, 256]


class AscendC8MXFPMetadataBuilder(AscendAttentionMetadataBuilder):
    """Metadata builder for the C8-MXFP (QFA) backend.

    The generic Ascend builder sizes its block-table width with the
    128-token generic block; this backend uses 512-token kernel blocks.

    Cudagraph support (final form, no .out wrapper variant needed):
    - PIECEWISE: QFA executes outside the compiled region as a plain call.
    - FULL / FULL_DECODE_ONLY: npugraph_ex captures the allocating QFA
      wrapper plus the in-graph metadata op natively (golden-test
      GRAPH_PATH=7 methodology). Replay correctness relies on the model
      runner's persistent length buffers (query_start_loc_gpu /
      seq_lens_gpu), which the impl derives QFA's cu_seqlens/seqused from
      through captured device-side ops, so every replay re-reads the
      current step's lengths.
    """

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec,
    ) -> AttentionCGSupport:
        mode = vllm_config.compilation_config.cudagraph_mode
        if mode.has_piecewise_cudagraphs() and not mode.has_full_cudagraphs():
            # PIECEWISE: QFA runs outside the compiled region as a plain
            # call (validated on-device). UNIFORM_BATCH is the support
            # level the other piecewise-capable Ascend backends report
            # (e.g. mla_v1); AttentionCGSupport has no PARTIAL member.
            return AttentionCGSupport.UNIFORM_BATCH
        # FULL (incl. FULL_DECODE_ONLY): npugraph_ex captures the
        # allocating QFA wrapper natively (golden-test GRAPH_PATH=7).
        # Spec decode (MTP) included: the draft graph is a plain
        # torch.npu.graph ACLGraphWrapper capture whose metadata goes
        # through the same builder.build() (field passthrough) and whose
        # per-step lengths live in the proposer's persistent buffers,
        # refreshed in place before each draft replay -- the same
        # stable-address contract as the main-model graphs. During draft
        # capture _EXTRA_CTX.capturing is set by the ACLGraphWrapper
        # (shared forward-context object), so the QFA metadata op is
        # still executed inline inside the captured region.
        return AttentionCGSupport.ALWAYS


QFA_QUANT_MODE_MXFP8 = 1
QFA_MASK_MODE_NO_MASK = 0
QFA_MASK_MODE_CAUSAL = 3
QFA_MASK_MODE_SLIDING_WINDOW = 4
QFA_LAYOUT_TND = "TND"
QFA_LAYOUT_N2TGD = "N2TGD"
QFA_LAYOUT_PA_NZ = "PA_NZ"
# MXFP8 takes the q scale in one of two layouts, and the choice selects the
# kernel: TND (Q_T, Q_N, D/64, 2) compiles the prefill template, N2TGD
# (KV_N, Q_T, G, D/64, 2) the decode one, which merges the S1 and G axes.
# The operator doc puts the boundary at G*Q_S, recommending N2TGD at or below
# this value. Both layouts hold the same scales, so the split is a performance
# choice, not a correctness one.
QFA_QSCALE_N2TGD_MAX_G_TIMES_QS = 80


def _build_qfa_cu_seqlens(cumulative_seq_lengths: list[int], device: torch.device) -> torch.Tensor:
    """Build QFA ``cu_seqlens``: int32 (B+1,) with a leading 0.

    FIA-style ``actual_seq_lengths`` are B cumulative entries; QFA expects the
    cumulative sums prefixed with 0 so batch i spans
    ``[cu_seqlens[i], cu_seqlens[i + 1])`` (QFA requirement doc, sequence
    length conversion rules).
    """
    return torch.tensor([0, *cumulative_seq_lengths], dtype=torch.int32, device=device)


class AscendC8MXFPAttentionBackendImpl(AscendAttentionBackendImpl):
    """MXFP8 KV cache backend computed by the QFA dual-operator interface.

    forward() quantizes Q/K dynamically (``npu_dynamic_mx_quant``, FP8 E4M3 +
    E8M0 scales) and V statically (the checkpoint's per-channel E8M0 scale),
    scatters the quantized K/V plus their scale caches into the paged cache,
    and calls the QFA metadata + main operators directly on the paged cache.

    Layout: PA_NZ, packet-packed. One ``[K | K_scale | V | V_scale]``
    packet per 512-token kernel block; the four caches are strided views
    over the packets (K/V in the NZ 5-D shape
    ``(kernel_blocks, num_kv_heads, head_dim//32, block_size, 32)``,
    scales in the PA_NZ 6-D shapes), built once at allocation. The scatter
    writes through the views and QFA reads them directly.

    One QFA call per step for the whole batch (decode and prefill alike); a
    step whose every query is one row long drops the mask (NO_MASK), which is
    equivalent there and picks a cheaper kernel.

    Graph capture: handled natively by npugraph_ex (golden-test GRAPH_PATH=7).
    Replay safety relies on every per-step input being a stable-address
    tensor refreshed outside Python: block_table / slot_mapping come from the
    runner's persistent buffers, and cu_seqlens_q / seqused_kv are derived
    in-graph from the runner's persistent query_start_loc / seq_lens buffers.
    Speculative decoding (MTP) uses the same derivation chain.

    NOTE: the QFA wrapper's signature (verified on-device, CANN 9.2.0)
    differs from the requirement doc's torch_npu example: positional
    q_descale/k_descale/v_descale/quant_mode, p_scale instead of
    quant_scale_p, an extra layout_q_descale, and no pa_block_size. The
    metadata op takes no v_descale (removed from the delivered signature).
    """

    # Installed via ``layer.impl.__class__`` assignment, which does not call
    # this subclass's constructor. Class-level defaults are therefore
    # required for objects that predate the class swap.
    enable_hamming_sparse: bool = False
    mx_scale_alg: int = 0
    full_mx_recipe: bool = False
    qfa_p_scale: torch.Tensor | None = None
    c8_qk_rotation: str = "none"
    enable_kv_center: bool = False
    enable_mxfp4_kv: bool = False
    qk_hadamard: torch.Tensor | None = None
    qk_hadamard_bf16: torch.Tensor | None = None
    _neg1_slots_buf: torch.Tensor | None = None

    def _qfa_sink_key(self, layer):
        sink_key = getattr(layer, "sink_key", None)
        if sink_key is None:
            return None
        if getattr(self, "enable_mxfp4_kv", False):
            # Normalized symmetric Hadamard satisfies (qR).((s-c)R) == q.(s-c),
            # so raw unrotated BF16 query pairs directly with centered sink_key.
            if self.enable_kv_center and getattr(layer, "_c8_centered_sink_key", None) is not None:
                return layer._c8_centered_sink_key
            return sink_key
        if self.c8_qk_rotation == "hadamard":
            return layer._c8_rotated_sink_key
        if self.enable_kv_center:
            return layer._c8_centered_sink_key
        return sink_key

    def _qfa_step_cache(self, attn_metadata: AscendMetadata) -> dict:
        cache = getattr(attn_metadata, "qfa_shared_metadata_cache", None)
        if cache is not None:
            return cache
        cache = getattr(attn_metadata, "qfa_metadata_cache", None)
        if cache is None:
            cache = {}
            attn_metadata.qfa_metadata_cache = cache
        return cache

    def _qfa_step_lengths(self, attn_metadata: AscendMetadata, num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return this step's (cu_seqlens_q, seqused_kv), derived once.

        Derived in-graph by the first full-attention layer; every other layer
        consumes the recorded tensors, and each replay re-executes that one
        derivation against the refreshed buffers.
        """
        cache = self._qfa_step_cache(attn_metadata)
        lengths = cache.get("lengths")
        if lengths is None:
            # Clamp sanitizes the tail: unused query_start_loc slots carry -1
            # (FIA padding convention) and may hold stale entries from larger
            # earlier steps; cummax restores monotonicity, turning the tail
            # into zero-length requests. seq_lens clamp(min=1) matches the
            # dummy-request convention (block 0, one token).
            lengths = (
                _sink_mod.cummax_clamp_1d_triton(attn_metadata.query_start_loc_gpu, num_tokens),
                attn_metadata.seq_lens_gpu.clamp(min=1),
            )
            cache["lengths"] = lengths
        return lengths

    def _get_qfa_metadata(
        self,
        attn_metadata: AscendMetadata,
        *,
        cu_seqlens_q: torch.Tensor,
        seqused_kv: torch.Tensor,
        max_seqlen_q: int,
        mask_mode: int,
        layout_q_descale: str,
    ):
        """Return the QFA metadata plan (AICPU op output), derived once a step.

        The plan's inputs are all non-layer-specific (head counts, lengths,
        mask mode, window, layouts), so layers with the same configuration
        share a plan for each step. Sharing is safe under graph capture for the same reason as
        _qfa_step_lengths: the deriving call runs inside the captured region,
        ahead of every QFA call that reads its output, and the main operator
        treats ``metadata`` as a read-only input.
        """
        cache = self._qfa_step_cache(attn_metadata)
        win_left = self.sliding_window - 1 if self.sliding_window is not None else -1
        win_right = 0 if self.sliding_window is not None else -1
        plan_key = (
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            max_seqlen_q,
            mask_mode,
            win_left,
            win_right,
            layout_q_descale,
        )
        metadata = cache.get(plan_key)
        if metadata is None:
            # TND + PA: pass cu_seqlens_q only; the KV side is addressed via
            # block_table + seqused_kv. batch_size must NOT be passed with a
            # TND layout_q (the checker rejects it).
            from cann_ops_transformer.ops import quant_flash_attn_metadata

            metadata = quant_flash_attn_metadata(
                self.num_heads,
                self.num_kv_heads,
                self.head_size,
                QFA_QUANT_MODE_MXFP8,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=None,
                seqused_q=None,
                seqused_kv=seqused_kv,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=-1,
                mask_mode=mask_mode,
                win_left=win_left,
                win_right=win_right,
                layout_q=QFA_LAYOUT_TND,
                layout_q_descale=layout_q_descale,
                layout_kv=QFA_LAYOUT_PA_NZ,
                layout_out=QFA_LAYOUT_TND,
            )
            cache[plan_key] = metadata
        return metadata

    def _qfa_int8_mask(self, attn_metadata: AscendMetadata) -> torch.Tensor | None:
        """QFA's attn_mask is INT8/UINT8/bool; the shared builder already
        hands out an int8 causal mask, so only convert other sources."""
        if attn_metadata.attn_mask is None:
            return None
        if attn_metadata.attn_mask.dtype == torch.int8:
            return attn_metadata.attn_mask
        return attn_metadata.attn_mask.to(torch.int8)

    def _qfa_query_scale_for_layout(self, query_scale: torch.Tensor, max_seqlen_q: int) -> tuple[torch.Tensor, str]:
        """Return the q scale in the layout that selects the right QFA kernel.

        TND ``(Q_T, Q_N, D/64, 2)`` compiles the prefill template; N2TGD
        ``(KV_N, Q_T, G, D/64, 2)`` the decode one (the query-head axis
        split into ``(KV_N, G)``, KV-head half hoisted in front of the token
        axis; query heads are GQA-contiguous, so the split is a reshape and
        a permute). The split is a throughput choice -- both layouts carry
        identical scales -- following the operator doc's G*Q_S boundary.

        The decision reads the query shape, not the scheduler state, so MTP
        verify steps take the decode layout too.
        """
        # Head counts that do not split into whole kv-head groups (possible
        # on MTP draft layers) cannot be reshaped; keep TND instead.
        if self.num_kv_heads == 0 or query_scale.shape[1] % self.num_kv_heads != 0:
            return query_scale, QFA_LAYOUT_TND
        group_size = query_scale.shape[1] // self.num_kv_heads
        if group_size * max_seqlen_q > QFA_QSCALE_N2TGD_MAX_G_TIMES_QS:
            return query_scale, QFA_LAYOUT_TND
        # Permute through a uint8 byte view: float8 transpose/contiguous fall
        # back to AICPU. _run_qfa bitcasts back to E8M0 at the call boundary.
        scale_bytes = query_scale.view(torch.uint8)
        num_tokens = scale_bytes.shape[0]
        if self.num_kv_heads == 1:
            return scale_bytes.reshape(1, num_tokens, group_size, *scale_bytes.shape[2:]), QFA_LAYOUT_N2TGD
        n2tgd = (
            scale_bytes.view(num_tokens, self.num_kv_heads, group_size, *scale_bytes.shape[2:])
            .permute(1, 0, 2, 3, 4)
            .contiguous()
        )
        return n2tgd, QFA_LAYOUT_N2TGD

    def _run_qfa(
        self,
        quant_query: torch.Tensor,
        query_scale: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        *,
        cu_seqlens_q: torch.Tensor,
        seqused_kv: torch.Tensor,
        qfa_metadata,
        max_seqlen_q: int,
        mask_mode: int,
        layout_q_descale: str,
        num_tokens: int,
        output: torch.Tensor,
        sink_query: torch.Tensor | None = None,
        sink_key: torch.Tensor | None = None,
    ) -> torch.Tensor:
        key, value, key_scale, value_scale = kv_cache
        # The K/V caches are already the packet-packed PA_NZ 5-D strided
        # views (dim0 = kernel block, dim0 stride = packet size; built once
        # at allocation). The scale caches are uint8 strided views
        # (index_put_ on float8 falls back to AICPU); QFA's checker wants
        # E8M0, so bitcast at the call boundary (1:1 byte reinterpretation
        # with the torch dtype -- torch_npu.float8_e8m0fnu is an integer ID
        # here, not a dtype; same-itemsize views keep strides).
        key_scale = key_scale.view(torch.float8_e8m0fnu)
        value_scale = value_scale.view(torch.float8_e8m0fnu)
        query_scale = query_scale.view(torch.float8_e8m0fnu)
        from cann_ops_transformer.ops import quant_flash_attn

        # cann_ops_transformer delivery signature (verified on-device): the
        # allocating wrapper is capture-safe under npugraph_ex (ops-transformer
        # golden tests capture exactly this call, GRAPH_PATH=7).
        result = quant_flash_attn(
            quant_query,
            key,
            value,
            query_scale,
            key_scale,
            value_scale,
            QFA_QUANT_MODE_MXFP8,
            block_table=attn_metadata.block_tables,
            p_scale=self.qfa_p_scale,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=None,
            seqused_q=None,
            seqused_kv=seqused_kv,
            sinks=None,
            # The doc forbids attn_mask under NO_MASK and requires it under
            # CAUSAL, so the two travel together.
            attn_mask=(None if mask_mode == QFA_MASK_MODE_NO_MASK else self._qfa_int8_mask(attn_metadata)),
            metadata=qfa_metadata,
            softmax_scale=self.scale,
            mask_mode=mask_mode,
            win_left=self.sliding_window - 1 if self.sliding_window is not None else -1,
            win_right=0 if self.sliding_window is not None else -1,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=-1,
            layout_q=QFA_LAYOUT_TND,
            layout_q_descale=layout_q_descale,
            layout_kv=QFA_LAYOUT_PA_NZ,
            layout_out=QFA_LAYOUT_TND,
            return_softmax_lse=sink_key is not None,
        )
        # return_softmax_lse=False yields an empty LSE tensor in the
        # cann_ops flavor; tolerate both tuple and single-tensor returns.
        attn_output = result[0] if isinstance(result, tuple) else result
        attn_output = attn_output.view(num_tokens, self.num_heads, self.head_size)
        owner = self
        if self.kv_sharing_target_layer_name is not None:
            owner = self.vllm_config.compilation_config.static_forward_context[self.kv_sharing_target_layer_name].impl
        v_output_scale = getattr(owner, "qfa_v_output_scale", None)
        if sink_key is not None or v_output_scale is not None:
            from vllm_ascend.ops.triton.sink import qfa_sink_apply_triton

            # Both Full and SWA MX paths use unquantized rotated BF16 Q for sink.
            # QFA LSE is head-major [H, T].
            qfa_sink_apply_triton(
                sink_query,
                None,
                attn_output,
                result[1] if sink_key is not None else None,
                sink_key,
                self.scale,
                num_tokens,
                self.num_heads,
                self.num_kv_heads,
                self.head_size,
                output,
                v_output_scale=v_output_scale,
            )
        else:
            output[:num_tokens] = attn_output
        return output

    def _forward_mxfp8_attention(
        self,
        quant_query: torch.Tensor,
        query_scale: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
        sink_query: torch.Tensor | None = None,
        sink_key: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One QFA call per step for the whole batch (decode + prefill alike).

        The causal mask covers decode rows as well, so the per-subset split of
        the FIA-based design is unnecessary. PrefillNoCache is included:
        reshape_and_cache has already written this step's K/V into the paged
        cache before attention runs.

        Graph capture (npugraph_ex, GRAPH_PATH=7): cu_seqlens_q / seqused_kv
        are derived on device from the runner's persistent buffers, so every
        replay re-executes the derivation and sees the current step's lengths.
        """
        if not attn_metadata.causal:
            raise NotImplementedError("C8_MXFP attention does not support non-causal attention yet.")

        # T as QFA sees it: the query rows actually fed to the operator
        # (forward slices query[:num_actual_tokens] before quantizing), so
        # the TND constraint cu_seqlens_q[-1] == T, the view/output row
        # counts and the sanitize clamp bound below all share one source.
        # At graph capture this is the bucket size; eagerly it is the real
        # token count -- both stay clean where actual_seq_lengths_q[-1]
        # may carry stale tail entries (padded batches).
        num_tokens = quant_query.shape[0]
        if num_tokens <= 0:
            return output

        qsl_gpu = attn_metadata.query_start_loc_gpu
        seq_lens_gpu = attn_metadata.seq_lens_gpu
        if qsl_gpu is None or seq_lens_gpu is None:
            raise RuntimeError(
                "C8_MXFP attention requires the GPU-side length sources "
                "(query_start_loc_gpu / seq_lens_gpu) on AscendMetadata."
            )
        cu_seqlens_q, seqused_kv = self._qfa_step_lengths(attn_metadata, num_tokens)
        # The longest single query in the batch -- NOT the batch token total.
        # The metadata op seeds querySeqSize with this attr and only ever
        # raises it, so an inflated value is never walked back.
        max_seqlen_q = attn_metadata.max_query_len or num_tokens

        # Drop the mask entirely when every request contributes a single query
        # row. hasAttenMask is one of the tiling-key axes, so NO_MASK selects
        # a kernel template that never reads the mask; at Q_S == 1 that is
        # exactly equivalent to CAUSAL (the KV range is bounded by seqused_kv).
        # MTP verify steps (Q_S = 1 + num_spec) keep CAUSAL.
        mask_mode = QFA_MASK_MODE_NO_MASK if max_seqlen_q == 1 else QFA_MASK_MODE_CAUSAL
        if self.sliding_window is not None:
            mask_mode = QFA_MASK_MODE_SLIDING_WINDOW

        # Both operators have to agree on the q scale layout: it is what
        # picks the kernel, and the metadata plan is computed for that kernel.
        query_scale, layout_q_descale = self._qfa_query_scale_for_layout(query_scale, max_seqlen_q)

        qfa_metadata = self._get_qfa_metadata(
            attn_metadata,
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=seqused_kv,
            max_seqlen_q=max_seqlen_q,
            mask_mode=mask_mode,
            layout_q_descale=layout_q_descale,
        )
        return self._run_qfa(
            quant_query,
            query_scale,
            kv_cache,
            attn_metadata,
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=seqused_kv,
            qfa_metadata=qfa_metadata,
            max_seqlen_q=max_seqlen_q,
            mask_mode=mask_mode,
            layout_q_descale=layout_q_descale,
            num_tokens=num_tokens,
            output=output,
            sink_query=sink_query,
            sink_key=sink_key,
        )

    # KV cache writes happen in reshape_and_cache(), invoked from forward()
    # when key/value are present. This hook is only reached when attention is
    # split from cache update (forward_includes_kv_cache_update=False);
    # AscendAttentionBackend keeps it True, so normal inference never calls
    # this.
    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: list[torch.Tensor],
        slot_mapping: torch.Tensor,
    ) -> None:
        raise NotImplementedError("C8_MXFP KV cache update is only supported via reshape_and_cache in forward().")

    def reshape_and_cache(  # type: ignore[override]
        self,
        quant_key: torch.Tensor,
        quant_value: torch.Tensor,
        key_scale: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
    ) -> None:
        num_actual_tokens = quant_key.shape[0]
        slot_mapping = attn_metadata.slot_mapping[:num_actual_tokens]
        key_cache, value_cache = kv_cache[0], kv_cache[1]
        # Scatter the K/V payloads through the strided packet views; the
        # operator's tiling consumes the dim0 stride as the block stride.
        scatter_mxfp_pa_nz_kv_cache(
            quant_key,
            quant_value,
            key_cache,
            value_cache,
            slot_mapping,
        )

        # Only K's scale is per-token-group; the runner fills static V scales
        # at setup and restores them when a physical page is reassigned to C8.
        scatter_mxfp_k_scale_cache(
            # Byte view: index_put_ on float8 falls back to AICPU.
            key_scale.view(torch.uint8) if key_scale.dtype != torch.uint8 else key_scale,
            kv_cache[2],
            slot_mapping,
        )
        notify_kv_cache_written()


    def _forward_mxfp4(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if not attn_metadata.causal:
            raise NotImplementedError("MXFP4 KV attention does not support non-causal attention yet.")
        num_tokens = attn_metadata.num_actual_tokens
        if num_tokens <= 0:
            return output

        q_act = query[:num_tokens].reshape(num_tokens, self.num_heads, self.head_size).contiguous()
        sink_key = self._qfa_sink_key(layer)
        if sink_key is not None and os.environ.get("C8_DISABLE_SINK") == "1":
            sink_key = None
        record_attention_compute_start()

        is_kv_owner = key is not None and value is not None and self.kv_sharing_target_layer_name is None
        if is_kv_owner:
            k_act = key[:num_tokens].reshape(num_tokens, self.num_kv_heads, self.head_size).contiguous()
            v_act = value[:num_tokens].reshape(num_tokens, self.num_kv_heads, getattr(self, "head_size_v", self.head_size)).contiguous()
            slots = attn_metadata.slot_mapping[:num_tokens]
            k_smooth = getattr(layer, "_mxfp4_k_smooth", None)
        else:
            # Zero-alloc dummy K/V view from q_act; -1 slots skip all KV cache writes in kernel.
            kv_elems = num_tokens * self.num_kv_heads * self.head_size
            k_act = q_act.view(-1)[:kv_elems].view(num_tokens, self.num_kv_heads, self.head_size)
            v_act = k_act
            if self._neg1_slots_buf is None or self._neg1_slots_buf.numel() < num_tokens:
                cap = max(num_tokens, 32768)
                self._neg1_slots_buf = torch.full((cap,), -1, dtype=torch.int64, device=q_act.device)
            slots = self._neg1_slots_buf[:num_tokens]
            k_smooth = None

        cu_seqlens_q, seqused_kv = self._qfa_step_lengths(attn_metadata, num_tokens)
        max_seqlen_q = attn_metadata.max_query_len or num_tokens
        mask_mode = QFA_MASK_MODE_NO_MASK if max_seqlen_q == 1 else QFA_MASK_MODE_CAUSAL
        if self.sliding_window is not None:
            mask_mode = QFA_MASK_MODE_SLIDING_WINDOW

        use_n2tgd = (
            self.num_kv_heads > 1
            and self.num_heads % self.num_kv_heads == 0
            and (self.num_heads // self.num_kv_heads) * max_seqlen_q <= QFA_QSCALE_N2TGD_MAX_G_TIMES_QS
        )
        layout_q_descale = QFA_LAYOUT_N2TGD if use_n2tgd else QFA_LAYOUT_TND

        from vllm_ascend.ops import mxfp4_ops

        k_cache, v_cache, key_scale_cache, value_scale_cache = kv_cache
        k_cache_u8 = k_cache.view(torch.uint8)
        v_cache_u8 = v_cache.view(torch.uint8)
        ks_cache_u8 = key_scale_cache.view(torch.uint8)
        vs_cache_u8 = value_scale_cache.view(torch.uint8)

        owner_layer = layer
        owner_impl = self
        if self.kv_sharing_target_layer_name is not None:
            owner_layer = self.vllm_config.compilation_config.static_forward_context[
                self.kv_sharing_target_layer_name
            ]
            owner_impl = owner_layer.impl
        v_inv_scale = getattr(owner_layer, "_mxfp4_v_inv_scale", layer._mxfp4_v_inv_scale)

        qp, qs, qrp, qrs = mxfp4_ops.qkv_rotate_quant_cache(
            q_act,
            k_act,
            v_act,
            layer._mxfp4_rot_bf16,
            v_inv_scale,
            slots,
            k_cache_u8,
            v_cache_u8,
            ks_cache_u8,
            vs_cache_u8,
            v_rotation_t=None,
            k_smooth=k_smooth,
            n2tgd=use_n2tgd,
            cache_layout=mxfp4_ops.CACHE_LAYOUT_PA_NZ,
            page_tokens=k_cache_u8.shape[3],
            num_pages=k_cache_u8.shape[0],
            page_stride_bytes=k_cache_u8.stride(0),
            write_v_scale=False,
            k_scale_search=True,
            dual_residual_q=True,
        )
        if is_kv_owner:
            notify_kv_cache_written()

        qs_view = qs.view(*qs.shape[:-1], qs.shape[-1] // 2, 2)
        qrs_view = qrs.view(*qrs.shape[:-1], qrs.shape[-1] // 2, 2)
        win_left = self.sliding_window - 1 if self.sliding_window is not None else -1
        win_right = 0 if self.sliding_window is not None else -1

        result = mxfp4_ops.mxfp4_flash_attn(
            qp,
            k_cache_u8,
            v_cache_u8,
            qs_view,
            ks_cache_u8,
            vs_cache_u8,
            block_table=attn_metadata.block_tables,
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=seqused_kv,
            sinks=None,
            metadata=None,
            q_residual=qrp,
            q_residual_descale=qrs_view,
            quant_mode=5,
            softmax_scale=self.scale,
            mask_mode=mask_mode,
            win_left=win_left,
            win_right=win_right,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=-1,
            layout_q=QFA_LAYOUT_TND,
            layout_q_descale=layout_q_descale,
            layout_kv=QFA_LAYOUT_PA_NZ,
            layout_out=QFA_LAYOUT_TND,
            return_softmax_lse=(sink_key is not None),
            p_scale_mode=0,
        )
        attn_output = result[0] if isinstance(result, tuple) else result
        attn_output = attn_output.view(num_tokens, self.num_heads, self.head_size)
        v_output_scale = getattr(owner_impl, "qfa_v_output_scale", None)
        if sink_key is not None or v_output_scale is not None:
            from vllm_ascend.ops.triton.sink import qfa_sink_apply_triton

            qfa_sink_apply_triton(
                q_act if sink_key is not None else None,
                None,
                attn_output,
                result[1] if sink_key is not None else None,
                sink_key,
                self.scale,
                num_tokens,
                self.num_heads,
                self.num_kv_heads,
                self.head_size,
                output,
                v_output_scale=v_output_scale,
            )
        else:
            output[:num_tokens] = attn_output
        return output

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor],
        attn_metadata: AscendMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for AscendC8MXFPAttentionBackendImpl"
            )
        if attn_metadata is None:
            return output.fill_(0)
        if getattr(self, "enable_hamming_sparse", False):
            raise NotImplementedError("C8_MXFP attention does not support hamming sparse KV compression yet.")
        kv_transfer_config = self.vllm_config.kv_transfer_config
        if kv_transfer_config is not None and not (
            uses_mooncake_connector(kv_transfer_config) or uses_kv_pool_connector(kv_transfer_config)
        ):
            # Connectors that move only the K/V pair would silently drop the
            # scale caches. The KV-pool store connector is allowed as well: it
            # registers the whole (k, v, k_scale, v_scale) entry of every layer
            # as block descriptors (pool_worker._as_cache_tuple).
            raise NotImplementedError(
                "C8_MXFP v1 PD disaggregation (kv_transfer) is only supported with "
                "MooncakeConnectorV1 or a store-only AscendStoreConnector KV pool, "
                "whose block-level transfer registers and moves every per-layer cache "
                "tensor (FP8 K/V plus both E8M0 scale caches) as raw blocks."
            )
        if kv_cache is None or len(kv_cache) < 4:
            raise RuntimeError(
                "C8_MXFP attention requires a (k, v, k_scale, v_scale) KV cache "
                f"tuple, got: {type(kv_cache)} with length "
                f"{len(kv_cache) if kv_cache is not None else 0}."
            )

        if getattr(self, "enable_mxfp4_kv", False):
            return self._forward_mxfp4(layer, query, key, value, kv_cache, attn_metadata, output)

        if self.enable_kv_center and key is not None and self.kv_sharing_target_layer_name is None:
            num_actual_tokens = attn_metadata.num_actual_tokens
            if num_actual_tokens:
                key = (
                    key[:num_actual_tokens].reshape(num_actual_tokens, self.num_kv_heads, self.head_size)
                    - layer._c8_k_center
                )
            else:
                key = key[:0].reshape(0, self.num_kv_heads, self.head_size)

        _fused_qk_buf = None
        _fused_q_rows = 0
        if self.c8_qk_rotation == "hadamard":
            assert self.qk_hadamard is not None
            num_actual_tokens = attn_metadata.num_actual_tokens
            # The model has already applied QK norm/RoPE. Rotate only actual
            # tokens via exact +/-1 FP32 Cube matmul followed by * inv_sqrt_128
            # to match the FP32 butterfly bit-for-bit; cache owners rotate K
            # once, sharing consumers rotate only Q.
            if num_actual_tokens:
                if (
                    self.head_size == 128
                    and query.dtype == torch.bfloat16
                    and self.qk_hadamard_bf16 is not None
                    and _c8_hadamard128_qk_kernel is not None
                ):
                    q_in = query[:num_actual_tokens].reshape(num_actual_tokens, self.num_heads, 128)
                    if not q_in.is_contiguous():
                        q_in = q_in.contiguous()
                    q_rows = num_actual_tokens * self.num_heads
                    bm = 64 if num_actual_tokens <= 1536 else 128
                    qb = (q_rows + bm - 1) // bm
                    if key is not None and self.kv_sharing_target_layer_name is None and key.dtype == torch.bfloat16:
                        k_in = key[:num_actual_tokens].reshape(num_actual_tokens, self.num_kv_heads, 128)
                        if not k_in.is_contiguous():
                            k_in = k_in.contiguous()
                        k_rows = num_actual_tokens * self.num_kv_heads
                        kb = (k_rows + bm - 1) // bm
                        qk_out = torch.empty((q_rows + k_rows, 128), dtype=torch.bfloat16, device=q_in.device)
                        q_out = qk_out[:q_rows].view(num_actual_tokens, self.num_heads, 128)
                        k_out = qk_out[q_rows:].view(num_actual_tokens, self.num_kv_heads, 128)
                        _c8_hadamard128_qk_kernel[(qb + kb,)](
                            q_in,
                            q_out,
                            k_in,
                            k_out,
                            self.qk_hadamard_bf16,
                            q_rows,
                            k_rows,
                            qb,
                            0.08838834764831845,
                            BLOCK_M=bm,
                            ROTATE_K=True,
                        )
                        query = q_out
                        key = k_out
                        if value is not None:
                            _fused_qk_buf = qk_out
                            _fused_q_rows = q_rows
                    else:
                        q_out = torch.empty_like(q_in)
                        _c8_hadamard128_qk_kernel[(qb,)](
                            q_in,
                            q_out,
                            q_in,
                            q_out,
                            self.qk_hadamard_bf16,
                            q_rows,
                            0,
                            qb,
                            0.08838834764831845,
                            BLOCK_M=bm,
                            ROTATE_K=False,
                        )
                        query = q_out
                else:
                    query = (
                        (
                            query[:num_actual_tokens].reshape(num_actual_tokens, self.num_heads, self.head_size).float()
                            @ self.qk_hadamard
                        )
                        * 0.08838834764831845
                    ).to(query.dtype)
                    if key is not None and self.kv_sharing_target_layer_name is None:
                        key = (
                            (
                                key[:num_actual_tokens]
                                .reshape(num_actual_tokens, self.num_kv_heads, self.head_size)
                                .float()
                                @ self.qk_hadamard
                            )
                            * 0.08838834764831845
                        ).to(key.dtype)
            else:
                query = query[:0].reshape(0, self.num_heads, self.head_size)
                if key is not None and self.kv_sharing_target_layer_name is None:
                    key = key[:0].reshape(0, self.num_kv_heads, self.head_size)

        # IQuest-Q1 learned-key sink: an always-visible KV entry with a zero
        # value, so it only rescales the softmax denominator. QFA owns the
        # cache read, so request its LSE and fold the correction in _run_qfa
        # (same formula as the FIA path in vllm_ascend.models.iquest_q1.
        # attention). The fused correction uses the raw BF16 query and
        # computes sink_logit = scale * (q . sink_k[kv head]) in FP32.
        # C8_DISABLE_SINK=1 skips the correction (A/B diagnostic for the QFA
        # LSE convention).
        sink_key = self._qfa_sink_key(layer)
        if sink_key is not None and os.environ.get("C8_DISABLE_SINK") == "1":
            sink_key = None
        record_attention_compute_start()

        if _fused_qk_buf is not None:
            _n_act = attn_metadata.num_actual_tokens
            _qk_mxfp8, _qk_scale = torch_npu.npu_dynamic_mx_quant(
                _fused_qk_buf,
                dst_type=torch.float8_e4m3fn,
                scale_alg=self.mx_scale_alg,
            )
            _s_tail = _qk_scale.shape[1:]
            query_mxfp8 = _qk_mxfp8[:_fused_q_rows].view(_n_act, self.num_heads, 128)
            query_scale = _qk_scale[:_fused_q_rows].view(_n_act, self.num_heads, *_s_tail)
            key_mxfp8 = _qk_mxfp8[_fused_q_rows:].view(_n_act, self.num_kv_heads, 128)
            key_scale = _qk_scale[_fused_q_rows:].view(_n_act, self.num_kv_heads, *_s_tail)
        else:
            query_mxfp8, query_scale = torch_npu.npu_dynamic_mx_quant(
                query[: attn_metadata.num_actual_tokens],
                dst_type=torch.float8_e4m3fn,
                scale_alg=self.mx_scale_alg,
            )
            key_mxfp8 = None
            key_scale = None

        # KV-sharing consumer layers reuse another layer's cache; writing
        # their (dummy) K/V would corrupt the shared slots, so only the
        # owner layer quantizes and scatters K/V.
        if key is not None and value is not None and self.kv_sharing_target_layer_name is None:
            if key_mxfp8 is None:
                key_mxfp8, key_scale = torch_npu.npu_dynamic_mx_quant(
                    key[: attn_metadata.num_actual_tokens],
                    dst_type=torch.float8_e4m3fn,
                    scale_alg=self.mx_scale_alg,
                )

            original_value_shape = value.shape
            value = value.view(original_value_shape[0], -1)
            value_mxfp8 = torch_npu.npu_quantize(
                value[: attn_metadata.num_actual_tokens],
                layer.v_cache_scale_float_reciprocal,
                None,
                torch.float8_e4m3fn,
                -1,
                False,
            )
            value_mxfp8 = value_mxfp8.view((attn_metadata.num_actual_tokens, *original_value_shape[1:]))

            self.reshape_and_cache(key_mxfp8, value_mxfp8, key_scale, kv_cache, attn_metadata)

        # PA_NZ: QFA reads the packet-packed strided cache views directly
        # (built once at allocation) -- no transpose, no storage copy.
        return self._forward_mxfp8_attention(
            query_mxfp8,
            query_scale,
            kv_cache,
            attn_metadata,
            output,
            sink_query=query[: attn_metadata.num_actual_tokens] if sink_key is not None else None,
            sink_key=sink_key,
        )



def _c8_mxfp_run_qfa_mx_out(
    impl: AscendC8MXFPAttentionBackendImpl,
    layer: AttentionLayer,
    query: torch.Tensor,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    kv_cache: tuple[torch.Tensor, ...],
    attn_metadata: AscendMetadata,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens = query.shape[0]
    hidden_q = impl.num_heads * impl.head_size
    if attn_metadata is None or num_tokens <= 0:
        return (
            torch.empty((num_tokens, hidden_q), dtype=torch.float8_e4m3fn, device=query.device),
            torch.empty((num_tokens, hidden_q // 64, 2), dtype=torch.uint8, device=query.device),
        )
    num_actual_tokens = attn_metadata.num_actual_tokens
    is_hadamard = impl.c8_qk_rotation == "hadamard"
    is_kv_owner = key is not None and value is not None and impl.kv_sharing_target_layer_name is None
    fused_k_center = layer._c8_k_center if (impl.enable_kv_center and is_kv_owner and not is_hadamard) else None
    sink_key = impl._qfa_sink_key(layer)
    if sink_key is not None and os.environ.get("C8_DISABLE_SINK") == "1":
        sink_key = None
    query = query.reshape(num_tokens, impl.num_heads, impl.head_size)
    if key is not None:
        key = key.reshape(key.shape[0], impl.num_kv_heads, impl.head_size)
    if value is not None:
        value = value.reshape(value.shape[0], impl.num_kv_heads, impl.head_size)

    if impl.enable_kv_center and is_hadamard and is_kv_owner:
        if num_actual_tokens:
            key = key[:num_actual_tokens] - layer._c8_k_center
        else:
            key = key[:0]

    use_k5 = (
        ENABLE_K5_Q_KV
        and (not is_hadamard or ENABLE_HADAMARD_K2_K5)
        and is_kv_owner
        and impl.num_kv_heads == 1
        and impl.head_size == 128
        and 0 < num_actual_tokens <= K5_MAX_TOKENS
        and (attn_metadata.max_query_len or num_actual_tokens) <= 16
    )

    _fused_qk_buf = None
    _fused_q_rows = 0
    if is_hadamard:
        assert impl.qk_hadamard is not None
        if num_actual_tokens:
            if (
                impl.head_size == 128
                and query.dtype == torch.bfloat16
                and impl.qk_hadamard_bf16 is not None
                and _c8_hadamard128_qk_kernel is not None
            ):
                q_in = query[:num_actual_tokens].reshape(num_actual_tokens, impl.num_heads, 128)
                if not q_in.is_contiguous():
                    q_in = q_in.contiguous()
                q_rows = num_actual_tokens * impl.num_heads
                bm = 64 if num_actual_tokens <= 1536 else 128
                qb = (q_rows + bm - 1) // bm
                if is_kv_owner and key.dtype == torch.bfloat16:
                    k_in = key[:num_actual_tokens].reshape(num_actual_tokens, impl.num_kv_heads, 128)
                    if not k_in.is_contiguous():
                        k_in = k_in.contiguous()
                    k_rows = num_actual_tokens * impl.num_kv_heads
                    kb = (k_rows + bm - 1) // bm
                    qk_out = torch.empty((q_rows + k_rows, 128), dtype=torch.bfloat16, device=q_in.device)
                    q_out = qk_out[:q_rows].view(num_actual_tokens, impl.num_heads, 128)
                    k_out = qk_out[q_rows:].view(num_actual_tokens, impl.num_kv_heads, 128)
                    _c8_hadamard128_qk_kernel[(qb + kb,)](
                        q_in,
                        q_out,
                        k_in,
                        k_out,
                        impl.qk_hadamard_bf16,
                        q_rows,
                        k_rows,
                        qb,
                        0.08838834764831845,
                        BLOCK_M=bm,
                        ROTATE_K=True,
                    )
                    query = q_out
                    key = k_out
                    if not use_k5:
                        _fused_qk_buf = qk_out
                        _fused_q_rows = q_rows
                else:
                    q_out = torch.empty_like(q_in)
                    _c8_hadamard128_qk_kernel[(qb,)](
                        q_in,
                        q_out,
                        q_in,
                        q_out,
                        impl.qk_hadamard_bf16,
                        q_rows,
                        0,
                        qb,
                        0.08838834764831845,
                        BLOCK_M=bm,
                        ROTATE_K=False,
                    )
                    query = q_out
            else:
                query = ((query[:num_actual_tokens].float() @ impl.qk_hadamard) * 0.08838834764831845).to(query.dtype)
                if is_kv_owner:
                    key = ((key[:num_actual_tokens].float() @ impl.qk_hadamard) * 0.08838834764831845).to(key.dtype)
        else:
            query = query[:0]
            if is_kv_owner:
                key = key[:0]

    record_attention_compute_start()
    if use_k5:
        query_mxfp8, query_scale = _mxfp_qs_mod.quant_q_scatter_kv_mxfp8(
            query[:num_actual_tokens],
            key[:num_actual_tokens],
            value[:num_actual_tokens],
            layer.v_cache_scale_float_reciprocal,
            kv_cache[0],
            kv_cache[1],
            kv_cache[2],
            attn_metadata.slot_mapping[:num_actual_tokens],
            scale_alg=impl.mx_scale_alg,
            k_center=fused_k_center,
        )
        notify_kv_cache_written()
    elif _fused_qk_buf is not None:
        # Preserve r10 fused Q+K npu_dynamic_mx_quant for T > K5_MAX_TOKENS
        _qk_mxfp8, _qk_scale = torch_npu.npu_dynamic_mx_quant(
            _fused_qk_buf,
            dst_type=torch.float8_e4m3fn,
            scale_alg=impl.mx_scale_alg,
        )
        _s_tail = _qk_scale.shape[1:]
        query_mxfp8 = _qk_mxfp8[:_fused_q_rows].view(num_actual_tokens, impl.num_heads, 128)
        query_scale = _qk_scale[:_fused_q_rows].view(num_actual_tokens, impl.num_heads, *_s_tail)
        if is_kv_owner:
            key_mxfp8 = _qk_mxfp8[_fused_q_rows:].view(num_actual_tokens, impl.num_kv_heads, 128)
            key_scale = _qk_scale[_fused_q_rows:].view(num_actual_tokens, impl.num_kv_heads, *_s_tail)
            original_value_shape = value.shape
            value_flat = value.view(original_value_shape[0], -1)
            value_mxfp8 = torch_npu.npu_quantize(
                value_flat[:num_actual_tokens],
                layer.v_cache_scale_float_reciprocal,
                None,
                torch.float8_e4m3fn,
                -1,
                False,
            )
            value_mxfp8 = value_mxfp8.view((num_actual_tokens, *original_value_shape[1:]))
            impl.reshape_and_cache(key_mxfp8, value_mxfp8, key_scale, kv_cache, attn_metadata)
    else:
        query_mxfp8, query_scale = torch_npu.npu_dynamic_mx_quant(
            query[:num_actual_tokens],
            dst_type=torch.float8_e4m3fn,
            scale_alg=impl.mx_scale_alg,
        )
        if is_kv_owner:
            if num_actual_tokens and (not is_hadamard or ENABLE_HADAMARD_K2_K5):
                _mxfp_qs_mod.quant_scatter_mxfp8(
                    key[:num_actual_tokens].reshape(num_actual_tokens, impl.num_kv_heads, impl.head_size),
                    value[:num_actual_tokens].reshape(num_actual_tokens, impl.num_kv_heads, impl.head_size),
                    layer.v_cache_scale_float_reciprocal,
                    kv_cache[0],
                    kv_cache[1],
                    kv_cache[2],
                    attn_metadata.slot_mapping[:num_actual_tokens],
                    scale_alg=impl.mx_scale_alg,
                    k_center=fused_k_center,
                )
                notify_kv_cache_written()
            else:
                key_mxfp8, key_scale = torch_npu.npu_dynamic_mx_quant(
                    key[:num_actual_tokens],
                    dst_type=torch.float8_e4m3fn,
                    scale_alg=impl.mx_scale_alg,
                )
                original_value_shape = value.shape
                value_flat = value.view(original_value_shape[0], -1)
                value_mxfp8 = torch_npu.npu_quantize(
                    value_flat[:num_actual_tokens],
                    layer.v_cache_scale_float_reciprocal,
                    None,
                    torch.float8_e4m3fn,
                    -1,
                    False,
                )
                value_mxfp8 = value_mxfp8.view((num_actual_tokens, *original_value_shape[1:]))
                impl.reshape_and_cache(key_mxfp8, value_mxfp8, key_scale, kv_cache, attn_metadata)

    t_q = query_mxfp8.shape[0]
    if t_q <= 0:
        return (
            torch.empty((num_tokens, hidden_q), dtype=torch.float8_e4m3fn, device=query.device),
            torch.empty((num_tokens, hidden_q // 64, 2), dtype=torch.uint8, device=query.device),
        )
    cu_seqlens_q, seqused_kv = impl._qfa_step_lengths(attn_metadata, t_q)
    max_seqlen_q = attn_metadata.max_query_len or t_q
    mask_mode = QFA_MASK_MODE_NO_MASK if max_seqlen_q == 1 else QFA_MASK_MODE_CAUSAL
    if impl.sliding_window is not None:
        mask_mode = QFA_MASK_MODE_SLIDING_WINDOW
    query_scale_fmt, layout_q_descale = impl._qfa_query_scale_for_layout(query_scale, max_seqlen_q)
    qfa_metadata = impl._get_qfa_metadata(
        attn_metadata,
        cu_seqlens_q=cu_seqlens_q,
        seqused_kv=seqused_kv,
        max_seqlen_q=max_seqlen_q,
        mask_mode=mask_mode,
        layout_q_descale=layout_q_descale,
    )
    k_cache_view, v_cache_view, key_scale, value_scale = kv_cache[0], kv_cache[1], kv_cache[2], kv_cache[3]
    key_scale = key_scale.view(torch.float8_e8m0fnu)
    value_scale = value_scale.view(torch.float8_e8m0fnu)
    query_scale_fmt = query_scale_fmt.view(torch.float8_e8m0fnu)
    result = _qfa_op(
        query_mxfp8,
        k_cache_view,
        v_cache_view,
        query_scale_fmt,
        key_scale,
        value_scale,
        QFA_QUANT_MODE_MXFP8,
        block_table=attn_metadata.block_tables,
        p_scale=impl.qfa_p_scale,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=None,
        seqused_q=None,
        seqused_kv=seqused_kv,
        sinks=None,
        attn_mask=(None if mask_mode == QFA_MASK_MODE_NO_MASK else impl._qfa_int8_mask(attn_metadata)),
        metadata=qfa_metadata,
        softmax_scale=impl.scale,
        mask_mode=mask_mode,
        win_left=impl.sliding_window - 1 if impl.sliding_window is not None else -1,
        win_right=0 if impl.sliding_window is not None else -1,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=-1,
        layout_q=QFA_LAYOUT_TND,
        layout_q_descale=layout_q_descale,
        layout_kv=QFA_LAYOUT_PA_NZ,
        layout_out=QFA_LAYOUT_TND,
        return_softmax_lse=sink_key is not None,
    )
    attn_output = result[0] if isinstance(result, tuple) else result
    attn_output = attn_output.view(t_q, impl.num_heads, impl.head_size)
    owner = impl
    if impl.kv_sharing_target_layer_name is not None:
        owner = impl.vllm_config.compilation_config.static_forward_context[impl.kv_sharing_target_layer_name].impl
    v_output_scale = getattr(owner, "qfa_v_output_scale", None)
    mx_scale_alg = int(getattr(impl, "dynamic_mx_quant_scale_alg", 0) or 0)
    if (
        ENABLE_K2_SINK_MX
        and (not is_hadamard or ENABLE_HADAMARD_K2_K5)
        and t_q <= K2_MAX_TOKENS
        and impl.num_kv_heads == 1
        and (sink_key is not None or v_output_scale is not None)
    ):
        out_q, out_s = _sink_mod.qfa_sink_apply_mx_quant_triton(
            query[:num_actual_tokens] if sink_key is not None else None,
            attn_output,
            result[1] if sink_key is not None else None,
            sink_key,
            impl.scale,
            t_q,
            impl.num_heads,
            impl.head_size,
            v_output_scale=v_output_scale,
            scale_alg=mx_scale_alg,
        )
        return out_q, out_s
    bf16_out = torch.empty((t_q, impl.num_heads, impl.head_size), dtype=query.dtype, device=query.device)
    if sink_key is not None or v_output_scale is not None:
        _sink_mod.qfa_sink_apply_triton(
            query[:num_actual_tokens] if sink_key is not None else None,
            None,
            attn_output,
            result[1] if sink_key is not None else None,
            sink_key,
            impl.scale,
            t_q,
            impl.num_heads,
            impl.num_kv_heads,
            impl.head_size,
            bf16_out,
            v_output_scale=v_output_scale,
        )
    else:
        bf16_out.copy_(attn_output)
    return torch_npu.npu_dynamic_mx_quant(
        bf16_out.view(t_q, hidden_q),
        dst_type=torch.float8_e4m3fn,
        scale_alg=mx_scale_alg,
    )


def c8_mxfp_attn_sink_mx_quant_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.layers.attention.attention import get_attention_context
    attn_metadata, layer, kv_cache, _ = get_attention_context(layer_name)
    return _c8_mxfp_run_qfa_mx_out(layer.impl, layer, query, key, value, kv_cache, attn_metadata)


def c8_mxfp_attn_sink_mx_quant_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    T = query.shape[0]
    D = query.shape[-1]
    return (
        torch.empty((T, D), dtype=torch.float8_e4m3fn, device=query.device),
        torch.empty((T, D // 64, 2), dtype=torch.uint8, device=query.device),
    )


direct_register_custom_op(
    op_name="c8_mxfp_attn_sink_mx_quant",
    op_func=c8_mxfp_attn_sink_mx_quant_impl,
    fake_impl=c8_mxfp_attn_sink_mx_quant_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
