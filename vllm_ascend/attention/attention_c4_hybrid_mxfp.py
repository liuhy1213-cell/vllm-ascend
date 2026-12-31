# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native MXFP4 zero-host-sync Hybrid BF16 + PA_NZ MXFP4 KV-cache backend.

For logical length L, tail size T and F = max(0, L - T), each query at p sees
two disjoint ranges within its attention window:

- [win_lo, min(F, p + 1)) from native PA_NZ MXFP4.
- [max(F, win_lo), p + 1) from the BF16 ring keyed by the last physical block.

V scale search uses all positions in every complete 32-token group, starting
at token 0. The model's learned sink logit is applied once after the merge.

Supports Prefill, Chunked Prefill, Mixed Batch, Prefix Caching, Full Causal,
SWA-4K, Decode, MTP speculative decoding, and ``FULL_DECODE_ONLY`` ACLGraph /
``npugraph_ex`` with ZERO host synchronization.
"""

from __future__ import annotations

import os
import threading
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionLayer
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

from vllm_ascend.attention.attention_c8_mxfp import (
    QFA_LAYOUT_N2TGD,
    QFA_LAYOUT_PA_NZ,
    QFA_LAYOUT_TND,
    QFA_MASK_MODE_SLIDING_WINDOW,
    QFA_QSCALE_N2TGD_MAX_G_TIMES_QS,
    AscendC8MXFPAttentionBackend,
    AscendC8MXFPAttentionBackendImpl,
    AscendC8MXFPMetadataBuilder,
)
from vllm_ascend.attention.attention_v1 import AscendMetadata
from vllm_ascend.attention.utils import notify_kv_cache_written
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    record_attention_compute_start,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

if TYPE_CHECKING:
    from vllm.config import VllmConfig

MXFP4_GROUP_SIZE = 32
MXFP4_KERNEL_BLOCK_SIZE = 512
MXFP4_NZ_DIM_FRAG = 32
_MAX_IN_GRAPH_Q_LEN = 16
_MAX_PREFILL_CUBE_REQS = 64
_RESERVED_STAMP_SENTINEL = 2_000_000_000
_PINNED_STAMP_SENTINEL = 1_900_000_000
_SIDE_ARENA_ALIGNMENT = 2 * 1024 * 1024


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def mxfp4_hybrid_packet_section_sizes(
    num_kv_heads: int,
    block_size: int,
    k_dim: int,
    v_dim: int,
) -> tuple[int, int, int, int]:
    """Byte sizes in physical order: K_fp4, V_fp4, K_scale, V_scale."""
    if num_kv_heads <= 0:
        raise ValueError("MXFP4 hybrid cache requires at least one KV head.")
    if block_size <= 0:
        raise ValueError(f"Invalid block_size={block_size}.")
    if k_dim <= 0 or v_dim <= 0 or k_dim % 64 != 0 or v_dim % 64 != 0:
        raise ValueError(f"MXFP4 hybrid cache requires head dims divisible by 64, got k={k_dim}, v={v_dim}.")
    if block_size % 64 != 0:
        raise ValueError(f"MXFP4 hybrid PA_NZ cache requires block_size divisible by 64, got {block_size}.")
    return (
        num_kv_heads * block_size * (k_dim // 2),
        num_kv_heads * block_size * (v_dim // 2),
        num_kv_heads * block_size * (k_dim // MXFP4_GROUP_SIZE),
        num_kv_heads * block_size * (v_dim // MXFP4_GROUP_SIZE),
    )


def mxfp4_hybrid_packet_size_bytes(
    num_kv_heads: int,
    block_size: int,
    k_dim: int,
    v_dim: int,
) -> int:
    payload = sum(mxfp4_hybrid_packet_section_sizes(num_kv_heads, block_size, k_dim, v_dim))
    return _align_up(payload, 512)


def mxfp4_hybrid_cache_spec(
    spec: FullAttentionSpec | SlidingWindowSpec,
) -> FullAttentionSpec | SlidingWindowSpec:
    """Budget packed PA_NZ pages. The BF16 tail is allocated separately."""
    k_dim, v_dim = spec.head_size, spec.head_size_v
    if spec.tokens_per_state != 1 or spec.num_heads != spec.num_kv_heads:
        raise ValueError("MXFP4 hybrid cache requires one stored state per token and one slot per KV head.")
    effective_block = MXFP4_KERNEL_BLOCK_SIZE if spec.block_size == 1 else spec.block_size
    packet_bytes = mxfp4_hybrid_packet_size_bytes(
        spec.num_kv_heads, effective_block, k_dim, v_dim
    )
    state_content_bytes = cdiv(packet_bytes, effective_block * spec.num_kv_heads)
    result = replace(
        spec,
        dtype=torch.float8_e4m3fn,
        state_content_bytes=state_content_bytes,
    )
    if result.page_size_padded is not None and result.page_size_padded < result.unpadded_page_size_bytes:
        raise ValueError("MXFP4 hybrid padded page is smaller than its payload.")
    return result


def mxfp4_hybrid_paged_cache_views(
    raw_tensor: torch.Tensor,
    num_kernel_blocks: int,
    num_kv_heads: int,
    k_dim: int,
    v_dim: int,
    block_size: int,
    *,
    page_stride_bytes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct PA_NZ (k_fp4, v_fp4, k_scale, v_scale) views without allocation."""
    if raw_tensor.ndim != 1 or raw_tensor.dtype != torch.int8 or raw_tensor.stride(0) != 1:
        raise ValueError("MXFP4 hybrid raw cache must be a contiguous 1-D int8 view.")
    if num_kernel_blocks <= 0:
        raise ValueError("MXFP4 hybrid cache requires at least one kernel block.")
    sizes = mxfp4_hybrid_packet_section_sizes(num_kv_heads, block_size, k_dim, v_dim)
    payload_bytes = sum(sizes)
    min_pitch = _align_up(payload_bytes, 512)
    pitch = min_pitch if page_stride_bytes is None else page_stride_bytes
    if pitch < payload_bytes or raw_tensor.numel() < num_kernel_blocks * pitch:
        raise ValueError(
            f"MXFP4 hybrid raw cache ({raw_tensor.numel()}) or pitch ({pitch}) is smaller than payload ({payload_bytes})."
        )

    k_bytes, v_bytes, ks_bytes, _ = sizes
    k_off = 0
    v_off = k_bytes
    ks_off = k_bytes + v_bytes
    vs_off = k_bytes + v_bytes + ks_bytes

    raw_u8 = raw_tensor[: num_kernel_blocks * pitch].view(torch.uint8)
    dn = k_dim // 64
    dvn = v_dim // 64
    tb16 = block_size // 16
    db16 = v_dim // 16
    tb64 = block_size // 64

    k_fp4 = torch.as_strided(
        raw_u8[k_off:],
        (num_kernel_blocks, num_kv_heads, dn, block_size, 32),
        (pitch, dn * block_size * 32, block_size * 32, 32, 1),
    )
    v_fp4 = torch.as_strided(
        raw_u8[v_off:],
        (num_kernel_blocks, num_kv_heads, dvn, block_size, 32),
        (pitch, dvn * block_size * 32, block_size * 32, 32, 1),
    )
    k_scale = torch.as_strided(
        raw_u8[ks_off:],
        (num_kernel_blocks, num_kv_heads, tb16, dn, 16, 2),
        (pitch, tb16 * dn * 32, dn * 32, 32, 2, 1),
    )
    v_scale = torch.as_strided(
        raw_u8[vs_off:],
        (num_kernel_blocks, num_kv_heads, db16, tb64, 16, 2),
        (pitch, db16 * tb64 * 32, tb64 * 32, 32, 2, 1),
    )
    return (k_fp4, v_fp4, k_scale, v_scale)


def mxfp4_hybrid_cache_views_for_spec(
    raw_tensor: torch.Tensor,
    spec: FullAttentionSpec | SlidingWindowSpec,
    kernel_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if kernel_block_size <= 0 or spec.block_size % kernel_block_size:
        raise ValueError("MXFP4 hybrid scheduler block must contain whole kernel blocks.")
    ratio = spec.block_size // kernel_block_size
    page_bytes = spec.page_size_bytes
    if page_bytes % ratio or raw_tensor.numel() % page_bytes:
        raise ValueError("MXFP4 hybrid raw allocation and physical pitch must contain whole pages.")
    flat = raw_tensor if raw_tensor.ndim == 1 else raw_tensor.reshape(-1)
    return mxfp4_hybrid_paged_cache_views(
        flat,
        raw_tensor.numel() // page_bytes * ratio,
        spec.num_kv_heads,
        spec.head_size,
        spec.head_size_v,
        kernel_block_size,
        page_stride_bytes=page_bytes // ratio,
    )


@triton.jit(do_not_specialize=["num_qfa_reqs", "valid_reqs", "num_blocks", "bt_stride", "max_bt_cols"])
def _update_tail_alloc_kernel(
    cu_q_ptr,
    seq_lens_ptr,
    bt_ptr,
    blk_to_slot_ptr,
    slot_to_blk_ptr,
    slot_stamp_ptr,
    step_counter_ptr,
    prev_tslots_ptr,
    cur_tslots_ptr,
    num_qfa_reqs,
    valid_reqs,
    num_blocks,
    bt_stride,
    max_bt_cols,
    BLOCK_SIZE: tl.constexpr,
    TAIL_CAP: tl.constexpr,
    BLOCK_CAP: tl.constexpr,
    PINNED_SENTINEL: tl.constexpr,
    PRODUCER: tl.constexpr = False,
):
    step = tl.load(step_counter_ptr) + 1
    tl.store(step_counter_ptr, step)
    offs = tl.arange(0, BLOCK_CAP)
    valid_slot_mask = offs < TAIL_CAP

    # Refresh the previous and current tail slots before selecting any LRU victims.
    BLOCK_R: tl.constexpr = 128
    r_base_vec = tl.arange(0, BLOCK_R)
    any_slow = 0
    for r0 in range(0, num_qfa_reqs, BLOCK_R):
        r_off = r0 + r_base_vec
        r_valid = r_off < valid_reqs
        tl.store(prev_tslots_ptr + r_off, -1, mask=r_valid)
        tl.store(cur_tslots_ptr + r_off, -1, mask=r_valid)
        q0_v = tl.load(cu_q_ptr + r_off, mask=r_valid, other=0)
        q1_v = tl.load(cu_q_ptr + r_off + 1, mask=r_valid, other=0)
        q_len_v = q1_v - q0_v
        L_v = tl.load(seq_lens_ptr + r_off, mask=r_valid, other=0)
        active = r_valid & (q_len_v > 0) & (L_v > 0)
        q_start_v = tl.maximum(0, L_v - q_len_v)
        r64_v = r_off.to(tl.int64)

        prev_col_v = (q_start_v - 1) // BLOCK_SIZE
        want_prev = active & (q_start_v > 0) & (prev_col_v >= 0) & (prev_col_v < max_bt_cols)
        pblk_prev_v = tl.load(
            bt_ptr + r64_v * bt_stride + tl.where(want_prev, prev_col_v, 0),
            mask=want_prev,
            other=-1,
        )
        p_ok = want_prev & (pblk_prev_v >= 0) & (pblk_prev_v < num_blocks)
        # The producer may reuse a full APC page whose physical ID still
        # refers to a previous request's BF16 ring. At a page boundary,
        # rebuild the overlap from the hashed page instead. The consumer
        # must keep the BF16 ring explicitly transferred by Mooncake.
        if PRODUCER:
            p_ok = p_ok & ((q_start_v % BLOCK_SIZE) != 0)
        p_safe = tl.where(p_ok, pblk_prev_v, 0)
        pts_v = tl.load(blk_to_slot_ptr + p_safe, mask=p_ok, other=-1)
        pts_ok = p_ok & (pts_v > 0) & (pts_v < TAIL_CAP)
        pts_safe = tl.where(pts_ok, pts_v, 0)
        cur_pstamp_v = tl.load(slot_stamp_ptr + pts_safe, mask=pts_ok, other=PINNED_SENTINEL)
        tl.store(slot_stamp_ptr + pts_safe, step, mask=pts_ok & (cur_pstamp_v < PINNED_SENTINEL))
        tl.store(prev_tslots_ptr + r_off, pts_v, mask=pts_ok)

        cur_col_v = (L_v - 1) // BLOCK_SIZE
        want_cur = active & (L_v > 0) & (cur_col_v >= 0) & (cur_col_v < max_bt_cols)
        pblk_last_v = tl.load(
            bt_ptr + r64_v * bt_stride + tl.where(want_cur, cur_col_v, 0),
            mask=want_cur,
            other=-1,
        )
        c_ok = want_cur & (pblk_last_v >= 0) & (pblk_last_v < num_blocks)
        c_safe = tl.where(c_ok, pblk_last_v, 0)
        cts_v = tl.load(blk_to_slot_ptr + c_safe, mask=c_ok, other=-1)
        cts_ok = c_ok & (cts_v > 0) & (cts_v < TAIL_CAP)
        cts_safe = tl.where(cts_ok, cts_v, 0)
        cur_cstamp_v = tl.load(slot_stamp_ptr + cts_safe, mask=cts_ok, other=PINNED_SENTINEL)
        tl.store(slot_stamp_ptr + cts_safe, step, mask=cts_ok & (cur_cstamp_v < PINNED_SENTINEL))
        tl.store(cur_tslots_ptr + r_off, cts_v, mask=cts_ok)

        need_tail_alloc = c_ok & (cts_v <= 0)
        any_slow = any_slow | tl.sum(need_tail_alloc.to(tl.int32), axis=0)

    if any_slow == 0:
        return

    # Pass 2: allocate a tail slot for each new last block.
    for r in range(num_qfa_reqs):
        if r < valid_reqs:
            q0 = tl.load(cu_q_ptr + r)
            q1 = tl.load(cu_q_ptr + r + 1)
            q_len = q1 - q0
            if q_len > 0:
                L = tl.load(seq_lens_ptr + r)
                if L > 0:
                    cur_col = (L - 1) // BLOCK_SIZE
                    if cur_col < max_bt_cols:
                        tblk = tl.load(bt_ptr + r.to(tl.int64) * bt_stride + cur_col)
                        if tblk >= 0 and tblk < num_blocks:
                            ts = tl.load(blk_to_slot_ptr + tblk)
                            if ts <= 0:
                                stamps = tl.load(
                                    slot_stamp_ptr + offs,
                                    mask=valid_slot_mask,
                                    other=2_000_000_000,
                                )
                                victim = tl.argmin(stamps, axis=0).to(tl.int32)
                                if victim > 0 and victim < TAIL_CAP:
                                    v_stamp = tl.load(slot_stamp_ptr + victim)
                                    if v_stamp < step:
                                        old_b = tl.load(slot_to_blk_ptr + victim)
                                        if old_b >= 0 and old_b < num_blocks:
                                            tl.store(blk_to_slot_ptr + old_b, -1)
                                        tl.store(blk_to_slot_ptr + tblk, victim)
                                        tl.store(slot_to_blk_ptr + victim, tblk)
                                        tl.store(slot_stamp_ptr + victim, step)
                                        ts = victim
                            if ts > 0 and ts < TAIL_CAP:
                                tl.store(cur_tslots_ptr + r, ts)


@triton.jit(do_not_specialize=["n_reqs", "num_blocks"])
def _alloc_and_pin_recv_batch_kernel(
    req_in_ptr,
    out_ts_ptr,
    blk_to_slot_ptr,
    slot_to_blk_ptr,
    slot_stamp_ptr,
    n_reqs,
    num_blocks,
    TAIL_CAP: tl.constexpr,
    BLOCK_CAP: tl.constexpr,
    PINNED_SENTINEL: tl.constexpr,
):
    """Batched 1-program LRU allocate-and-pin for D-side Mooncake KV recv."""
    t_offs = tl.arange(0, BLOCK_CAP)
    t_mask = t_offs < TAIL_CAP

    for i in range(n_reqs):
        pblk_last = tl.load(req_in_ptr + i)

        ts = -1
        if pblk_last >= 0 and pblk_last < num_blocks:
            existing_t = tl.load(blk_to_slot_ptr + pblk_last)
            if existing_t > 0 and existing_t < TAIL_CAP:
                tl.store(slot_stamp_ptr + existing_t, PINNED_SENTINEL)
                ts = existing_t
            else:
                t_stamps = tl.load(slot_stamp_ptr + t_offs, mask=t_mask, other=2_000_000_000)
                tvictim = tl.argmin(t_stamps, axis=0).to(tl.int32)
                if tvictim > 0 and tvictim < TAIL_CAP:
                    tv_stamp = tl.load(slot_stamp_ptr + tvictim)
                    if tv_stamp < PINNED_SENTINEL:
                        old_tb = tl.load(slot_to_blk_ptr + tvictim)
                        if old_tb >= 0 and old_tb < num_blocks:
                            tl.store(blk_to_slot_ptr + old_tb, -1)
                        tl.store(blk_to_slot_ptr + pblk_last, tvictim)
                        tl.store(slot_to_blk_ptr + tvictim, pblk_last)
                        tl.store(slot_stamp_ptr + tvictim, PINNED_SENTINEL)
                        ts = tvictim
                    else:
                        ts = -3
                else:
                    ts = -3
        tl.store(out_ts_ptr + i, ts)


@triton.jit
def _e2m1_decode_nibble(nib):
    code = nib & 0x7
    neg = (nib & 0x8) != 0
    mag = tl.where(
        code == 0,
        0.0,
        tl.where(
            code == 1,
            0.5,
            tl.where(
                code == 2,
                1.0,
                tl.where(
                    code == 3,
                    1.5,
                    tl.where(
                        code == 4,
                        2.0,
                        tl.where(code == 5, 3.0, tl.where(code == 6, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    return tl.where(neg, -mag, mag)


@triton.jit(do_not_specialize=["valid_reqs", "num_blocks", "bt_stride", "max_bt_cols"])
def _copy_or_backfill_tail_kernel(
    cu_q_ptr,
    seq_lens_ptr,
    bt_ptr,
    prev_tslots_ptr,
    cur_tslots_ptr,
    tail_k_ptr,
    tail_v_ptr,
    k_fp4_ptr,
    v_fp4_ptr,
    k_scale_ptr,
    v_scale_ptr,
    rot_t_ptr,
    valid_reqs,
    num_blocks,
    bt_stride,
    max_bt_cols,
    tail_slot_stride,
    tail_tok_stride,
    tail_h_stride,
    kc_blk_stride,
    kc_h_stride,
    kc_db_stride,
    kc_tok_stride,
    vc_blk_stride,
    vc_h_stride,
    vc_db_stride,
    vc_tok_stride,
    ks_blk_stride,
    ks_h_stride,
    ks_tb_stride,
    ks_db_stride,
    ks_ti_stride,
    vs_blk_stride,
    vs_h_stride,
    vs_db_stride,
    vs_tb_stride,
    vs_di_stride,
    rot_r_stride,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TAIL_TOKENS: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= valid_reqs:
        return
    cur_ts = tl.load(cur_tslots_ptr + r).to(tl.int64)
    prev_ts = tl.load(prev_tslots_ptr + r).to(tl.int64)
    if cur_ts <= 0 or cur_ts == prev_ts:
        return

    q0 = tl.load(cu_q_ptr + r)
    q1 = tl.load(cu_q_ptr + r + 1)
    q_len = q1 - q0
    if q_len <= 0 or q_len >= TAIL_TOKENS:
        return
    L = tl.load(seq_lens_ptr + r)
    if L <= 0:
        return
    q_start = L - q_len
    if q_start <= 0:
        return

    need_lo = tl.maximum(0, L - TAIL_TOKENS)
    need_hi = q_start
    if need_lo >= need_hi:
        return

    if prev_ts > 0:
        # Path 1: normal page-boundary crossing — vectorized bit-exact BF16 ring-to-ring copy.
        # [need_lo, need_hi) has length <= TAIL_TOKENS - 1, so ring_off entries are distinct.
        BLOCK_COPY: tl.constexpr = 16
        d_offs = tl.arange(0, D)
        c_offs = tl.arange(0, BLOCK_COPY)
        pos0 = need_lo
        while pos0 < need_hi:
            pos_v = pos0 + c_offs
            p_mask = pos_v < need_hi
            ring_offs = (pos_v % TAIL_TOKENS).to(tl.int64)
            for kv_h in tl.static_range(H_KV):
                src_off = (
                    prev_ts * tail_slot_stride
                    + ring_offs[:, None] * tail_tok_stride
                    + kv_h * tail_h_stride
                    + d_offs[None, :]
                )
                dst_off = (
                    cur_ts * tail_slot_stride
                    + ring_offs[:, None] * tail_tok_stride
                    + kv_h * tail_h_stride
                    + d_offs[None, :]
                )
                kv = tl.load(tail_k_ptr + src_off, mask=p_mask[:, None], other=0)
                vv = tl.load(tail_v_ptr + src_off, mask=p_mask[:, None], other=0)
                tl.store(tail_k_ptr + dst_off, kv, mask=p_mask[:, None])
                tl.store(tail_v_ptr + dst_off, vv, mask=p_mask[:, None])
            pos0 += BLOCK_COPY
        return

    # Path 2 (vectorized BLOCK_P=16): prefix-cache hit with q_len < TAIL_TOKENS and absent/evicted prev_tslot.
    # Reconstruct [need_lo, need_hi) by dequantizing PA_NZ MXFP4 K (inverse Hadamard) and V,
    # reusing rot_t across 16 tokens per tile.
    BLOCK_P: tl.constexpr = 16
    p_offs = tl.arange(0, BLOCK_P)
    j = tl.arange(0, D // 2)
    c_even = j * 2
    c_odd = c_even + 1
    d_blk64 = j // 32
    byte_in32 = j % 32
    ks_pair = (j // 16) % 2
    db16_e = c_even // 16
    di16_e = c_even % 16
    db16_o = c_odd // 16
    di16_o = c_odd % 16
    d_strip = tl.arange(0, 32)
    bt_row = bt_ptr + r.to(tl.int64) * bt_stride

    pos0 = need_lo
    while pos0 < need_hi:
        pos_v = pos0 + p_offs
        p_in = pos_v < need_hi
        blk_col_v = pos_v // BLOCK_SIZE
        col_ok = p_in & (blk_col_v >= 0) & (blk_col_v < max_bt_cols)
        pblk_v = tl.load(bt_row + tl.where(col_ok, blk_col_v, 0), mask=col_ok, other=-1).to(tl.int64)
        valid_v = col_ok & (pblk_v >= 0) & (pblk_v < num_blocks)
        pblk_s = tl.where(valid_v, pblk_v, 0)
        off_v = (pos_v - blk_col_v * BLOCK_SIZE).to(tl.int64)
        ring_off_v = (pos_v % TAIL_TOKENS).to(tl.int64)
        t_blk16_v = off_v // 16
        t_in16_v = off_v % 16
        t_blk64_v = off_v // 64
        t_pair_v = (off_v % 64) // 32
        vm2 = valid_v[:, None]

        for kv_h in tl.static_range(H_KV):
            # K dequant in rotated domain [BLOCK_P, D//2].
            k_byte_offs = (
                pblk_s[:, None] * kc_blk_stride
                + kv_h * kc_h_stride
                + d_blk64[None, :].to(tl.int64) * kc_db_stride
                + off_v[:, None] * kc_tok_stride
                + byte_in32[None, :].to(tl.int64)
            )
            kp = tl.load(k_fp4_ptr + k_byte_offs, mask=vm2, other=0)
            kn_e = kp & 0xF
            kn_o = (kp >> 4) & 0xF
            ks_offs = (
                pblk_s[:, None] * ks_blk_stride
                + kv_h * ks_h_stride
                + t_blk16_v[:, None] * ks_tb_stride
                + d_blk64[None, :].to(tl.int64) * ks_db_stride
                + t_in16_v[:, None] * ks_ti_stride
                + ks_pair[None, :].to(tl.int64)
            )
            ke_u8 = tl.load(k_scale_ptr + ks_offs, mask=vm2, other=0).to(tl.int32)
            ksc = tl.where(ke_u8 == 0, 0.0, (ke_u8 << 23).to(tl.float32, bitcast=True))
            k_rot_e = tl.where(vm2, _e2m1_decode_nibble(kn_e) * ksc, 0.0)
            k_rot_o = tl.where(vm2, _e2m1_decode_nibble(kn_o) * ksc, 0.0)

            # Inverse Hadamard via tiled tl.dot: [BLOCK_P, D//2] @ [D//2, 32] -> [BLOCK_P, 32].
            dst_k_base = cur_ts * tail_slot_stride + ring_off_v[:, None] * tail_tok_stride + kv_h * tail_h_stride
            for d_base in tl.static_range(0, D, 32):
                dout = d_base + d_strip
                rt_e = tl.load(rot_t_ptr + c_even[:, None].to(tl.int64) * rot_r_stride + dout[None, :].to(tl.int64)).to(tl.float32)
                rt_o = tl.load(rot_t_ptr + c_odd[:, None].to(tl.int64) * rot_r_stride + dout[None, :].to(tl.int64)).to(tl.float32)
                k_acc = tl.dot(k_rot_e, rt_e) + tl.dot(k_rot_o, rt_o)
                tl.store(tail_k_ptr + dst_k_base + dout[None, :].to(tl.int64), k_acc.to(tl.bfloat16), mask=vm2)

            # V dequant (unrotated dynamic 32-token V) [BLOCK_P, D//2].
            v_byte_offs = (
                pblk_s[:, None] * vc_blk_stride
                + kv_h * vc_h_stride
                + d_blk64[None, :].to(tl.int64) * vc_db_stride
                + off_v[:, None] * vc_tok_stride
                + byte_in32[None, :].to(tl.int64)
            )
            vp = tl.load(v_fp4_ptr + v_byte_offs, mask=vm2, other=0)
            vn_e = vp & 0xF
            vn_o = (vp >> 4) & 0xF
            vs_base = pblk_s[:, None] * vs_blk_stride + kv_h * vs_h_stride + t_blk64_v[:, None] * vs_tb_stride + t_pair_v[:, None]
            ve_u8 = tl.load(
                v_scale_ptr + vs_base + db16_e[None, :].to(tl.int64) * vs_db_stride + di16_e[None, :].to(tl.int64) * vs_di_stride,
                mask=vm2,
                other=0,
            ).to(tl.int32)
            vo_u8 = tl.load(
                v_scale_ptr + vs_base + db16_o[None, :].to(tl.int64) * vs_db_stride + di16_o[None, :].to(tl.int64) * vs_di_stride,
                mask=vm2,
                other=0,
            ).to(tl.int32)
            vsc_e = tl.where(ve_u8 == 0, 0.0, (ve_u8 << 23).to(tl.float32, bitcast=True))
            vsc_o = tl.where(vo_u8 == 0, 0.0, (vo_u8 << 23).to(tl.float32, bitcast=True))
            vd_e = (_e2m1_decode_nibble(vn_e) * vsc_e).to(tl.bfloat16)
            vd_o = (_e2m1_decode_nibble(vn_o) * vsc_o).to(tl.bfloat16)
            dst_v_base = cur_ts * tail_slot_stride + ring_off_v[:, None] * tail_tok_stride + kv_h * tail_h_stride
            tl.store(tail_v_ptr + dst_v_base + c_even[None, :].to(tl.int64), vd_e, mask=vm2)
            tl.store(tail_v_ptr + dst_v_base + c_odd[None, :].to(tl.int64), vd_o, mask=vm2)
        pos0 += BLOCK_P


@triton.jit(do_not_specialize=["num_tokens", "num_qfa_reqs", "valid_reqs"])
def _scatter_bf16_tail_kernel(
    k_bf16_ptr,
    v_bf16_ptr,
    k_center_ptr,
    tail_k_ptr,
    tail_v_ptr,
    cu_q_ptr,
    seq_lens_ptr,
    prev_tslots_ptr,
    cur_tslots_ptr,
    num_tokens,
    num_qfa_reqs,
    valid_reqs,
    bf16_src_stride,
    tail_slot_stride,
    tail_tok_stride,
    ROW_ELEMS: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TAIL_TOKENS: tl.constexpr,
    HAS_K_CENTER: tl.constexpr = False,
):
    t = tl.program_id(0)
    if t >= num_tokens or num_qfa_reqs <= 0:
        return

    lo_r = 0
    hi_r = num_qfa_reqs - 1
    while lo_r < hi_r:
        mid = (lo_r + hi_r + 1) >> 1
        if tl.load(cu_q_ptr + mid) <= t:
            lo_r = mid
        else:
            hi_r = mid - 1
    r = lo_r
    if r >= valid_reqs:
        return

    q0 = tl.load(cu_q_ptr + r)
    q1 = tl.load(cu_q_ptr + r + 1)
    q_len = q1 - q0
    if q_len <= 0:
        return
    L = tl.load(seq_lens_ptr + r)
    if L <= 0:
        return
    pos = L - q_len + (t - q0)
    if pos < 0 or pos >= L:
        return

    F_eff = tl.maximum(0, L - TAIL_TOKENS)
    if pos < F_eff:
        return

    tslot = tl.load(cur_tslots_ptr + r).to(tl.int64)
    if tslot <= 0:
        return

    e_offs = tl.arange(0, BLOCK_ELEMS)
    e_mask = e_offs < ROW_ELEMS
    kb = tl.load(k_bf16_ptr + t.to(tl.int64) * bf16_src_stride + e_offs, mask=e_mask, other=0)
    if HAS_K_CENTER:
        kc = tl.load(k_center_ptr + e_offs, mask=e_mask, other=0.0)
        kb = (kb.to(tl.float32) - kc.to(tl.float32)).to(tl.bfloat16)
    vb = tl.load(v_bf16_ptr + t.to(tl.int64) * bf16_src_stride + e_offs, mask=e_mask, other=0)
    ring_off = (pos % TAIL_TOKENS).to(tl.int64)
    tl.store(tail_k_ptr + tslot * tail_slot_stride + ring_off * tail_tok_stride + e_offs, kb, mask=e_mask)
    tl.store(tail_v_ptr + tslot * tail_slot_stride + ring_off * tail_tok_stride + e_offs, vb, mask=e_mask)
    q_start = L - q_len
    if q_start > 0:
        prev_ts = tl.load(prev_tslots_ptr + r).to(tl.int64)
        if prev_ts > 0 and prev_ts != tslot:
            prev_col = (q_start - 1) // BLOCK_SIZE
            if (pos // BLOCK_SIZE) == prev_col:
                tl.store(tail_k_ptr + prev_ts * tail_slot_stride + ring_off * tail_tok_stride + e_offs, kb, mask=e_mask)
                tl.store(tail_v_ptr + prev_ts * tail_slot_stride + ring_off * tail_tok_stride + e_offs, vb, mask=e_mask)


@triton.jit
def _e2m1_encode_and_err(vals, inv_sc, sc):
    ax_s = tl.abs(vals)
    ax = tl.minimum(ax_s * inv_sc, 6.0)
    sign = (vals < 0.0).to(tl.int32)
    code = tl.zeros_like(sign)
    code = tl.where(ax > 0.25, 1, code)
    code = tl.where(ax >= 0.75, 2, code)
    code = tl.where(ax > 1.25, 3, code)
    code = tl.where(ax >= 1.75, 4, code)
    code = tl.where(ax > 2.5, 5, code)
    code = tl.where(ax >= 3.5, 6, code)
    code = tl.where(ax > 5.0, 7, code)
    nib = code | (sign << 3)
    mag = tl.where(
        code == 0,
        0.0,
        tl.where(
            code == 1,
            0.5,
            tl.where(
                code == 2,
                1.0,
                tl.where(
                    code == 3,
                    1.5,
                    tl.where(
                        code == 4,
                        2.0,
                        tl.where(code == 5, 3.0, tl.where(code == 6, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    diff = ax_s - mag * sc
    sse = tl.sum(diff * diff, axis=0)
    return nib, sse


@triton.jit
def _quant_v32_group_col(vals):
    """Dynamic per-channel 32-token OCP E8M0 + 2-candidate SSE search + ties-even E2M1."""
    amax = tl.max(tl.abs(vals), axis=0)
    bits = amax.to(tl.int32, bitcast=True)
    exp_bits = (bits >> 23) & 0xFF
    e0 = tl.where((amax > 0.0) & (exp_bits >= 3), exp_bits - 2, 1)
    e0 = tl.minimum(tl.maximum(e0, 1), 254)
    sc0 = (e0 << 23).to(tl.float32, bitcast=True)
    inv0 = 1.0 / sc0
    n0, sse0 = _e2m1_encode_and_err(vals, inv0[None, :], sc0[None, :])

    e1 = tl.minimum(e0 + 1, 254)
    sc1 = (e1 << 23).to(tl.float32, bitcast=True)
    inv1 = 1.0 / sc1
    n1, sse1 = _e2m1_encode_and_err(vals, inv1[None, :], sc1[None, :])

    pick1 = (sse1 < sse0) & (amax > 0.0)
    nib = tl.where(amax[None, :] > 0.0, tl.where(pick1[None, :], n1, n0), 0)
    exp_out = tl.where(amax > 0.0, tl.where(pick1, e1, e0), 127).to(tl.uint8)
    return nib, exp_out


@triton.jit(do_not_specialize=["valid_reqs", "num_blocks", "bt_stride", "max_bt_cols", "v_src_tok_stride"])
def _flush_v_dynamic_mxfp4_groups_kernel(
    cu_q_ptr,
    seq_lens_ptr,
    bt_ptr,
    prev_tslots_ptr,
    tail_v_ptr,
    v_bf16_ptr,
    v_cache_u8_ptr,
    v_scale_u8_ptr,
    valid_reqs,
    num_blocks,
    bt_stride,
    max_bt_cols,
    tail_slot_stride,
    tail_tok_stride,
    tail_h_stride,
    v_src_tok_stride,
    v_src_h_stride,
    vc_blk_stride,
    vc_h_stride,
    vc_db_stride,
    vc_tok_stride,
    vs_blk_stride,
    vs_h_stride,
    vs_db_stride,
    vs_tb_stride,
    vs_di_stride,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TAIL_TOKENS: tl.constexpr,
    GROUPS_PER_PROG: tl.constexpr = 4,
):
    r = tl.program_id(0)
    g_base = tl.program_id(1) * GROUPS_PER_PROG
    if r >= valid_reqs:
        return

    q0 = tl.load(cu_q_ptr + r)
    q1 = tl.load(cu_q_ptr + r + 1)
    q_len = q1 - q0
    if q_len <= 0:
        return
    L = tl.load(seq_lens_ptr + r)
    if L < 32:
        return
    q_start = tl.maximum(0, L - q_len)
    g_start = q_start // 32
    g_end = L // 32
    if g_start + g_base >= g_end:
        return

    t_in32 = tl.arange(0, 32)
    j = tl.arange(0, D // 2)
    c_even = j * 2
    c_odd = c_even + 1
    d_blk64 = j // 32
    byte_in32 = j % 32
    db16_e = c_even // 16
    di16_e = c_even % 16
    db16_o = c_odd // 16
    di16_o = c_odd % 16
    bt_row = bt_ptr + r.to(tl.int64) * bt_stride
    prev_ts_cached = tl.load(prev_tslots_ptr + r).to(tl.int64)

    for g_step in range(0, GROUPS_PER_PROG):
        g_off = g_base + g_step
        g = g_start + g_off
        if g < g_end:
            g_tok0 = g * 32
            blk_col = g_tok0 // BLOCK_SIZE
            if blk_col < max_bt_cols:
                pblk = tl.load(bt_row + blk_col).to(tl.int64)
                if pblk >= 0 and pblk < num_blocks:
                    g_in_blk = (g_tok0 - blk_col * BLOCK_SIZE) // 32
                    need_prev_tail = (g_off == 0) and (q_start > g_tok0)
                    if (not need_prev_tail) or (prev_ts_cached > 0):
                        tok_pos = g_tok0 + t_in32
                        tok_in_blk = g_in_blk * 32 + t_in32
                        from_cur = tok_pos >= q_start
                        from_tail = tok_pos < q_start
                        cur_tok_idx = tl.maximum(0, tok_pos - q_start).to(tl.int64) + q0.to(tl.int64)
                        if TAIL_TOKENS % 32 == 0:
                            tail_tok0 = g_tok0 % TAIL_TOKENS
                            tail_tok_idx = (tail_tok0 + t_in32).to(tl.int64)
                        else:
                            tail_tok_idx = (tok_pos % TAIL_TOKENS).to(tl.int64)
                        t_blk64 = g_in_blk // 2
                        t_pair = g_in_blk % 2

                        for kv_h in tl.static_range(H_KV):
                            base_s = v_bf16_ptr + cur_tok_idx[:, None] * v_src_tok_stride + kv_h * v_src_h_stride
                            base_t = tail_v_ptr + prev_ts_cached * tail_slot_stride + tail_tok_idx[:, None] * tail_tok_stride + kv_h * tail_h_stride
                            vs_base = pblk * vs_blk_stride + kv_h * vs_h_stride + t_blk64.to(tl.int64) * vs_tb_stride + t_pair.to(tl.int64)
                            if D % 64 == 0:
                                j32 = tl.arange(0, 32)
                                c64_base = tl.arange(0, 64)
                                vc_tok_base = pblk * vc_blk_stride + kv_h * vc_h_stride + (g_in_blk * 32).to(tl.int64) * vc_tok_stride + t_in32[:, None].to(tl.int64) * vc_tok_stride + j32[None, :]
                                for d_blk in tl.static_range(D // 64):
                                    c64 = d_blk * 64 + c64_base
                                    v_cur = tl.load(base_s + c64[None, :], mask=from_cur[:, None], other=0.0).to(tl.float32)
                                    if need_prev_tail:
                                        v_tail = tl.load(base_t + c64[None, :], mask=from_tail[:, None], other=0.0).to(tl.float32)
                                        v_half = tl.where(from_cur[:, None], v_cur, v_tail)
                                    else:
                                        v_half = v_cur
                                    v_even, v_odd = tl.split(tl.reshape(v_half, (32, 32, 2)))
                                    nib_e, exp_e = _quant_v32_group_col(v_even)
                                    nib_o, exp_o = _quant_v32_group_col(v_odd)
                                    packed = (nib_e | (nib_o << 4)).to(tl.uint8)
                                    tl.store(v_cache_u8_ptr + vc_tok_base + d_blk * vc_db_stride, packed)
                                    c_e = d_blk * 64 + j32 * 2
                                    c_o = c_e + 1
                                    db16_e_h = c_e // 16
                                    di16_e_h = c_e % 16
                                    db16_o_h = c_o // 16
                                    di16_o_h = c_o % 16
                                    tl.store(v_scale_u8_ptr + vs_base + db16_e_h.to(tl.int64) * vs_db_stride + di16_e_h.to(tl.int64) * vs_di_stride, exp_e)
                                    tl.store(v_scale_u8_ptr + vs_base + db16_o_h.to(tl.int64) * vs_db_stride + di16_o_h.to(tl.int64) * vs_di_stride, exp_o)
                            else:
                                ve_cur = tl.load(base_s + c_even[None, :], mask=from_cur[:, None], other=0.0).to(tl.float32)
                                vo_cur = tl.load(base_s + c_odd[None, :], mask=from_cur[:, None], other=0.0).to(tl.float32)
                                if need_prev_tail:
                                    ve_tail = tl.load(base_t + c_even[None, :], mask=from_tail[:, None], other=0.0).to(tl.float32)
                                    vo_tail = tl.load(base_t + c_odd[None, :], mask=from_tail[:, None], other=0.0).to(tl.float32)
                                    v_even = tl.where(from_cur[:, None], ve_cur, ve_tail)
                                    v_odd = tl.where(from_cur[:, None], vo_cur, vo_tail)
                                else:
                                    v_even = ve_cur
                                    v_odd = vo_cur
                                nib_e, exp_e = _quant_v32_group_col(v_even)
                                nib_o, exp_o = _quant_v32_group_col(v_odd)
                                packed = (nib_e | (nib_o << 4)).to(tl.uint8)
                                vc_offs = (
                                    pblk * vc_blk_stride
                                    + kv_h * vc_h_stride
                                    + d_blk64[None, :].to(tl.int64) * vc_db_stride
                                    + tok_in_blk[:, None].to(tl.int64) * vc_tok_stride
                                    + byte_in32[None, :]
                                )
                                tl.store(v_cache_u8_ptr + vc_offs, packed)
                                tl.store(v_scale_u8_ptr + vs_base + db16_e.to(tl.int64) * vs_db_stride + di16_e.to(tl.int64) * vs_di_stride, exp_e)
                                tl.store(v_scale_u8_ptr + vs_base + db16_o.to(tl.int64) * vs_db_stride + di16_o.to(tl.int64) * vs_di_stride, exp_o)


@triton.jit(
    do_not_specialize=[
        "valid_reqs",
        "num_blocks",
        "bt_stride",
        "max_bt_cols",
        "tail_slot_stride",
        "tail_tok_stride",
        "kc_blk_stride",
        "kc_db_stride",
        "kc_tok_stride",
        "vc_blk_stride",
        "vc_db_stride",
        "vc_tok_stride",
        "ks_blk_stride",
        "ks_tb_stride",
        "ks_db_stride",
        "ks_ti_stride",
        "vs_blk_stride",
        "vs_db_stride",
        "vs_tb_stride",
        "vs_di_stride",
        "rot_r_stride",
    ]
)
def _c4_decode_backfill_only_kernel(
    cu_q_ptr,
    seq_lens_ptr,
    bt_ptr,
    prev_tslots_ptr,
    cur_tslots_ptr,
    tail_k_ptr,
    tail_v_ptr,
    k_fp4_ptr,
    v_fp4_ptr,
    k_scale_ptr,
    v_scale_ptr,
    rot_t_ptr,
    valid_reqs,
    num_blocks,
    bt_stride,
    max_bt_cols,
    tail_slot_stride,
    tail_tok_stride,
    kc_blk_stride,
    kc_db_stride,
    kc_tok_stride,
    vc_blk_stride,
    vc_db_stride,
    vc_tok_stride,
    ks_blk_stride,
    ks_tb_stride,
    ks_db_stride,
    ks_ti_stride,
    vs_blk_stride,
    vs_db_stride,
    vs_tb_stride,
    vs_di_stride,
    rot_r_stride,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TAIL_TOKENS: tl.constexpr,
):
    """Rare-path MXFP4->BF16 tail backfill (runs ONLY when prev_ts == 0 and cur_ts > 0)."""
    r = tl.program_id(0)
    if r >= valid_reqs:
        return
    prev_ts = tl.load(prev_tslots_ptr + r)
    if prev_ts > 0:
        return
    cur_ts = tl.load(cur_tslots_ptr + r).to(tl.int64)
    if cur_ts <= 0:
        return
    q0 = tl.load(cu_q_ptr + r)
    q1 = tl.load(cu_q_ptr + r + 1)
    q_len = q1 - q0
    if q_len <= 0 or q_len >= TAIL_TOKENS:
        return
    L = tl.load(seq_lens_ptr + r)
    if L <= 0:
        return
    q_start = tl.maximum(0, L - q_len)
    if q_start <= 0:
        return
    need_lo = tl.maximum(0, L - TAIL_TOKENS)
    need_hi = q_start
    if need_lo >= need_hi:
        return

    j2 = tl.arange(0, D // 2)
    c_e2 = j2 * 2
    c_o2 = c_e2 + 1
    db64_2 = j2 // 32
    bi32_2 = j2 % 32
    ksp_2 = (j2 // 16) % 2
    db16_e2 = c_e2 // 16
    di16_e2 = c_e2 % 16
    db16_o2 = c_o2 // 16
    di16_o2 = c_o2 % 16
    d_strip = tl.arange(0, 32)
    bt_row = bt_ptr + r.to(tl.int64) * bt_stride
    for pos in range(need_lo, need_hi):
        bc = pos // BLOCK_SIZE
        if bc < max_bt_cols:
            pb = tl.load(bt_row + bc).to(tl.int64)
            if pb >= 0 and pb < num_blocks:
                off = (pos - bc * BLOCK_SIZE).to(tl.int64)
                roff = (pos % TAIL_TOKENS).to(tl.int64)
                tb16 = off // 16
                ti16 = off % 16
                tb64 = off // 64
                tpair = (off % 64) // 32
                kb_off = pb * kc_blk_stride + db64_2.to(tl.int64) * kc_db_stride + off * kc_tok_stride + bi32_2.to(tl.int64)
                kp = tl.load(k_fp4_ptr + kb_off)
                ks_off = pb * ks_blk_stride + tb16 * ks_tb_stride + db64_2.to(tl.int64) * ks_db_stride + ti16 * ks_ti_stride + ksp_2.to(tl.int64)
                ke_u8 = tl.load(k_scale_ptr + ks_off).to(tl.int32)
                ksc = tl.where(ke_u8 == 0, 0.0, (ke_u8 << 23).to(tl.float32, bitcast=True))
                kr_e = _e2m1_decode_nibble(kp & 0xF) * ksc
                kr_o = _e2m1_decode_nibble((kp >> 4) & 0xF) * ksc
                dk_base = cur_ts * tail_slot_stride + roff * tail_tok_stride
                for d_base in tl.static_range(0, D, 32):
                    dout = d_base + d_strip
                    rt_e = tl.load(rot_t_ptr + c_e2[:, None].to(tl.int64) * rot_r_stride + dout[None, :].to(tl.int64)).to(tl.float32)
                    rt_o = tl.load(rot_t_ptr + c_o2[:, None].to(tl.int64) * rot_r_stride + dout[None, :].to(tl.int64)).to(tl.float32)
                    k_acc = tl.sum(kr_e[:, None] * rt_e + kr_o[:, None] * rt_o, axis=0)
                    tl.store(tail_k_ptr + dk_base + dout.to(tl.int64), k_acc.to(tl.bfloat16))
                vb_off = pb * vc_blk_stride + db64_2.to(tl.int64) * vc_db_stride + off * vc_tok_stride + bi32_2.to(tl.int64)
                vp = tl.load(v_fp4_ptr + vb_off)
                vs_b = pb * vs_blk_stride + tb64 * vs_tb_stride + tpair
                ve_u8 = tl.load(v_scale_ptr + vs_b + db16_e2.to(tl.int64) * vs_db_stride + di16_e2.to(tl.int64) * vs_di_stride).to(tl.int32)
                vo_u8 = tl.load(v_scale_ptr + vs_b + db16_o2.to(tl.int64) * vs_db_stride + di16_o2.to(tl.int64) * vs_di_stride).to(tl.int32)
                vsc_e = tl.where(ve_u8 == 0, 0.0, (ve_u8 << 23).to(tl.float32, bitcast=True))
                vsc_o = tl.where(vo_u8 == 0, 0.0, (vo_u8 << 23).to(tl.float32, bitcast=True))
                dv_base = cur_ts * tail_slot_stride + roff * tail_tok_stride
                tl.store(tail_v_ptr + dv_base + c_e2.to(tl.int64), (_e2m1_decode_nibble(vp & 0xF) * vsc_e).to(tl.bfloat16))
                tl.store(tail_v_ptr + dv_base + c_o2.to(tl.int64), (_e2m1_decode_nibble((vp >> 4) & 0xF) * vsc_o).to(tl.bfloat16))


@triton.jit(
    do_not_specialize=[
        "valid_reqs",
        "num_blocks",
        "bt_stride",
        "max_bt_cols",
        "k_src_tok_stride",
        "v_src_tok_stride",
        "tail_slot_stride",
        "tail_tok_stride",
        "vc_blk_stride",
        "vc_db_stride",
        "vc_tok_stride",
        "vs_blk_stride",
        "vs_db_stride",
        "vs_tb_stride",
        "vs_di_stride",
    ]
)
def _c4_decode_side_state_fused_kernel(
    cu_q_ptr,
    seq_lens_ptr,
    bt_ptr,
    prev_tslots_ptr,
    cur_tslots_ptr,
    k_bf16_ptr,
    v_bf16_ptr,
    k_center_ptr,
    tail_k_ptr,
    tail_v_ptr,
    v_fp4_ptr,
    v_scale_ptr,
    valid_reqs,
    num_blocks,
    bt_stride,
    max_bt_cols,
    k_src_tok_stride,
    v_src_tok_stride,
    tail_slot_stride,
    tail_tok_stride,
    vc_blk_stride,
    vc_db_stride,
    vc_tok_stride,
    vs_blk_stride,
    vs_db_stride,
    vs_tb_stride,
    vs_di_stride,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TAIL_TOKENS: tl.constexpr,
    HAS_K_CENTER: tl.constexpr = False,
    BLOCK_Q: tl.constexpr = 8,
):
    """Lean uniform-decode (q_len <= 16, H_KV=1, BF16) side-state update.

    Rare prev_ts==0 MXFP4 backfill runs in _c4_decode_backfill_only_kernel before this kernel
    so hot-path UB/register pressure stays minimal.
    """
    r = tl.program_id(0)
    if r >= valid_reqs:
        return
    q0 = tl.load(cu_q_ptr + r)
    q1 = tl.load(cu_q_ptr + r + 1)
    q_len = q1 - q0
    if q_len <= 0:
        return
    L = tl.load(seq_lens_ptr + r)
    if L <= 0:
        return

    q_start = tl.maximum(0, L - q_len)
    prev_ts = tl.load(prev_tslots_ptr + r).to(tl.int64)
    cur_ts = tl.load(cur_tslots_ptr + r).to(tl.int64)

    # --- Step B: dynamic 32-token V-group MXFP4 flush (at most 1 group when q_len <= 16) ---
    if L >= 32:
        g_start = q_start // 32
        g_end = L // 32
        if g_end > g_start:
            g_tok0 = g_start * 32
            blk_col = g_tok0 // BLOCK_SIZE
            if blk_col < max_bt_cols:
                pblk = tl.load(bt_ptr + r.to(tl.int64) * bt_stride + blk_col).to(tl.int64)
                if pblk >= 0 and pblk < num_blocks:
                    need_prev_tail = q_start > g_tok0
                    if (not need_prev_tail) or (prev_ts > 0):
                        g_in_blk = (g_tok0 - blk_col * BLOCK_SIZE) // 32
                        t_in32 = tl.arange(0, 32)
                        tok_pos = g_tok0 + t_in32
                        tok_in_blk = g_in_blk * 32 + t_in32
                        from_cur = tok_pos >= q_start
                        from_tail = tok_pos < q_start
                        cur_tok_idx = tl.maximum(0, tok_pos - q_start).to(tl.int64) + q0.to(tl.int64)
                        if TAIL_TOKENS % 32 == 0:
                            tail_tok0 = g_tok0 % TAIL_TOKENS
                            tail_tok_idx = (tail_tok0 + t_in32).to(tl.int64)
                        else:
                            tail_tok_idx = (tok_pos % TAIL_TOKENS).to(tl.int64)

                        t_blk64 = g_in_blk // 2
                        t_pair = g_in_blk % 2
                        vs_base = pblk * vs_blk_stride + t_blk64.to(tl.int64) * vs_tb_stride + t_pair.to(tl.int64)
                        base_s = v_bf16_ptr + cur_tok_idx[:, None] * v_src_tok_stride
                        base_t = tail_v_ptr + prev_ts * tail_slot_stride + tail_tok_idx[:, None] * tail_tok_stride

                        if D % 64 == 0:
                            j32 = tl.arange(0, 32)
                            c64_base = tl.arange(0, 64)
                            vc_tok_base = pblk * vc_blk_stride + (g_in_blk * 32).to(tl.int64) * vc_tok_stride + t_in32[:, None].to(tl.int64) * vc_tok_stride + j32[None, :]
                            for d_blk in tl.static_range(D // 64):
                                c64 = d_blk * 64 + c64_base
                                v_cur = tl.load(base_s + c64[None, :], mask=from_cur[:, None], other=0.0).to(tl.float32)
                                if need_prev_tail:
                                    v_tail = tl.load(base_t + c64[None, :], mask=from_tail[:, None], other=0.0).to(tl.float32)
                                    v_half = tl.where(from_cur[:, None], v_cur, v_tail)
                                else:
                                    v_half = v_cur
                                v_even, v_odd = tl.split(tl.reshape(v_half, (32, 32, 2)))
                                nib_e, exp_e = _quant_v32_group_col(v_even)
                                nib_o, exp_o = _quant_v32_group_col(v_odd)
                                packed = (nib_e | (nib_o << 4)).to(tl.uint8)
                                tl.store(v_fp4_ptr + vc_tok_base + d_blk * vc_db_stride, packed)
                                c_e = d_blk * 64 + j32 * 2
                                c_o = c_e + 1
                                db16_e = c_e // 16
                                di16_e = c_e % 16
                                db16_o = c_o // 16
                                di16_o = c_o % 16
                                tl.store(v_scale_ptr + vs_base + db16_e.to(tl.int64) * vs_db_stride + di16_e.to(tl.int64) * vs_di_stride, exp_e)
                                tl.store(v_scale_ptr + vs_base + db16_o.to(tl.int64) * vs_db_stride + di16_o.to(tl.int64) * vs_di_stride, exp_o)
                        else:
                            j = tl.arange(0, D // 2)
                            c_even = j * 2
                            c_odd = c_even + 1
                            d_blk64 = j // 32
                            byte_in32 = j % 32
                            db16_e = c_even // 16
                            di16_e = c_even % 16
                            db16_o = c_odd // 16
                            di16_o = c_odd % 16

                            ve_cur = tl.load(base_s + c_even[None, :], mask=from_cur[:, None], other=0.0).to(tl.float32)
                            vo_cur = tl.load(base_s + c_odd[None, :], mask=from_cur[:, None], other=0.0).to(tl.float32)
                            if need_prev_tail:
                                ve_tail = tl.load(base_t + c_even[None, :], mask=from_tail[:, None], other=0.0).to(tl.float32)
                                vo_tail = tl.load(base_t + c_odd[None, :], mask=from_tail[:, None], other=0.0).to(tl.float32)
                                v_even = tl.where(from_cur[:, None], ve_cur, ve_tail)
                                v_odd = tl.where(from_cur[:, None], vo_cur, vo_tail)
                            else:
                                v_even = ve_cur
                                v_odd = vo_cur

                            nib_e, exp_e = _quant_v32_group_col(v_even)
                            nib_o, exp_o = _quant_v32_group_col(v_odd)
                            packed = (nib_e | (nib_o << 4)).to(tl.uint8)
                            vc_offs = (
                                pblk * vc_blk_stride
                                + d_blk64[None, :].to(tl.int64) * vc_db_stride
                                + tok_in_blk[:, None].to(tl.int64) * vc_tok_stride
                                + byte_in32[None, :]
                            )
                            tl.store(v_fp4_ptr + vc_offs, packed)
                            tl.store(v_scale_ptr + vs_base + db16_e.to(tl.int64) * vs_db_stride + di16_e.to(tl.int64) * vs_di_stride, exp_e)
                            tl.store(v_scale_ptr + vs_base + db16_o.to(tl.int64) * vs_db_stride + di16_o.to(tl.int64) * vs_di_stride, exp_o)

    # --- Step C: contiguous BF16->BF16 ring carry-over when cur_ts != prev_ts and prev_ts > 0 ---
    if cur_ts > 0 and cur_ts != prev_ts and prev_ts > 0 and q_len < TAIL_TOKENS and L > 0 and q_start > 0:
        need_lo = tl.maximum(0, L - TAIL_TOKENS)
        need_hi = q_start
        if need_lo < need_hi:
            d_offs_c = tl.arange(0, D)
            if TAIL_TOKENS % 2 == 0 and TAIL_TOKENS <= 256:
                HALF_T: tl.constexpr = TAIL_TOKENS // 2
                c0 = tl.arange(0, HALF_T)
                for half_i in tl.static_range(2):
                    slot_v = half_i * HALF_T + c0
                    src_off = prev_ts * tail_slot_stride + slot_v[:, None].to(tl.int64) * tail_tok_stride + d_offs_c[None, :]
                    dst_off = cur_ts * tail_slot_stride + slot_v[:, None].to(tl.int64) * tail_tok_stride + d_offs_c[None, :]
                    tl.store(tail_k_ptr + dst_off, tl.load(tail_k_ptr + src_off))
                    tl.store(tail_v_ptr + dst_off, tl.load(tail_v_ptr + src_off))
            else:
                BLOCK_COPY: tl.constexpr = 16
                c_offs = tl.arange(0, BLOCK_COPY)
                pos0 = need_lo
                while pos0 < need_hi:
                    pos_v = pos0 + c_offs
                    p_mask = pos_v < need_hi
                    ring_offs = (pos_v % TAIL_TOKENS).to(tl.int64)
                    src_off = prev_ts * tail_slot_stride + ring_offs[:, None] * tail_tok_stride + d_offs_c[None, :]
                    dst_off = cur_ts * tail_slot_stride + ring_offs[:, None] * tail_tok_stride + d_offs_c[None, :]
                    kv = tl.load(tail_k_ptr + src_off, mask=p_mask[:, None], other=0)
                    vv = tl.load(tail_v_ptr + src_off, mask=p_mask[:, None], other=0)
                    tl.store(tail_k_ptr + dst_off, kv, mask=p_mask[:, None])
                    tl.store(tail_v_ptr + dst_off, vv, mask=p_mask[:, None])
                    pos0 += BLOCK_COPY

    # --- Step D: vectorized 2D (BLOCK_Q, D) scatter of current step's sliding-tail BF16 tokens ---
    F_eff = tl.maximum(0, L - TAIL_TOKENS)
    d_offs = tl.arange(0, D)
    j_vec = tl.arange(0, BLOCK_Q)
    t_vec = q0 + j_vec
    pos_vec = L - q_len + j_vec
    valid_tok = (j_vec < q_len) & (pos_vec >= 0) & (pos_vec < L)
    want_tail = valid_tok & (L > 0) & (pos_vec >= F_eff) & (cur_ts > 0)
    kb = tl.load(k_bf16_ptr + t_vec[:, None].to(tl.int64) * k_src_tok_stride + d_offs[None, :], mask=want_tail[:, None], other=0)
    if HAS_K_CENTER:
        kc = tl.load(k_center_ptr + d_offs)
        kb = (kb.to(tl.float32) - kc[None, :].to(tl.float32)).to(tl.bfloat16)
    vb = tl.load(v_bf16_ptr + t_vec[:, None].to(tl.int64) * v_src_tok_stride + d_offs[None, :], mask=want_tail[:, None], other=0)
    if cur_ts > 0 and L > 0:
        roff = (pos_vec % TAIL_TOKENS).to(tl.int64)
        tk_offs = cur_ts * tail_slot_stride + roff[:, None] * tail_tok_stride + d_offs[None, :]
        tl.store(tail_k_ptr + tk_offs, kb, mask=want_tail[:, None])
        tl.store(tail_v_ptr + tk_offs, vb, mask=want_tail[:, None])
        dual_prev = (q_start > 0) and (prev_ts > 0) and (prev_ts != cur_ts)
        if dual_prev:
            prev_col = (q_start - 1) // BLOCK_SIZE
            want_dual = want_tail & ((pos_vec // BLOCK_SIZE) == prev_col)
            pk_offs = prev_ts * tail_slot_stride + roff[:, None] * tail_tok_stride + d_offs[None, :]
            tl.store(tail_k_ptr + pk_offs, kb, mask=want_dual[:, None])
            tl.store(tail_v_ptr + pk_offs, vb, mask=want_dual[:, None])


@triton.jit(
    do_not_specialize=[
        "valid_reqs",
        "q_len_req",
        "win_val",
        "st_b_stride",
        "st_m_stride",
        "qfa_lse_stride",
        "p_b_stride",
        "p_m_stride",
        "alpha_b_stride",
        "lse_b_stride",
    ]
)
def _c4_tail_softmax_lse_kernel(
    cu_q_ptr,
    seq_lens_ptr,
    cur_tslots_ptr,
    scores_st_ptr,
    qfa_lse_ptr,
    p_st_ptr,
    alpha_fp4_ptr,
    lse_total_ptr,
    valid_reqs,
    q_len_req,
    win_val,
    st_b_stride,
    st_m_stride,
    qfa_lse_stride,
    p_b_stride,
    p_m_stride,
    alpha_b_stride,
    lse_b_stride,
    softmax_scale,
    H_Q: tl.constexpr,
    TAIL_TOKENS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_ST: tl.constexpr,
    BLOCK_M: tl.constexpr = 64,
    SINGLE_PASS: tl.constexpr = False,
):
    """Merge BF16 ring scores with the native FP4 log-sum-exp."""
    r = tl.program_id(0)
    if r >= valid_reqs:
        return
    L = tl.load(seq_lens_ptr + r)
    q0 = tl.load(cu_q_ptr + r)
    q1 = tl.load(cu_q_ptr + r + 1)
    q_len = q1 - q0
    r64 = r.to(tl.int64)
    c_st = tl.arange(0, BLOCK_ST)
    is_tail_col = c_st < TAIL_TOKENS

    tslot = tl.load(cur_tslots_ptr + r)
    F_eff = tl.maximum(0, L - TAIL_TOKENS)
    rem = F_eff % TAIL_TOKENS
    pos_of_tail = F_eff + ((c_st - rem + TAIL_TOKENS) % TAIL_TOKENS)

    if SINGLE_PASS:
        M_tot = q_len_req * H_Q
        m_v = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_v < M_tot
        q_idx_m = m_v // H_Q
        hh_m = m_v % H_Q
        valid_tok_m = m_mask & (L > 0) & (q_len > 0) & (q_idx_m < q_len)
        m64 = m_v.to(tl.int64)
        alpha_offs_m = r64 * alpha_b_stride + m64
        lse_offs_m = r64 * lse_b_stride + m64
        p_base_m = p_st_ptr + r64 * p_b_stride + m64[:, None] * p_m_stride + c_st[None, :]
        col_mask_m = m_mask[:, None] & (c_st[None, :] < TAIL_TOKENS)

        t_m = q0 + q_idx_m
        p_t_m = L - q_len + q_idx_m
        win_lo_m = tl.where(win_val == 0, 0, tl.maximum(0, p_t_m - win_val + 1))
        fp4_lo_m = win_lo_m
        fp4_hi_m = tl.minimum(p_t_m + 1, F_eff)
        want_fp4_m = valid_tok_m & (fp4_lo_m < fp4_hi_m)
        lse_qm = tl.load(qfa_lse_ptr + hh_m.to(tl.int64) * qfa_lse_stride + t_m, mask=want_fp4_m, other=-float("inf"))
        valid_qm = want_fp4_m & (lse_qm > -3.402823e38)
        m_fp4_m = tl.where(valid_qm, lse_qm, -float("inf"))

        tail_lo_m = tl.maximum(win_lo_m, F_eff)
        tail_hi_m = p_t_m + 1
        has_tm = valid_tok_m & (L > 0) & (p_t_m >= F_eff) & (tail_lo_m < tail_hi_m) & (tslot > 0)
        st_mask_m = has_tm[:, None] & is_tail_col[None, :] & (pos_of_tail[None, :] >= tail_lo_m[:, None]) & (pos_of_tail[None, :] < tail_hi_m[:, None])

        sc_raw_m = tl.load(
            scores_st_ptr + r64 * st_b_stride + m64[:, None] * st_m_stride + c_st[None, :],
            mask=st_mask_m,
            other=-float("inf"),
        ).to(tl.float32)
        sc_m = tl.where(st_mask_m, sc_raw_m * softmax_scale, -float("inf"))
        m_st_m = tl.max(sc_m, axis=1)
        m_global_m = tl.maximum(m_fp4_m, m_st_m)
        m_safe_m = tl.where(m_global_m > -3.402823e38, m_global_m, 0.0)
        w_fp4_m = tl.where(valid_qm, tl.exp(m_fp4_m - m_safe_m), 0.0)
        p_f32_m = tl.where(st_mask_m, tl.exp(sc_m - m_safe_m[:, None]), 0.0)
        l_total_m = w_fp4_m + tl.sum(p_f32_m, axis=1)
        valid_lm = valid_tok_m & (l_total_m > 0.0)
        l_safe_m = tl.where(valid_lm, l_total_m, 1.0)
        inv_lm = tl.where(valid_lm, 1.0 / l_safe_m, 0.0)
        alpha_fp4_m = tl.where(valid_lm, w_fp4_m * inv_lm, 0.0)
        lse_total_m = tl.where(valid_lm, m_safe_m + tl.log(l_safe_m), -float("inf"))
        tl.store(p_base_m, (p_f32_m * inv_lm[:, None]).to(p_st_ptr.dtype.element_ty), mask=col_mask_m)
        tl.store(alpha_fp4_ptr + alpha_offs_m, alpha_fp4_m, mask=m_mask)
        tl.store(lse_total_ptr + lse_offs_m, lse_total_m, mask=m_mask)
        return

    h = tl.arange(0, BLOCK_H)
    h_mask = h < H_Q
    col_mask = h_mask[:, None] & (c_st[None, :] < TAIL_TOKENS)
    for q_idx in range(q_len_req):
        row_offs = (q_idx * H_Q + h).to(tl.int64)
        alpha_offs = r64 * alpha_b_stride + row_offs
        lse_offs = r64 * lse_b_stride + row_offs
        p_base = p_st_ptr + r64 * p_b_stride + row_offs[:, None] * p_m_stride + c_st[None, :]
        if L <= 0 or q_len <= 0 or q_idx >= q_len:
            tl.store(p_base, 0.0, mask=col_mask)
            tl.store(alpha_fp4_ptr + alpha_offs, 0.0, mask=h_mask)
            tl.store(lse_total_ptr + lse_offs, -float("inf"), mask=h_mask)
        else:
            t = q0 + q_idx
            p_t = L - q_len + q_idx
            win_lo = 0 if win_val == 0 else tl.maximum(0, p_t - win_val + 1)
            fp4_lo = win_lo
            fp4_hi = tl.minimum(p_t + 1, F_eff)
            if fp4_lo < fp4_hi:
                lse_q = tl.load(qfa_lse_ptr + h.to(tl.int64) * qfa_lse_stride + t, mask=h_mask, other=-float("inf"))
                valid_q = h_mask & (lse_q > -3.402823e38)
                m_fp4 = tl.where(valid_q, lse_q, -float("inf"))
            else:
                valid_q = h_mask & False
                m_fp4 = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)

            tail_lo = tl.maximum(win_lo, F_eff)
            tail_hi = p_t + 1
            has_t = (L > 0) and (p_t >= F_eff) and (tail_lo < tail_hi) and (tslot > 0)
            st_mask = is_tail_col & (pos_of_tail >= tail_lo) & (pos_of_tail < tail_hi) if has_t else (c_st < 0)
            if has_t:
                sc_raw = tl.load(
                    scores_st_ptr + r64 * st_b_stride + row_offs[:, None] * st_m_stride + c_st[None, :],
                    mask=h_mask[:, None] & st_mask[None, :],
                    other=-float("inf"),
                ).to(tl.float32)
                sc = tl.where(st_mask[None, :], sc_raw * softmax_scale, -float("inf"))
                m_st = tl.max(sc, axis=1)
                m_global = tl.maximum(m_fp4, m_st)
                m_safe = tl.where(m_global > -3.402823e38, m_global, 0.0)
                w_fp4 = tl.where(valid_q, tl.exp(m_fp4 - m_safe), 0.0)
                p_f32 = tl.where(h_mask[:, None] & st_mask[None, :], tl.exp(sc - m_safe[:, None]), 0.0)
                l_total = w_fp4 + tl.sum(p_f32, axis=1)
                valid_l = h_mask & (l_total > 0.0)
                l_safe = tl.where(valid_l, l_total, 1.0)
                inv_l = tl.where(valid_l, 1.0 / l_safe, 0.0)
                alpha_fp4 = tl.where(valid_l, w_fp4 * inv_l, 0.0)
                lse_total = tl.where(valid_l, m_safe + tl.log(l_safe), -float("inf"))
                tl.store(p_base, (p_f32 * inv_l[:, None]).to(p_st_ptr.dtype.element_ty), mask=col_mask)
            else:
                alpha_fp4 = tl.where(valid_q, 1.0, 0.0)
                lse_total = tl.where(valid_q, m_fp4, -float("inf"))
                tl.store(p_base, 0.0, mask=col_mask)
            tl.store(alpha_fp4_ptr + alpha_offs, alpha_fp4, mask=h_mask)
            tl.store(lse_total_ptr + lse_offs, lse_total, mask=h_mask)


@triton.jit(
    do_not_specialize=[
        "valid_reqs",
        "q_len_req",
        "qfa_out_stride",
        "q_bf16_stride",
        "out_stride",
    ]
)
def _c4_tail_merge_epilogue_kernel(
    qfa_out_ptr,
    out_st_ptr,
    alpha_fp4_ptr,
    lse_total_ptr,
    q_bf16_ptr,
    sink_key_ptr,
    out_ptr,
    valid_reqs,
    q_len_req,
    qfa_out_stride,
    q_bf16_stride,
    out_stride,
    softmax_scale,
    H_Q: tl.constexpr,
    D: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_M: tl.constexpr = 32,
    IS_CONTIG: tl.constexpr = False,
):
    """Flattened BLOCK_M-row epilogue: out = (alpha_fp4 * qfa_out + out_st) * sigmoid(lse_total - q.sk)."""
    total_rows = valid_reqs * q_len_req * H_Q
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = row < total_rows
    rd_mask = r_mask[:, None]
    row64 = row.to(tl.int64)
    d = tl.arange(0, D)

    if IS_CONTIG:
        t_offs = row64[:, None] * D + d[None, :]
        qfa_offs = t_offs
        q_offs = t_offs
        out_offs = t_offs
    else:
        t = (row // H_Q).to(tl.int64)
        hh = (row % H_Q).to(tl.int64)
        qfa_offs = t[:, None] * qfa_out_stride + hh[:, None] * D + d[None, :]
        q_offs = t[:, None] * q_bf16_stride + hh[:, None] * D + d[None, :]
        out_offs = t[:, None] * out_stride + hh[:, None] * D + d[None, :]

    st_offs = row64[:, None] * D + d[None, :]
    alpha = tl.load(alpha_fp4_ptr + row64, mask=r_mask, other=0.0)
    out = tl.load(out_st_ptr + st_offs, mask=rd_mask, other=0.0).to(tl.float32)
    qfa_mask = (r_mask & (alpha > 0.0))[:, None]
    qfa_o = tl.load(qfa_out_ptr + qfa_offs, mask=qfa_mask, other=0.0).to(tl.float32)
    out = out + qfa_o * alpha[:, None]
    if HAS_SINK:
        sk = tl.load(sink_key_ptr + d).to(tl.float32)
        lse_tot = tl.load(lse_total_ptr + row64, mask=r_mask, other=-float("inf"))
        q_bf16 = tl.load(q_bf16_ptr + q_offs, mask=rd_mask, other=0.0).to(tl.float32)
        s_logit = tl.sum(q_bf16 * sk[None, :], axis=1) * softmax_scale
        factor = tl.where(r_mask & (lse_tot > -3.402823e38), tl.sigmoid(lse_tot - s_logit), 0.0)
        out = out * factor[:, None]
    tl.store(out_ptr + out_offs, out.to(out_ptr.dtype.element_ty), mask=rd_mask)


@triton.jit
def _online_softmax_update(
    m_i,
    l_i,
    acc_o,
    q_f32,
    k_f32,
    v_f32,
    k_mask,
    softmax_scale,
    GROUP: tl.constexpr,
    H_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    h_mask,
):
    scores = tl.sum(q_f32[:, None, :] * k_f32[None, :, :], axis=2) * softmax_scale
    scores = tl.where(k_mask[None, :], scores, -float("inf"))
    m_ij = tl.max(scores, axis=1)
    m_new = tl.maximum(m_i, m_ij)
    m_new_safe = tl.where(m_new > -3.402823e38, m_new, 0.0)
    alpha = tl.where(m_i > -3.402823e38, tl.exp(m_i - m_new_safe), 0.0)
    p = tl.where(k_mask[None, :], tl.exp(scores - m_new_safe[:, None]), 0.0)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    v_t = tl.trans(v_f32)
    pv = tl.sum(p[:, None, :] * v_t[None, :, :], axis=2)
    acc_o = acc_o * alpha[:, None] + pv
    m_i = m_new
    return m_i, l_i, acc_o


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_qfa_reqs",
        "valid_reqs",
        "win_val",
        "qfa_out_stride",
        "qfa_lse_stride",
        "q_bf16_stride",
        "out_stride",
    ]
)
def _c4_bf16_tail_merge_kernel(
    cu_q_ptr,
    seq_lens_ptr,
    cur_tslots_ptr,
    qfa_out_ptr,
    qfa_lse_ptr,
    q_bf16_ptr,
    tail_k_ptr,
    tail_v_ptr,
    sink_key_ptr,
    out_ptr,
    num_tokens,
    num_qfa_reqs,
    valid_reqs,
    win_val,
    qfa_out_stride,
    qfa_lse_stride,
    q_bf16_stride,
    out_stride,
    tail_slot_stride,
    tail_tok_stride,
    softmax_scale,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    TAIL_TOKENS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    t = tl.program_id(0)
    if t >= num_tokens:
        return

    # Binary search largest r in [0, num_qfa_reqs - 1] with cu_q[r] <= t.
    lo_r = 0
    hi_r = num_qfa_reqs - 1
    while lo_r < hi_r:
        mid = (lo_r + hi_r + 1) >> 1
        if tl.load(cu_q_ptr + mid) <= t:
            lo_r = mid
        else:
            hi_r = mid - 1
    r = lo_r

    h = tl.arange(0, BLOCK_H)
    d = tl.arange(0, D)
    h_mask = h < H_Q
    hd_mask = h_mask[:, None]

    if r >= valid_reqs:
        tl.store(out_ptr + t.to(tl.int64) * out_stride + h[:, None] * D + d[None, :], 0.0, mask=hd_mask)
        return
    L = tl.load(seq_lens_ptr + r)
    if L <= 0:
        tl.store(out_ptr + t.to(tl.int64) * out_stride + h[:, None] * D + d[None, :], 0.0, mask=hd_mask)
        return

    q0 = tl.load(cu_q_ptr + r)
    q1 = tl.load(cu_q_ptr + r + 1)
    q_len = q1 - q0
    p_t = L - q_len + (t - q0)
    F_eff = tl.maximum(0, L - TAIL_TOKENS)
    win_lo = 0 if win_val == 0 else tl.maximum(0, p_t - win_val + 1)

    fp4_lo = win_lo
    fp4_hi = tl.minimum(p_t + 1, F_eff)
    has_fp4 = fp4_lo < fp4_hi

    if has_fp4:
        lse_q = tl.load(qfa_lse_ptr + h.to(tl.int64) * qfa_lse_stride + t, mask=h_mask, other=-float("inf"))
        out_q = tl.load(
            qfa_out_ptr + t.to(tl.int64) * qfa_out_stride + h[:, None] * D + d[None, :],
            mask=hd_mask,
            other=0.0,
        ).to(tl.float32)
        valid_q = h_mask & (lse_q > -3.402823e38)
        m_i = tl.where(valid_q, lse_q, -float("inf"))
        l_i = tl.where(valid_q, 1.0, 0.0)
        acc_o = tl.where(valid_q[:, None], out_q, 0.0)
    else:
        m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc_o = tl.zeros((BLOCK_H, D), dtype=tl.float32)

    q_bf16 = tl.load(
        q_bf16_ptr + t.to(tl.int64) * q_bf16_stride + h[:, None] * D + d[None, :],
        mask=hd_mask,
        other=0.0,
    ).to(tl.float32)

    need_tail = (L > 0) and (p_t >= F_eff)

    GROUP: tl.constexpr = H_Q // H_KV

    if need_tail:
        tslot = tl.load(cur_tslots_ptr + r).to(tl.int64)
        tail_lo = tl.maximum(win_lo, F_eff)
        tail_hi = p_t + 1

        for kv_h in tl.static_range(H_KV):
            h_grp_mask = h_mask & ((h // GROUP) == kv_h)
            if H_KV == 1:
                q_sub = q_bf16
                m_sub = m_i
                l_sub = l_i
                acc_sub = acc_o
            else:
                q_sub = tl.where(h_grp_mask[:, None], q_bf16, 0.0)
                m_sub = tl.where(h_grp_mask, m_i, -float("inf"))
                l_sub = tl.where(h_grp_mask, l_i, 0.0)
                acc_sub = tl.where(h_grp_mask[:, None], acc_o, 0.0)

            if tslot > 0 and tail_lo < tail_hi:
                n0 = (tail_lo // BLOCK_N) * BLOCK_N
                while n0 < tail_hi:
                    n_offs = n0 + tl.arange(0, BLOCK_N)
                    n_mask = (n_offs >= tail_lo) & (n_offs < tail_hi)
                    ring_offs = (n_offs % TAIL_TOKENS).to(tl.int64)
                    t_offs = tslot * tail_slot_stride + ring_offs[:, None] * tail_tok_stride + kv_h * D + d[None, :]
                    k_t = tl.load(tail_k_ptr + t_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                    v_t = tl.load(tail_v_ptr + t_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                    m_sub, l_sub, acc_sub = _online_softmax_update(
                        m_sub, l_sub, acc_sub, q_sub, k_t, v_t, n_mask, softmax_scale, GROUP, H_Q, BLOCK_H, BLOCK_N, D, h_mask
                    )
                    n0 += BLOCK_N

            if H_KV == 1:
                m_i = m_sub
                l_i = l_sub
                acc_o = acc_sub
            else:
                m_i = tl.where(h_grp_mask, m_sub, m_i)
                l_i = tl.where(h_grp_mask, l_sub, l_i)
                acc_o = tl.where(h_grp_mask[:, None], acc_sub, acc_o)

    valid_l = h_mask & (l_i > 0.0)
    l_safe = tl.where(valid_l, l_i, 1.0)
    out = tl.where(valid_l[:, None], acc_o / l_safe[:, None], 0.0)
    if HAS_SINK:
        lse_m = tl.where(valid_l, m_i + tl.log(l_safe), -float("inf"))
        kv_h_idx = tl.where(h_mask, h // GROUP, 0).to(tl.int64)
        sk = tl.load(sink_key_ptr + kv_h_idx[:, None] * D + d[None, :], mask=hd_mask, other=0.0).to(tl.float32)
        s_logit = tl.sum(q_bf16 * sk, axis=1) * softmax_scale
        factor = tl.sigmoid(lse_m - s_logit)
        out = out * factor[:, None]

    tl.store(
        out_ptr + t.to(tl.int64) * out_stride + h[:, None] * D + d[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=hd_mask,
    )


@triton.jit(
    do_not_specialize=[
        "n_tok",
        "q_tok0",
        "p_tok0",
        "L",
        "F_eff",
        "win_val",
        "qfa_lse_stride",
        "sc_m_stride",
        "p_m_stride",
    ]
)
def _c4_prefill_range_softmax_lse_kernel(
    slot_ptr,
    scores_ptr,
    qfa_lse_ptr,
    p_out_ptr,
    alpha_prev_ptr,
    lse_out_ptr,
    n_tok,
    q_tok0,
    p_tok0,
    L,
    F_eff,
    win_val,
    qfa_lse_stride,
    sc_m_stride,
    p_m_stride,
    softmax_scale,
    H_Q: tl.constexpr,
    TAIL_TOKENS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_LEN: tl.constexpr,
    BLOCK_M: tl.constexpr = 64,
):
    """Flattened 2D vectorized online softmax + LSE merge for Prefill Cube Tail."""
    total_rows = n_tok * H_Q
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = row < total_rows
    row64 = row.to(tl.int64)
    i_v = row // H_Q
    h_v = row % H_Q
    t_v = q_tok0 + i_v
    p_t_v = p_tok0 + i_v
    slot = tl.load(slot_ptr)
    c_k = tl.arange(0, BLOCK_K)
    k_col_mask = r_mask[:, None] & (c_k[None, :] < K_LEN)

    win_lo_v = tl.where(win_val == 0, 0, tl.maximum(0, p_t_v - win_val + 1))
    fp4_lo_v = win_lo_v
    fp4_hi_v = tl.minimum(p_t_v + 1, F_eff)
    want_fp4_v = r_mask & (fp4_lo_v < fp4_hi_v)

    lse_q = tl.load(
        qfa_lse_ptr + h_v.to(tl.int64) * qfa_lse_stride + t_v.to(tl.int64),
        mask=want_fp4_v,
        other=-float("inf"),
    )
    valid_prev = want_fp4_v & (lse_q > -3.402823e38)
    m_prev = tl.where(valid_prev, lse_q, -float("inf"))

    rem = F_eff % TAIL_TOKENS
    pos_of_c = F_eff + ((c_k - rem + TAIL_TOKENS) % TAIL_TOKENS)
    tail_lo_v = tl.maximum(win_lo_v, F_eff)
    tail_hi_v = p_t_v + 1
    has_row_k = r_mask & (slot > 0) & (L > 0) & (p_t_v >= F_eff) & (tail_lo_v < tail_hi_v)
    k_mask = (
        has_row_k[:, None]
        & (c_k[None, :] < TAIL_TOKENS)
        & (pos_of_c[None, :] >= tail_lo_v[:, None])
        & (pos_of_c[None, :] < tail_hi_v[:, None])
    )

    sc_raw = tl.load(
        scores_ptr + row64[:, None] * sc_m_stride + c_k[None, :],
        mask=k_mask,
        other=-float("inf"),
    ).to(tl.float32)
    sc = tl.where(k_mask, sc_raw * softmax_scale, -float("inf"))
    m_k = tl.max(sc, axis=1)
    m_global = tl.maximum(m_prev, m_k)
    m_safe = tl.where(m_global > -3.402823e38, m_global, 0.0)
    w_prev = tl.where(valid_prev, tl.exp(m_prev - m_safe), 0.0)
    p_k_f32 = tl.where(k_mask, tl.exp(sc - m_safe[:, None]), 0.0)
    l_total = w_prev + tl.sum(p_k_f32, axis=1)
    valid_l = r_mask & (l_total > 0.0)
    l_safe = tl.where(valid_l, l_total, 1.0)
    inv_l = tl.where(valid_l, 1.0 / l_safe, 0.0)
    alpha_prev = tl.where(valid_l, w_prev * inv_l, 0.0)
    lse_out = tl.where(valid_l, m_safe + tl.log(l_safe), -float("inf"))

    p_base = p_out_ptr + row64[:, None] * p_m_stride + c_k[None, :]
    tl.store(p_base, (p_k_f32 * inv_l[:, None]).to(p_out_ptr.dtype.element_ty), mask=k_col_mask)
    tl.store(alpha_prev_ptr + row64, alpha_prev, mask=r_mask)
    tl.store(lse_out_ptr + row64, lse_out, mask=r_mask)


@triton.jit(
    do_not_specialize=[
        "n_tok",
        "q_tok0",
        "qfa_out_stride",
        "q_bf16_stride",
        "out_stride",
    ]
)
def _c4_prefill_merge_update_kernel(
    qfa_out_ptr,
    out_k_ptr,
    alpha_prev_ptr,
    lse_cur_ptr,
    q_bf16_ptr,
    sink_key_ptr,
    out_ptr,
    n_tok,
    q_tok0,
    qfa_out_stride,
    q_bf16_stride,
    out_stride,
    softmax_scale,
    H_Q: tl.constexpr,
    D: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_M: tl.constexpr = 64,
    IS_CONTIG: tl.constexpr = False,
):
    """Flattened BLOCK_M-row vectorized merge update for Prefill Cube Tail."""
    total_rows = n_tok * H_Q
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = row < total_rows
    rd_mask = r_mask[:, None]
    row64 = row.to(tl.int64)
    d = tl.arange(0, D)

    i_v = row // H_Q
    t_v = q_tok0 + i_v
    if IS_CONTIG:
        t_flat = q_tok0.to(tl.int64) * H_Q + row64
        g_offs = t_flat[:, None] * D + d[None, :]
        qfa_offs = g_offs
        q_offs = g_offs
        out_offs = g_offs
    else:
        h_v = (row % H_Q).to(tl.int64)
        t64_v = t_v.to(tl.int64)
        qfa_offs = t64_v[:, None] * qfa_out_stride + h_v[:, None] * D + d[None, :]
        q_offs = t64_v[:, None] * q_bf16_stride + h_v[:, None] * D + d[None, :]
        out_offs = t64_v[:, None] * out_stride + h_v[:, None] * D + d[None, :]

    k_offs = row64[:, None] * D + d[None, :]
    alpha = tl.load(alpha_prev_ptr + row64, mask=r_mask, other=0.0)
    out_k = tl.load(out_k_ptr + k_offs, mask=rd_mask, other=0.0).to(tl.float32)
    need_prev = r_mask & (alpha > 0.0)
    out_prev = tl.load(qfa_out_ptr + qfa_offs, mask=need_prev[:, None], other=0.0).to(tl.float32)
    out = out_k + out_prev * alpha[:, None]

    if HAS_SINK:
        sk = tl.load(sink_key_ptr + d).to(tl.float32)
        do_sink = r_mask
        lse_c = tl.load(lse_cur_ptr + row64, mask=do_sink, other=-float("inf"))
        q_bf16 = tl.load(q_bf16_ptr + q_offs, mask=do_sink[:, None], other=0.0).to(tl.float32)
        s_logit = tl.sum(q_bf16 * sk[None, :], axis=1) * softmax_scale
        factor = tl.where(do_sink & (lse_c > -3.402823e38), tl.sigmoid(lse_c - s_logit), 0.0)
        out = tl.where(do_sink[:, None], out * factor[:, None], out)

    tl.store(out_ptr + out_offs, out.to(out_ptr.dtype.element_ty), mask=rd_mask)


@triton.jit(
    do_not_specialize=[
        "n_tok",
        "q_tok0",
        "qfa_out_stride",
        "qfa_lse_stride",
        "q_bf16_stride",
        "out_stride",
    ]
)
def _c4_fp4_only_epilogue_kernel(
    qfa_out_ptr,
    qfa_lse_ptr,
    q_bf16_ptr,
    sink_key_ptr,
    out_ptr,
    n_tok,
    q_tok0,
    qfa_out_stride,
    qfa_lse_stride,
    q_bf16_stride,
    out_stride,
    softmax_scale,
    H_Q: tl.constexpr,
    D: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Apply the learned sink logit to prefill rows entirely in the FP4 range."""
    i = tl.program_id(0)
    if i >= n_tok:
        return
    t = q_tok0 + i
    t64 = t.to(tl.int64)
    h = tl.arange(0, BLOCK_H)
    d = tl.arange(0, D)
    h_mask = h < H_Q
    hd_mask = h_mask[:, None]

    lse_q = tl.load(qfa_lse_ptr + h.to(tl.int64) * qfa_lse_stride + t, mask=h_mask, other=-float("inf"))
    valid_q = h_mask & (lse_q > -3.402823e38)
    out = tl.load(
        qfa_out_ptr + t64 * qfa_out_stride + h[:, None].to(tl.int64) * D + d[None, :],
        mask=valid_q[:, None],
        other=0.0,
    ).to(tl.float32)
    if HAS_SINK:
        q_bf16 = tl.load(
            q_bf16_ptr + t64 * q_bf16_stride + h[:, None].to(tl.int64) * D + d[None, :],
            mask=hd_mask,
            other=0.0,
        ).to(tl.float32)
        sk = tl.load(sink_key_ptr + d).to(tl.float32)
        s_logit = tl.sum(q_bf16 * sk[None, :], axis=1) * softmax_scale
        factor = tl.where(valid_q, tl.sigmoid(lse_q - s_logit), 0.0)
        out = out * factor[:, None]

    tl.store(
        out_ptr + t64 * out_stride + h[:, None].to(tl.int64) * D + d[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=hd_mask,
    )


@triton.jit
def _c4_pack_prefill_tail_kernel(
    q, k, v, cu_q, slots, q_pack, k_pack, v_pack,
    q_stride, slot_stride, tok_stride,
    ROWS: tl.constexpr, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, TILE: tl.constexpr,
):
    """Pack the last min(query length, ROWS) queries and each request's BF16 ring."""
    r = tl.program_id(1)
    tile = tl.program_id(0)
    d = tl.arange(0, D)
    if tile < T // TILE:
        t = tile * TILE + tl.arange(0, TILE)
        slot = tl.maximum(tl.load(slots + r), 0).to(tl.int64)
        src = slot * slot_stride + t[:, None] * tok_stride + d[None, :]
        dst = (r * T + t[:, None]) * D + d[None, :]
        tl.store(k_pack + dst, tl.load(k + src))
        tl.store(v_pack + dst, tl.load(v + src))
    else:
        row = (tile - T // TILE) * TILE + tl.arange(0, TILE)
        end = tl.load(cu_q + r + 1)
        start = tl.maximum(tl.load(cu_q + r), end - ROWS)
        pos = start + row // H
        src_q = pos[:, None].to(tl.int64) * q_stride + (row % H)[:, None] * D + d[None, :]
        dst_q = (r * ROWS * H + row[:, None]) * D + d[None, :]
        q_val = tl.load(q + src_q, mask=(pos < end)[:, None], other=0.0)
        tl.store(q_pack + dst_q, q_val, mask=(row < ROWS * H)[:, None])


@triton.jit
def _c4_batch_prefill_softmax_kernel(
    slots, scores, qfa_lse, prob, alpha, lse, cu_q, seq, win, lse_stride, scale,
    ROWS: tl.constexpr, T: tl.constexpr, H: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_K: tl.constexpr,
):
    r = tl.program_id(1)
    end = tl.load(cu_q + r + 1)
    start = tl.maximum(tl.load(cu_q + r), end - ROWS)
    count = end - start
    length = tl.load(seq + r)
    offset = r * ROWS * H
    _c4_prefill_range_softmax_lse_kernel(
        slots + r, scores + offset * T, qfa_lse, prob + offset * T, alpha + offset, lse + offset,
        count, start, length - count, length, tl.maximum(0, length - T), win, lse_stride, T, T, scale,
        H, T, BLOCK_H, BLOCK_K, T, 64,
    )


@triton.jit
def _c4_batch_prefill_merge_kernel(
    fp4, tail, alpha, lse, q, sk, out, cu_q, fp4_stride, q_stride, out_stride, scale,
    ROWS: tl.constexpr, H: tl.constexpr, D: tl.constexpr, HAS_SINK: tl.constexpr, BLOCK_H: tl.constexpr,
):
    r = tl.program_id(1)
    end = tl.load(cu_q + r + 1)
    start = tl.maximum(tl.load(cu_q + r), end - ROWS)
    offset = r * ROWS * H
    _c4_prefill_merge_update_kernel(
        fp4, tail + offset * D, alpha + offset, lse + offset, q, sk, out,
        end - start, start, fp4_stride, q_stride, out_stride, scale, H, D, HAS_SINK, BLOCK_H, 64, False,
    )


def _alloc_aligned_bf16_buffer(
    n_bytes: int,
    device: torch.device,
    alignment: int = _SIDE_ARENA_ALIGNMENT,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Allocate a zeroed buffer whose usable region starts at an aligned address.

    Returns ``(backing_ref, aligned_u8_view, aligned_reg_bytes)`` where
    ``aligned_reg_bytes`` is rounded up to ``alignment`` for Mooncake RDMA.
    """
    reg_bytes = _align_up(n_bytes, alignment)
    backing = torch.zeros((reg_bytes + alignment,), dtype=torch.uint8, device=device)
    base_ptr = backing.data_ptr()
    off = (-base_ptr) % alignment
    view = backing[off : off + reg_bytes]
    assert view.data_ptr() % alignment == 0
    return backing, view, reg_bytes


class _C4HybridSharedSideArena:
    """2 MiB-aligned BF16 tail arena shared across all C4 KV owners.

    Slot-major layout lets Mooncake transfer all layers of one tail
    with one contiguous RDMA read per request.
    """

    def __init__(
        self,
        layer_order: list[str],
        tail_cap: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        tail_tokens: int = 128,
    ) -> None:
        self.layer_order = list(layer_order)
        self.layer_to_idx = {name: i for i, name in enumerate(self.layer_order)}
        self.num_layers = len(self.layer_order)
        self.tail_cap = tail_cap
        self.tail_tokens = tail_tokens
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = device

        tail_slot_elems = 2 * tail_tokens * num_kv_heads * head_dim
        self.tail_slot_bytes = tail_slot_elems * 2
        self.tail_req_slot_bytes = self.num_layers * self.tail_slot_bytes
        tail_total_bytes = tail_cap * self.tail_req_slot_bytes
        self._tail_backing, tail_u8, self.tail_reg_bytes = _alloc_aligned_bf16_buffer(tail_total_bytes, device)
        self.tail_base_ptr = tail_u8.data_ptr()
        self.tail_arena = tail_u8[:tail_total_bytes].view(torch.bfloat16).view(
            tail_cap, self.num_layers, 2, tail_tokens, num_kv_heads, head_dim
        )

    def tail_views_for_layer(self, layer_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self.layer_to_idx[layer_name]
        return self.tail_arena[:, idx, 0], self.tail_arena[:, idx, 1]


def _is_npu_stream_capturing() -> bool:
    fn = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:
        return False


class _DeviceTailSlotAllocator:
    """Shared device-side LRU allocator for tail slots."""

    def __init__(
        self,
        num_blocks: int,
        tail_cap: int,
        block_size: int,
        device: torch.device,
        first_layer_id: int,
        first_cache_ptr: int,
    ) -> None:
        self.num_blocks = num_blocks
        self.tail_cap = tail_cap
        self.block_cap = max(2, triton.next_power_of_2(tail_cap))
        self.block_size = block_size
        self.device = device
        self.first_layer_id = first_layer_id
        self.first_cache_ptr = first_cache_ptr
        self._pin_lock = threading.Lock()
        self._send_tail_refs: dict[int, int] = {}
        self._recv_tail_refs: dict[int, int] = {}
        self.blk_to_slot = torch.full((num_blocks,), -1, dtype=torch.int32, device=device)
        self.slot_to_blk = torch.full((tail_cap,), -1, dtype=torch.int32, device=device)
        self.slot_stamp = torch.zeros((tail_cap,), dtype=torch.int32, device=device)
        self.slot_stamp[0] = _RESERVED_STAMP_SENTINEL
        self.step_counter = torch.zeros((1,), dtype=torch.int32, device=device)
        self._step_prev_tslots = torch.full((max(tail_cap, 256),), -1, dtype=torch.int32, device=device)
        self._step_cur_tslots = torch.full((max(tail_cap, 256),), -1, dtype=torch.int32, device=device)
        if device.type == "npu":
            self._pin_stream = torch.npu.Stream(device=device)
            self._alloc_done_event = torch.npu.Event()
            self._pin_done_event = torch.npu.Event()
            self._has_alloc_event = False
            self._pin_dirty = False
            self._pinned_val_t = torch.tensor([_PINNED_STAMP_SENTINEL], dtype=torch.int32, device=device)
            self._neg1_val_t = torch.tensor([-1], dtype=torch.int32, device=device)
            self._query_out_t = torch.empty((1,), dtype=torch.int32, device=device)
        else:
            self._pin_stream = None
            self._alloc_done_event = None
            self._pin_done_event = None
            self._has_alloc_event = False
            self._pin_dirty = False
            self._pinned_val_t = None
            self._neg1_val_t = None
            self._query_out_t = None

    def ensure_step_slot_buffers(self, num_reqs: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._step_prev_tslots.shape[0] < num_reqs:
            new_cap = max(num_reqs, self._step_prev_tslots.shape[0] * 2)
            self._step_prev_tslots = torch.full((new_cap,), -1, dtype=torch.int32, device=self.device)
            self._step_cur_tslots = torch.full((new_cap,), -1, dtype=torch.int32, device=self.device)
        return self._step_prev_tslots, self._step_cur_tslots

    def reset(self, first_cache_ptr: int) -> None:
        with self._pin_lock:
            self._send_tail_refs.clear()
            self._recv_tail_refs.clear()
            self.blk_to_slot.fill_(-1)
            self.slot_to_blk.fill_(-1)
            self.slot_stamp.zero_()
            self.slot_stamp[0] = _RESERVED_STAMP_SENTINEL
            self.step_counter.zero_()
            self.first_cache_ptr = first_cache_ptr
            self._has_alloc_event = False
            self._pin_dirty = False

    def _pin_slot_locked(
        self,
        slot: int,
        refs_a: dict[int, int],
        refs_b: dict[int, int],
        stamp_tensor: torch.Tensor,
    ) -> None:
        if slot <= 0:
            return
        refs_a[slot] = refs_a.get(slot, 0) + 1
        if self._pinned_val_t is not None:
            stamp_tensor[slot : slot + 1].copy_(self._pinned_val_t)
        else:
            stamp_tensor[slot] = _PINNED_STAMP_SENTINEL

    def _unpin_slot_locked_async(
        self,
        slot: int,
        refs_a: dict[int, int],
        refs_b: dict[int, int],
        stamp_tensor: torch.Tensor,
    ) -> None:
        if slot <= 0:
            return
        cur = refs_a.get(slot, 0)
        if cur <= 1:
            refs_a.pop(slot, None)
        else:
            refs_a[slot] = cur - 1
        if slot not in refs_a and slot not in refs_b:
            stamp_tensor[slot : slot + 1].copy_(self.step_counter)

    def query_and_pin_for_send(self, pblk_last: int) -> int:
        """Pin the tail of the last physical block for a remote read."""
        with self._pin_lock:
            if self._pin_stream is not None:
                with torch.npu.stream(self._pin_stream):
                    if self._has_alloc_event:
                        self._pin_stream.wait_event(self._alloc_done_event)
                    if 0 <= pblk_last < self.num_blocks:
                        self._query_out_t.copy_(self.blk_to_slot[pblk_last : pblk_last + 1])
                    else:
                        self._query_out_t.copy_(self._neg1_val_t)
                    cand_t = self._query_out_t.item()
                    ts = -1
                    if 0 < cand_t < self.tail_cap:
                        ts = int(cand_t)
                        self._pin_slot_locked(ts, self._send_tail_refs, self._recv_tail_refs, self.slot_stamp)
                    if ts > 0:
                        self._pin_done_event.record(self._pin_stream)
                        self._pin_dirty = True
                return ts

            ts = -1
            if 0 <= pblk_last < self.num_blocks:
                cand = int(self.blk_to_slot[pblk_last].item())
                if 0 < cand < self.tail_cap:
                    ts = cand
                    self._pin_slot_locked(ts, self._send_tail_refs, self._recv_tail_refs, self.slot_stamp)
            return ts

    def unpin_after_send(self, ts: int) -> None:
        """Release RDMA-send pins asynchronously with zero host sync."""
        with self._pin_lock:
            if ts <= 0:
                return
            if self._pin_stream is not None:
                with torch.npu.stream(self._pin_stream):
                    if self._has_alloc_event:
                        self._pin_stream.wait_event(self._alloc_done_event)
                    self._unpin_slot_locked_async(ts, self._send_tail_refs, self._recv_tail_refs, self.slot_stamp)
                    self._pin_done_event.record(self._pin_stream)
                    self._pin_dirty = True
                return
            self._unpin_slot_locked_async(ts, self._send_tail_refs, self._recv_tail_refs, self.slot_stamp)

    def _alloc_and_pin_one_locked(
        self,
        pblk: int,
        cap: int,
        blk_to_slot: torch.Tensor,
        slot_to_blk: torch.Tensor,
        slot_stamp: torch.Tensor,
        recv_refs: dict[int, int],
        send_refs: dict[int, int],
        label: str,
    ) -> int:
        if not (0 <= pblk < self.num_blocks):
            return -1
        existing = int(blk_to_slot[pblk].item())
        if 0 < existing < cap:
            self._pin_slot_locked(existing, recv_refs, send_refs, slot_stamp)
            return existing
        victim = int(torch.argmin(slot_stamp).item())
        victim_stamp = int(slot_stamp[victim].item())
        if victim <= 0 or victim >= cap or victim_stamp >= _PINNED_STAMP_SENTINEL:
            raise RuntimeError(
                f"C4 hybrid {label} pool exhausted (cap={cap}, victim={victim}, stamp={victim_stamp})."
            )
        old_blk = int(slot_to_blk[victim].item())
        if 0 <= old_blk < self.num_blocks:
            blk_to_slot[old_blk] = -1
        blk_to_slot[pblk] = victim
        slot_to_blk[victim] = pblk
        self._pin_slot_locked(victim, recv_refs, send_refs, slot_stamp)
        return victim

    def alloc_and_pin_for_recv_batch(self, items: list[int]) -> list[int]:
        """Allocate and pin the last-block slots in a single batch."""
        n = len(items)
        if n == 0:
            return []
        if self.device.type != "npu":
            out: list[int] = []
            with self._pin_lock:
                for pblk_last in items:
                    ts = self._alloc_and_pin_one_locked(
                        pblk_last, self.tail_cap, self.blk_to_slot, self.slot_to_blk,
                        self.slot_stamp, self._recv_tail_refs, self._send_tail_refs, "tail",
                    )
                    out.append(ts)
            return out

        req_cpu = torch.tensor(items, dtype=torch.int32)
        req_dev = req_cpu.to(self.device)
        out_dev = torch.empty((n,), dtype=torch.int32, device=self.device)
        with self._pin_lock:
            _alloc_and_pin_recv_batch_kernel[(1,)](
                req_dev,
                out_dev,
                self.blk_to_slot,
                self.slot_to_blk,
                self.slot_stamp,
                n,
                self.num_blocks,
                TAIL_CAP=self.tail_cap,
                BLOCK_CAP=self.block_cap,
                PINNED_SENTINEL=_PINNED_STAMP_SENTINEL,
                num_warps=4,
            )
            ts_list = out_dev.tolist()
            results: list[int] = []
            for ts_raw in ts_list:
                ts = int(ts_raw)
                if ts == -3:
                    raise RuntimeError(f"C4 hybrid tail pool exhausted (cap={self.tail_cap}).")
                if ts > 0:
                    self._recv_tail_refs[ts] = self._recv_tail_refs.get(ts, 0) + 1
                results.append(ts)
            return results

    def unpin_after_recv(self, ts: int) -> None:
        """Release RDMA-recv pins asynchronously on the main stream with zero host sync."""
        with self._pin_lock:
            if ts <= 0:
                return
            self._unpin_slot_locked_async(ts, self._recv_tail_refs, self._send_tail_refs, self.slot_stamp)


class _DeviceTailKVBuffer:
    """Persistent per-layer BF16 sliding ring tail tensor addressed by device tail slots."""

    def __init__(
        self,
        tail_cap: int,
        tail_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        tail_k: torch.Tensor | None = None,
        tail_v: torch.Tensor | None = None,
    ) -> None:
        self.tail_cap = tail_cap
        self.tail_tokens = tail_tokens
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = device
        if tail_k is not None and tail_v is not None:
            self.tail_k = tail_k
            self.tail_v = tail_v
        else:
            self.tail_k = torch.zeros(
                (tail_cap, tail_tokens, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
            )
            self.tail_v = torch.zeros(
                (tail_cap, tail_tokens, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
            )


class AscendC4HybridMXFPMetadataBuilder(AscendC8MXFPMetadataBuilder):
    pass


class AscendC4HybridMXFPAttentionBackend(AscendC8MXFPAttentionBackend):
    @staticmethod
    def get_impl_cls() -> type[AscendC4HybridMXFPAttentionBackendImpl]:
        return AscendC4HybridMXFPAttentionBackendImpl

    @staticmethod
    def get_builder_cls() -> type[AscendC4HybridMXFPMetadataBuilder]:
        return AscendC4HybridMXFPMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int]:
        return [MXFP4_KERNEL_BLOCK_SIZE, 256]


class AscendC4HybridMXFPAttentionBackendImpl(AscendC8MXFPAttentionBackendImpl):
    is_c4_hybrid_kv: bool = True
    c4_hybrid_tail_tokens: int = 128

    def _tail_tokens(self, block_size: int = MXFP4_KERNEL_BLOCK_SIZE) -> int:
        t = int(getattr(self, "c4_hybrid_tail_tokens", 128))
        if not (32 <= t <= block_size and t % 32 == 0):
            raise ValueError(
                f"c4_hybrid_tail_tokens must be a multiple of 32 in [32, {block_size}], got {t}."
            )
        return t

    def _max_seqs(self) -> int:
        return max(int(getattr(self.vllm_config.scheduler_config, "max_num_seqs", 1)), 1)

    def _tail_cap(self) -> int:
        override_cap = getattr(self, "_override_tail_cap", None)
        if override_cap is not None:
            return max(2, int(override_cap))
        env_cap = os.environ.get("VLLM_ASCEND_C4_TAIL_CAP", "").strip()
        if env_cap:
            return max(16, int(env_cap))
        return max(self._max_seqs() * 2 + 16, 128)

    def _find_owner_layer_name(self) -> str | None:
        sfc = getattr(getattr(self.vllm_config, "compilation_config", None), "static_forward_context", None) or {}
        for name, layer in sfc.items():
            if getattr(layer, "impl", None) is self:
                return name
        return None

    def _get_or_create_shared_side_arena(
        self,
        device: torch.device,
        block_size: int = MXFP4_KERNEL_BLOCK_SIZE,
    ) -> tuple[_C4HybridSharedSideArena | None, str | None]:
        my_name = self._find_owner_layer_name()
        if my_name is None:
            return None, None
        sfc = self.vllm_config.compilation_config.static_forward_context
        owner_names = sorted(
            name
            for name, layer in sfc.items()
            if isinstance(getattr(layer, "impl", None), AscendC4HybridMXFPAttentionBackendImpl)
            and getattr(layer.impl, "kv_sharing_target_layer_name", None) is None
        )
        if not owner_names or my_name not in owner_names:
            return None, None
        tail_cap = self._tail_cap()
        tail_tokens = self._tail_tokens(block_size)
        arena = getattr(self.vllm_config, "_c4_shared_side_arena", None)
        if (
            arena is None
            or arena.device != device
            or arena.layer_order != owner_names
            or arena.tail_cap != tail_cap
            or arena.tail_tokens != tail_tokens
            or arena.block_size != block_size
            or arena.num_kv_heads != self.num_kv_heads
            or arena.head_dim != self.head_size
        ):
            arena = _C4HybridSharedSideArena(
                layer_order=owner_names,
                tail_cap=tail_cap,
                block_size=block_size,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_size,
                device=device,
                tail_tokens=tail_tokens,
            )
            setattr(self.vllm_config, "_c4_shared_side_arena", arena)
        return arena, my_name

    def preallocate_tail_buffer(
        self,
        device: torch.device,
        block_size: int = MXFP4_KERNEL_BLOCK_SIZE,
    ) -> _DeviceTailKVBuffer | None:
        """Pre-allocate the persistent BF16 tail before memory profiling."""
        if self.kv_sharing_target_layer_name is not None:
            return None
        tail_cap = self._tail_cap()
        tail_tokens = self._tail_tokens(block_size)
        arena, my_name = self._get_or_create_shared_side_arena(device=device, block_size=block_size)
        tbuf = getattr(self, "_tail_kv", None)
        if (
            tbuf is None
            or tbuf.device != device
            or tbuf.tail_cap != tail_cap
            or tbuf.tail_tokens != tail_tokens
            or tbuf.num_kv_heads != self.num_kv_heads
            or tbuf.head_dim != self.head_size
            or (arena is not None and tbuf.tail_k.data_ptr() != arena.tail_views_for_layer(my_name)[0].data_ptr())
        ):
            tk, tv = arena.tail_views_for_layer(my_name) if (arena is not None and my_name is not None) else (None, None)
            tbuf = _DeviceTailKVBuffer(
                tail_cap=tail_cap,
                tail_tokens=tail_tokens,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_size,
                device=device,
                tail_k=tk,
                tail_v=tv,
            )
            self._tail_kv = tbuf
        return tbuf

    def _ensure_tail_alloc_and_buffer(
        self,
        kv_cache: tuple[torch.Tensor, ...],
        owner_impl: "AscendC4HybridMXFPAttentionBackendImpl | None" = None,
    ) -> tuple[_DeviceTailSlotAllocator, _DeviceTailKVBuffer]:
        num_blocks = kv_cache[0].shape[0]
        block_size = kv_cache[0].shape[3]  # PA_NZ K: [P, H_kv, D//64, B, 32]
        device = kv_cache[0].device
        cache_ptr = kv_cache[0].data_ptr()
        tail_cap = self._tail_cap()

        store = getattr(self.vllm_config, "_c4_shared_tail_alloc", None)
        if store is None:
            store = {}
            setattr(self.vllm_config, "_c4_shared_tail_alloc", store)
        alloc_key = (device, num_blocks, block_size, tail_cap)
        alloc = store.get(alloc_key)
        if alloc is None:
            alloc = _DeviceTailSlotAllocator(
                num_blocks=num_blocks,
                tail_cap=tail_cap,
                block_size=block_size,
                device=device,
                first_layer_id=id(self),
                first_cache_ptr=cache_ptr,
            )
            store[alloc_key] = alloc
        elif id(self) == alloc.first_layer_id and cache_ptr != alloc.first_cache_ptr:
            alloc.reset(cache_ptr)

        tbuf_owner = owner_impl if owner_impl is not None else self
        tbuf = tbuf_owner.preallocate_tail_buffer(device=device, block_size=block_size)
        if tbuf is None:
            raise RuntimeError("C4 hybrid tail KV buffer owner must not be a KV-sharing layer.")
        return alloc, tbuf

    def _get_step_lengths_i32(
        self, attn_metadata: AscendMetadata, num_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
        step_cache = self._qfa_step_cache(attn_metadata)
        qsl_gpu = attn_metadata.query_start_loc_gpu
        seq_gpu = attn_metadata.seq_lens_gpu
        bt = attn_metadata.block_tables
        if qsl_gpu is None or seq_gpu is None or bt is None:
            raise RuntimeError(
                "AscendC4HybridMXFPAttentionBackendImpl requires query_start_loc_gpu, seq_lens_gpu, and block_tables."
            )
        # Length tensors are shared across HMA groups. Block IDs are not.
        cached = step_cache.get("c4_hybrid_step_lengths")
        if cached is None:
            from vllm_ascend.ops.triton.sink import cummax_clamp_1d_triton

            cu_q = cummax_clamp_1d_triton(qsl_gpu, num_tokens).to(torch.int32)
            seq_i32 = seq_gpu.to(torch.int32)
            step_cache["c4_hybrid_step_lengths"] = (cu_q, seq_i32)
        else:
            cu_q, seq_i32 = cached
        bt_i32 = bt.to(torch.int32)
        num_qfa_reqs = cu_q.shape[0] - 1
        valid_reqs = min(num_qfa_reqs, seq_i32.shape[0], bt_i32.shape[0])
        return cu_q, seq_i32, bt_i32, num_qfa_reqs, valid_reqs, bt_i32.shape[1]

    def _run_tail_alloc_once(
        self,
        attn_metadata: AscendMetadata,
        cu_q: torch.Tensor,
        seq_i32: torch.Tensor,
        bt_i32: torch.Tensor,
        num_qfa_reqs: int,
        valid_reqs: int,
        alloc: _DeviceTailSlotAllocator,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev_tslots, cur_tslots = alloc.ensure_step_slot_buffers(max(valid_reqs, 1))
        step_cache = self._qfa_step_cache(attn_metadata)
        done_key = ("c4_hybrid_tail_alloc_done", id(alloc))
        if done_key in step_cache:
            return prev_tslots, cur_tslots
        capturing = _is_npu_stream_capturing()
        use_pin_sync = (alloc._pin_stream is not None) and (not capturing)
        if use_pin_sync:
            with alloc._pin_lock:
                if alloc._pin_dirty:
                    torch.npu.current_stream(alloc.device).wait_event(alloc._pin_done_event)
                    alloc._pin_dirty = False
        # A single Mooncake transfer contains all C4 layers. Index it by
        # the Full group's last kernel page, independent of SWA page IDs.
        tail_bt = step_cache.get("c4_full_block_table", bt_i32)
        transfer = getattr(self.vllm_config, "kv_transfer_config", None)
        _update_tail_alloc_kernel[(1,)](
            cu_q,
            seq_i32,
            tail_bt,
            alloc.blk_to_slot,
            alloc.slot_to_blk,
            alloc.slot_stamp,
            alloc.step_counter,
            prev_tslots,
            cur_tslots,
            num_qfa_reqs,
            valid_reqs,
            alloc.num_blocks,
            tail_bt.stride(0),
            tail_bt.shape[1],
            BLOCK_SIZE=block_size,
            TAIL_CAP=alloc.tail_cap,
            BLOCK_CAP=alloc.block_cap,
            PINNED_SENTINEL=_PINNED_STAMP_SENTINEL,
            PRODUCER=getattr(transfer, "kv_role", None) == "kv_producer",
            num_warps=4,
        )
        if use_pin_sync:
            with alloc._pin_lock:
                alloc._alloc_done_event.record(torch.npu.current_stream(alloc.device))
                alloc._has_alloc_event = True
        step_cache[done_key] = True
        return prev_tslots, cur_tslots

    @staticmethod
    def _get_cached_sink_key(layer: AttentionLayer, sink_key: torch.Tensor) -> torch.Tensor:
        if sink_key.is_contiguous():
            return sink_key
        key = (
            sink_key.data_ptr(),
            sink_key._version,
            sink_key.shape,
            sink_key.stride(),
            sink_key.dtype,
            sink_key.device,
        )
        cached = getattr(layer, "_c4_cached_sk_in", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        sk_in = sink_key.contiguous()
        setattr(layer, "_c4_cached_sk_in", (key, sk_in))
        return sk_in

    def _forward_decode_tail_cube(
        self,
        q_act: torch.Tensor,
        qfa_out_t: torch.Tensor,
        qfa_lse_t: torch.Tensor,
        out_act: torch.Tensor,
        cu_q: torch.Tensor,
        seq_i32: torch.Tensor,
        cur_tslots: torch.Tensor,
        tail_buf: _DeviceTailKVBuffer,
        sk_in: torch.Tensor,
        has_sink: bool,
        valid_reqs: int,
        q_len_req: int,
        win_val: int,
        T: int,
        step_cache: dict,
    ) -> None:
        """Cube-accelerated BF16 Tail + pure-AIV 2D LSE merge for uniform Decode/MTP (H_KV=1)."""
        H_Q = self.num_heads
        D = self.head_size
        M = q_len_req * H_Q
        block_h = max(8, triton.next_power_of_2(H_Q))
        block_st = triton.next_power_of_2(T)
        slot_key = ("c4_tail_slots", cur_tslots.data_ptr(), valid_reqs)
        slots = step_cache.get(slot_key)
        if slots is None:
            slots = cur_tslots[:valid_reqs].clamp(min=0).to(torch.int64)
            step_cache[slot_key] = slots
        k_st = tail_buf.tail_k.squeeze(2).index_select(0, slots)
        v_st = tail_buf.tail_v.squeeze(2).index_select(0, slots)
        q_b = q_act.view(valid_reqs, M, D)
        scores_st = torch.bmm(q_b, k_st.transpose(1, 2))
        p_st = torch.empty((valid_reqs, M, T), dtype=q_act.dtype, device=q_act.device)
        alpha_fp4 = torch.empty((valid_reqs, M), dtype=torch.float32, device=q_act.device)
        lse_total = torch.empty((valid_reqs, M), dtype=torch.float32, device=q_act.device)
        block_m = max(16, triton.next_power_of_2(M))
        single_pass = (block_m <= 32 and block_st <= 256)
        block_m = min(block_m, 32)
        sm_grid = (valid_reqs, cdiv(M, block_m)) if single_pass else (valid_reqs, 1)
        _c4_tail_softmax_lse_kernel[sm_grid](
            cu_q,
            seq_i32,
            cur_tslots,
            scores_st,
            qfa_lse_t,
            p_st,
            alpha_fp4,
            lse_total,
            valid_reqs,
            q_len_req,
            win_val,
            scores_st.stride(0),
            scores_st.stride(1),
            qfa_lse_t.stride(0),
            p_st.stride(0),
            p_st.stride(1),
            alpha_fp4.stride(0),
            lse_total.stride(0),
            self.scale,
            H_Q=H_Q,
            TAIL_TOKENS=T,
            BLOCK_H=block_h,
            BLOCK_ST=block_st,
            BLOCK_M=block_m,
            SINGLE_PASS=single_pass,
            num_warps=4,
        )
        out_st = torch.bmm(p_st, v_st)
        total_rows = valid_reqs * q_len_req * H_Q
        is_contig = (
            qfa_out_t.stride(0) == H_Q * D
            and q_act.stride(0) == H_Q * D
            and out_act.stride(0) == H_Q * D
        )
        _c4_tail_merge_epilogue_kernel[(cdiv(total_rows, 16),)](
            qfa_out_t,
            out_st,
            alpha_fp4,
            lse_total,
            q_act,
            sk_in,
            out_act,
            valid_reqs,
            q_len_req,
            qfa_out_t.stride(0),
            q_act.stride(0),
            out_act.stride(0),
            self.scale,
            H_Q=H_Q,
            D=D,
            HAS_SINK=has_sink,
            BLOCK_H=block_h,
            BLOCK_M=16,
            IS_CONTIG=is_contig,
            num_warps=4,
        )
    def _forward_batched_prefill_tail(
        self,
        q_act: torch.Tensor,
        qfa_out_t: torch.Tensor,
        qfa_lse_t: torch.Tensor,
        out_act: torch.Tensor,
        cu_q: torch.Tensor,
        seq_i32: torch.Tensor,
        cur_tslots: torch.Tensor,
        tail_buf: _DeviceTailKVBuffer,
        sk_in: torch.Tensor,
        has_sink: bool,
        valid_reqs: int,
        num_tokens: int,
        max_q: int,
        win_val: int,
        T: int,
    ) -> None:
        """Batch the two matrix multiplies across requests with different query lengths."""
        heads, dim = self.num_heads, self.head_size
        rows = min(T, triton.next_power_of_2(max_q))
        block_h = max(8, triton.next_power_of_2(heads))
        q_pack = q_act.new_empty((valid_reqs, rows * heads, dim))
        k_pack = q_act.new_empty((valid_reqs, T, dim))
        v_pack = torch.empty_like(k_pack)
        tile = 16
        _c4_pack_prefill_tail_kernel[(T // tile + cdiv(rows * heads, tile), valid_reqs)](
            q_act, tail_buf.tail_k, tail_buf.tail_v, cu_q, cur_tslots, q_pack, k_pack, v_pack,
            q_act.stride(0), tail_buf.tail_k.stride(0), tail_buf.tail_k.stride(1),
            ROWS=rows, T=T, H=heads, D=dim, TILE=tile, num_warps=4,
        )
        scores = torch.bmm(q_pack, k_pack.transpose(1, 2))
        prob = torch.empty_like(scores)
        alpha = torch.empty((valid_reqs, rows * heads), device=q_act.device, dtype=torch.float32)
        lse = torch.empty_like(alpha)
        grid = (cdiv(rows * heads, 64), valid_reqs)
        _c4_batch_prefill_softmax_kernel[grid](
            cur_tslots, scores, qfa_lse_t, prob, alpha, lse, cu_q, seq_i32, win_val, qfa_lse_t.stride(0),
            self.scale, ROWS=rows, T=T, H=heads, BLOCK_H=block_h, BLOCK_K=triton.next_power_of_2(T), num_warps=4,
        )
        tail = torch.bmm(prob, v_pack)
        # Write the FP4 prefix in one launch. The merge below replaces all tail rows.
        if max_q > T:
            if has_sink:
                _c4_fp4_only_epilogue_kernel[(num_tokens,)](
                    qfa_out_t, qfa_lse_t, q_act, sk_in, out_act, num_tokens, 0,
                    qfa_out_t.stride(0), qfa_lse_t.stride(0), q_act.stride(0), out_act.stride(0), self.scale,
                    H_Q=heads, D=dim, HAS_SINK=True, BLOCK_H=block_h, num_warps=4,
                )
            else:
                out_act.copy_(qfa_out_t)
        _c4_batch_prefill_merge_kernel[grid](
            qfa_out_t, tail, alpha, lse, q_act, sk_in, out_act, cu_q,
            qfa_out_t.stride(0), q_act.stride(0), out_act.stride(0), self.scale,
            ROWS=rows, H=heads, D=dim, HAS_SINK=has_sink, BLOCK_H=block_h, num_warps=4,
        )

    def _forward_prefill_tail_cube(
        self,
        q_act: torch.Tensor,
        qfa_out_t: torch.Tensor,
        qfa_lse_t: torch.Tensor,
        out_act: torch.Tensor,
        actual_seq_lengths_q: list[int],
        seq_lens_list: list[int],
        cur_tslots: torch.Tensor,
        tail_buf: _DeviceTailKVBuffer,
        sk_in: torch.Tensor,
        has_sink: bool,
        valid_reqs: int,
        num_tokens: int,
        win_val: int,
        T: int,
    ) -> None:
        """Only the last T queries of a prefill chunk can see the BF16 ring."""
        H_Q = self.num_heads
        D = self.head_size
        block_h = max(8, triton.next_power_of_2(H_Q))
        block_t = max(16, triton.next_power_of_2(T))
        tail_k_3d = tail_buf.tail_k.squeeze(2)
        tail_v_3d = tail_buf.tail_v.squeeze(2)

        prev_q = 0
        for r in range(valid_reqs):
            raw_q1 = int(actual_seq_lengths_q[r])
            q1 = max(prev_q, min(num_tokens, raw_q1))
            q0 = prev_q
            prev_q = q1
            q_len_r = q1 - q0
            if q_len_r <= 0:
                continue
            L_r = int(seq_lens_list[r])
            if L_r <= 0:
                out_act[q0:q1].zero_()
                continue

            q_start = max(0, L_r - q_len_r)
            F_eff = max(0, L_r - T)
            t_tok_lo = min(q_len_r, max(0, F_eff - q_start))
            if t_tok_lo > 0:
                g0 = q0
                g1 = q0 + t_tok_lo
                n_fp4 = g1 - g0
                if has_sink:
                    _c4_fp4_only_epilogue_kernel[(n_fp4,)](
                        qfa_out_t,
                        qfa_lse_t,
                        q_act,
                        sk_in,
                        out_act,
                        n_fp4,
                        g0,
                        qfa_out_t.stride(0),
                        qfa_lse_t.stride(0),
                        q_act.stride(0),
                        out_act.stride(0),
                        self.scale,
                        H_Q=H_Q,
                        D=D,
                        HAS_SINK=True,
                        BLOCK_H=block_h,
                        num_warps=4,
                    )
                else:
                    out_act[g0:g1].copy_(qfa_out_t[g0:g1])

            # Stage 2: Tail attention for [t_tok_lo, q_len_r) (at most T tokens).
            if t_tok_lo < q_len_r:
                g0 = q0 + t_tok_lo
                n_t = q1 - g0
                t_idx = cur_tslots[r : r + 1].clamp(min=0).to(torch.int64)
                k_t = tail_k_3d.index_select(0, t_idx).squeeze(0)
                v_t = tail_v_3d.index_select(0, t_idx).squeeze(0)
                q_t = q_act[g0:q1].view(n_t * H_Q, D)
                sc_t = torch.mm(q_t, k_t.t())
                p_t = torch.empty((n_t * H_Q, T), dtype=q_act.dtype, device=q_act.device)
                alpha_t = torch.empty((n_t, H_Q), dtype=torch.float32, device=q_act.device)
                lse_t = torch.empty((n_t, H_Q), dtype=torch.float32, device=q_act.device)
                pf_t_contig = (
                    qfa_out_t.stride(0) == H_Q * D
                    and q_act.stride(0) == H_Q * D
                    and out_act.stride(0) == H_Q * D
                )
                _c4_prefill_range_softmax_lse_kernel[(cdiv(n_t * H_Q, 64),)](
                    cur_tslots[r : r + 1],
                    sc_t,
                    qfa_lse_t,
                    p_t,
                    alpha_t,
                    lse_t,
                    n_t,
                    g0,
                    q_start + t_tok_lo,
                    L_r,
                    F_eff,
                    win_val,
                    qfa_lse_t.stride(0),
                    sc_t.stride(0),
                    p_t.stride(0),
                    self.scale,
                    H_Q=H_Q,
                    TAIL_TOKENS=T,
                    BLOCK_H=block_h,
                    BLOCK_K=block_t,
                    K_LEN=T,
                    BLOCK_M=64,
                    num_warps=4,
                )
                out_t = torch.mm(p_t, v_t)
                _c4_prefill_merge_update_kernel[(cdiv(n_t * H_Q, 64),)](
                    qfa_out_t,
                    out_t,
                    alpha_t,
                    lse_t,
                    q_act,
                    sk_in,
                    out_act,
                    n_t,
                    g0,
                    qfa_out_t.stride(0),
                    q_act.stride(0),
                    out_act.stride(0),
                    self.scale,
                    H_Q=H_Q,
                    D=D,
                    HAS_SINK=has_sink,
                    BLOCK_H=block_h,
                    BLOCK_M=64,
                    IS_CONTIG=pf_t_contig,
                    num_warps=4,
                )

        if prev_q < num_tokens:
            out_act[prev_q:num_tokens].zero_()

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del output_scale, output_block_scale
        init_device_properties_triton()
        assert output is not None, "Output tensor must be provided."
        if attn_metadata is None:
            return output
        pc = getattr(self.vllm_config, "parallel_config", None)
        if pc is not None and (
            getattr(pc, "decode_context_parallel_size", 1) > 1
            or getattr(pc, "prefill_context_parallel_size", 1) > 1
        ):
            raise NotImplementedError("AscendC4HybridMXFPAttentionBackendImpl does not support DCP/PCP yet.")
        if not attn_metadata.causal:
            raise NotImplementedError("AscendC4HybridMXFPAttentionBackendImpl does not support non-causal attention.")

        num_tokens = attn_metadata.num_actual_tokens
        if num_tokens <= 0:
            return output

        from vllm_ascend.ops import mxfp4_ops

        q_act = query[:num_tokens].reshape(num_tokens, self.num_heads, self.head_size).contiguous()
        sink_key = self._qfa_sink_key(layer)
        record_attention_compute_start()

        k_fp4, v_fp4, k_scale, v_scale = kv_cache
        block_size = k_fp4.shape[3]
        num_blocks = k_fp4.shape[0]
        T = self._tail_tokens(block_size)
        W = self.sliding_window
        win_val = 0 if W is None else W
        max_seqlen_q = attn_metadata.max_query_len or num_tokens

        owner_layer = layer
        if self.kv_sharing_target_layer_name is not None:
            owner_layer = self.vllm_config.compilation_config.static_forward_context[
                self.kv_sharing_target_layer_name
            ]
        is_kv_owner = key is not None and value is not None and self.kv_sharing_target_layer_name is None

        if is_kv_owner:
            k_act = key[:num_tokens].reshape(num_tokens, self.num_kv_heads, self.head_size).contiguous()
            v_act = value[:num_tokens].reshape(num_tokens, self.num_kv_heads, self.head_size).contiguous()
            slots = attn_metadata.slot_mapping[:num_tokens]
            k_smooth = getattr(layer, "_mxfp4_k_smooth", None)
        else:
            kv_elems = num_tokens * self.num_kv_heads * self.head_size
            k_act = q_act.view(-1)[:kv_elems].view(num_tokens, self.num_kv_heads, self.head_size)
            v_act = k_act
            neg1_buf = getattr(self, "_neg1_slots_buf", None)
            if neg1_buf is None or neg1_buf.numel() < num_tokens:
                neg1_buf = torch.full((max(num_tokens, 32768),), -1, dtype=torch.int64, device=q_act.device)
                self._neg1_slots_buf = neg1_buf
            slots = neg1_buf[:num_tokens]
            k_smooth = None

        unit_recip = getattr(self, "_unit_v_recip_buf", None)
        if unit_recip is None or unit_recip.device != q_act.device:
            unit_recip = torch.ones((self.num_kv_heads, self.head_size), dtype=torch.bfloat16, device=q_act.device)
            self._unit_v_recip_buf = unit_recip

        use_n2tgd = (
            self.num_kv_heads > 1
            and self.num_heads % self.num_kv_heads == 0
            and (self.num_heads // self.num_kv_heads) * max_seqlen_q <= QFA_QSCALE_N2TGD_MAX_G_TIMES_QS
        )
        layout_q_descale = QFA_LAYOUT_N2TGD if use_n2tgd else QFA_LAYOUT_TND

        # Step 1: fused Hadamard Q rotation + Dual-Residual MXFP4 Q + (when own_kv) K smooth/search/PA_NZ scatter.
        qp, qs, qrp, qrs = mxfp4_ops.qkv_rotate_quant_cache(
            q_act,
            k_act,
            v_act,
            owner_layer._mxfp4_rot_bf16,
            unit_recip,
            slots,
            k_fp4,
            v_fp4,
            k_scale,
            v_scale,
            v_scales=None,
            v_rotation_t=None,
            k_smooth=k_smooth,
            n2tgd=use_n2tgd,
            cache_layout=mxfp4_ops.CACHE_LAYOUT_PA_NZ,
            page_tokens=block_size,
            num_pages=num_blocks,
            page_stride_bytes=k_fp4.stride(0),
            write_v_scale=False,
            k_scale_search=True,
            dual_residual_q=True,
        )

        # Step 2: device-side tail slot alloc + BF16 tail scatter + dynamic 32-token V page flush.
        alloc, tail_buf = self._ensure_tail_alloc_and_buffer(
            kv_cache, owner_impl=getattr(owner_layer, "impl", self)
        )
        cu_q, seq_i32, bt_i32, num_qfa_reqs, valid_reqs, max_bt_cols = self._get_step_lengths_i32(
            attn_metadata, num_tokens
        )
        prev_tslots, cur_tslots = self._run_tail_alloc_once(
            attn_metadata, cu_q, seq_i32, bt_i32, num_qfa_reqs, valid_reqs, alloc, block_size
        )

        if is_kv_owner:
            use_fused_ss = (
                os.environ.get("VLLM_ASCEND_C4_FUSE_DECODE_SIDE_STATE", "1").strip() != "0"
                and valid_reqs > 0
                and max_seqlen_q <= _MAX_IN_GRAPH_Q_LEN
                and self.num_kv_heads == 1
                and k_act.dtype == torch.bfloat16
                and v_act.dtype == torch.bfloat16
                and tail_buf.tail_k.dtype == torch.bfloat16
            )
            if use_fused_ss:
                row_elems = self.head_size
                k_center_raw = getattr(layer, "_c8_k_center", None) if self.enable_kv_center else None
                fuse_k_center = (
                    k_center_raw is not None
                    and k_center_raw.dtype == torch.bfloat16
                    and k_center_raw.numel() == row_elems
                )
                if fuse_k_center:
                    if k_center_raw.is_contiguous():
                        k_center_flat = k_center_raw.reshape(row_elems)
                    else:
                        kc_key = (
                            k_center_raw.data_ptr(),
                            k_center_raw._version,
                            k_center_raw.shape,
                            k_center_raw.stride(),
                        )
                        kc_cached = getattr(layer, "_c4_cached_k_center_flat", None)
                        if kc_cached is not None and kc_cached[0] == kc_key:
                            k_center_flat = kc_cached[1]
                        else:
                            k_center_flat = k_center_raw.reshape(row_elems).contiguous()
                            setattr(layer, "_c4_cached_k_center_flat", (kc_key, k_center_flat))
                    kc_arg = k_center_flat
                else:
                    kc_arg = k_act.reshape(num_tokens, row_elems)
                rot_t = getattr(owner_layer, "_mxfp4_rot_t_bf16", None)
                if rot_t is None or rot_t.device != owner_layer._mxfp4_rot_bf16.device:
                    rot_t = owner_layer._mxfp4_rot_bf16.transpose(0, 1).contiguous()
                    owner_layer._mxfp4_rot_t_bf16 = rot_t
                _c4_decode_backfill_only_kernel[(valid_reqs,)](
                    cu_q,
                    seq_i32,
                    bt_i32,
                    prev_tslots,
                    cur_tslots,
                    tail_buf.tail_k.squeeze(2),
                    tail_buf.tail_v.squeeze(2),
                    k_fp4,
                    v_fp4,
                    k_scale,
                    v_scale,
                    rot_t,
                    valid_reqs,
                    num_blocks,
                    bt_i32.stride(0),
                    max_bt_cols,
                    tail_buf.tail_k.stride(0),
                    tail_buf.tail_k.stride(1),
                    k_fp4.stride(0),
                    k_fp4.stride(2),
                    k_fp4.stride(3),
                    v_fp4.stride(0),
                    v_fp4.stride(2),
                    v_fp4.stride(3),
                    k_scale.stride(0),
                    k_scale.stride(2),
                    k_scale.stride(3),
                    k_scale.stride(4),
                    v_scale.stride(0),
                    v_scale.stride(2),
                    v_scale.stride(3),
                    v_scale.stride(4),
                    rot_t.stride(0),
                    D=self.head_size,
                    BLOCK_SIZE=block_size,
                    TAIL_TOKENS=T,
                    num_warps=4,
                )
                block_q = 8 if max_seqlen_q <= 8 else 16
                _c4_decode_side_state_fused_kernel[(valid_reqs,)](
                    cu_q,
                    seq_i32,
                    bt_i32,
                    prev_tslots,
                    cur_tslots,
                    k_act.reshape(num_tokens, row_elems),
                    v_act.reshape(num_tokens, row_elems),
                    kc_arg,
                    tail_buf.tail_k.squeeze(2),
                    tail_buf.tail_v.squeeze(2),
                    v_fp4,
                    v_scale,
                    valid_reqs,
                    num_blocks,
                    bt_i32.stride(0),
                    max_bt_cols,
                    k_act.stride(0),
                    v_act.stride(0),
                    tail_buf.tail_k.stride(0),
                    tail_buf.tail_k.stride(1),
                    v_fp4.stride(0),
                    v_fp4.stride(2),
                    v_fp4.stride(3),
                    v_scale.stride(0),
                    v_scale.stride(2),
                    v_scale.stride(3),
                    v_scale.stride(4),
                    D=self.head_size,
                    BLOCK_SIZE=block_size,
                    TAIL_TOKENS=T,
                    HAS_K_CENTER=fuse_k_center,
                    BLOCK_Q=block_q,
                    num_warps=4,
                )
                notify_kv_cache_written()

        if is_kv_owner and not use_fused_ss:
            # Step 2b: flush newly completed 32-token V groups BEFORE scattering into the ring tail
            # so any boundary token from the previous step is still intact in prev_tslots.
            # When q_len <= 32, g_end - g_start = L//32 - (L-q_len)//32 <= 1 always.
            max_new_g32 = 1 if max_seqlen_q <= MXFP4_GROUP_SIZE else (cdiv(max_seqlen_q, MXFP4_GROUP_SIZE) + 1)
            groups_per_prog = 1
            if valid_reqs > 0:
                _flush_v_dynamic_mxfp4_groups_kernel[(valid_reqs, cdiv(max_new_g32, groups_per_prog))](
                    cu_q,
                    seq_i32,
                    bt_i32,
                    prev_tslots,
                    tail_buf.tail_v,
                    v_act,
                    v_fp4,
                    v_scale,
                    valid_reqs,
                    num_blocks,
                    bt_i32.stride(0),
                    max_bt_cols,
                    tail_buf.tail_v.stride(0),
                    tail_buf.tail_v.stride(1),
                    tail_buf.tail_v.stride(2),
                    v_act.stride(0),
                    v_act.stride(1),
                    v_fp4.stride(0),
                    v_fp4.stride(1),
                    v_fp4.stride(2),
                    v_fp4.stride(3),
                    v_scale.stride(0),
                    v_scale.stride(1),
                    v_scale.stride(2),
                    v_scale.stride(3),
                    v_scale.stride(4),
                    H_KV=self.num_kv_heads,
                    D=self.head_size,
                    BLOCK_SIZE=block_size,
                    TAIL_TOKENS=T,
                    num_warps=4,
                )

            # Step 2c-1: carry over or backfill prior BF16 tail tokens on page-boundary crossing / prefix hit.
            if valid_reqs > 0:
                rot_t = getattr(owner_layer, "_mxfp4_rot_t_bf16", None)
                if rot_t is None or rot_t.device != owner_layer._mxfp4_rot_bf16.device:
                    rot_t = owner_layer._mxfp4_rot_bf16.transpose(0, 1).contiguous()
                    owner_layer._mxfp4_rot_t_bf16 = rot_t
                _copy_or_backfill_tail_kernel[(valid_reqs,)](
                    cu_q,
                    seq_i32,
                    bt_i32,
                    prev_tslots,
                    cur_tslots,
                    tail_buf.tail_k,
                    tail_buf.tail_v,
                    k_fp4,
                    v_fp4,
                    k_scale,
                    v_scale,
                    rot_t,
                    valid_reqs,
                    num_blocks,
                    bt_i32.stride(0),
                    max_bt_cols,
                    tail_buf.tail_k.stride(0),
                    tail_buf.tail_k.stride(1),
                    tail_buf.tail_k.stride(2),
                    k_fp4.stride(0),
                    k_fp4.stride(1),
                    k_fp4.stride(2),
                    k_fp4.stride(3),
                    v_fp4.stride(0),
                    v_fp4.stride(1),
                    v_fp4.stride(2),
                    v_fp4.stride(3),
                    k_scale.stride(0),
                    k_scale.stride(1),
                    k_scale.stride(2),
                    k_scale.stride(3),
                    k_scale.stride(4),
                    v_scale.stride(0),
                    v_scale.stride(1),
                    v_scale.stride(2),
                    v_scale.stride(3),
                    v_scale.stride(4),
                    rot_t.stride(0),
                    H_KV=self.num_kv_heads,
                    D=self.head_size,
                    BLOCK_SIZE=block_size,
                    TAIL_TOKENS=T,
                    num_warps=4,
                )

            # Step 2c-2: scatter current step's sliding-tail BF16 tokens.
            # Fuse k_act - _c8_k_center into the scatter kernel so only tail tokens pay it.
            row_elems = self.num_kv_heads * self.head_size
            k_center_raw = getattr(layer, "_c8_k_center", None) if self.enable_kv_center else None
            fuse_k_center = (
                k_center_raw is not None
                and k_act.dtype == torch.bfloat16
                and k_center_raw.dtype == torch.bfloat16
                and k_center_raw.numel() == row_elems
            )
            if fuse_k_center:
                if k_center_raw.is_contiguous():
                    k_center_flat = k_center_raw.reshape(row_elems)
                else:
                    kc_key = (
                        k_center_raw.data_ptr(),
                        k_center_raw._version,
                        k_center_raw.shape,
                        k_center_raw.stride(),
                    )
                    kc_cached = getattr(layer, "_c4_cached_k_center_flat", None)
                    if kc_cached is not None and kc_cached[0] == kc_key:
                        k_center_flat = kc_cached[1]
                    else:
                        k_center_flat = k_center_raw.reshape(row_elems).contiguous()
                        setattr(layer, "_c4_cached_k_center_flat", (kc_key, k_center_flat))
                kb_s = k_act.reshape(num_tokens, row_elems)
                vb_s = v_act.reshape(num_tokens, row_elems)
                kc_arg = k_center_flat
                tk_s = tail_buf.tail_k
                tv_s = tail_buf.tail_v
            else:
                if k_center_raw is not None:
                    k_bf16 = (k_act - k_center_raw).contiguous()
                else:
                    k_bf16 = k_act
                kb_s = k_bf16.view(torch.int16).reshape(num_tokens, -1)
                vb_s = v_act.view(torch.int16).reshape(num_tokens, -1)
                kc_arg = kb_s  # unused when HAS_K_CENTER=False
                tk_s = tail_buf.tail_k.view(torch.int16)
                tv_s = tail_buf.tail_v.view(torch.int16)

            _scatter_bf16_tail_kernel[(num_tokens,)](
                kb_s,
                vb_s,
                kc_arg,
                tk_s,
                tv_s,
                cu_q,
                seq_i32,
                prev_tslots,
                cur_tslots,
                num_tokens,
                num_qfa_reqs,
                valid_reqs,
                kb_s.stride(0),
                tk_s.stride(0),
                tk_s.stride(1),
                ROW_ELEMS=row_elems,
                BLOCK_ELEMS=max(16, triton.next_power_of_2(row_elems)),
                BLOCK_SIZE=block_size,
                TAIL_TOKENS=T,
                HAS_K_CENTER=fuse_k_center,
                num_warps=4,
            )
            notify_kv_cache_written()

        # Step 3: ONE native mxfp4_flash_attn call over [0, max(0, L - T)).
        # BAND mask (4) with win_right=T and seqused_kv=max(0, L-T) preserves exact causal/SWA diagonals.
        # Cache eff_seq once per step across all layers sharing seq_i32.
        step_cache = self._qfa_step_cache(attn_metadata)
        eff_is_zero = W is not None and T >= W
        eff_key = ("c4_hybrid_eff_seq", T, eff_is_zero)
        eff_seq = step_cache.get(eff_key)
        if eff_seq is None:
            eff_seq = torch.zeros_like(seq_i32) if eff_is_zero else (seq_i32 - T).clamp(min=0)
            step_cache[eff_key] = eff_seq
        mask_mode = QFA_MASK_MODE_SLIDING_WINDOW
        win_left = -1 if W is None else max(0, W - 1 - T)
        win_right = T
        qs_view = qs.view(*qs.shape[:-1], qs.shape[-1] // 2, 2)
        qrs_view = qrs.view(*qrs.shape[:-1], qrs.shape[-1] // 2, 2)

        qfa_out, qfa_lse = mxfp4_ops.mxfp4_flash_attn(
            qp,
            k_fp4,
            v_fp4,
            qs_view,
            k_scale,
            v_scale,
            block_table=bt_i32,
            cu_seqlens_q=cu_q,
            seqused_kv=eff_seq,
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
            return_softmax_lse=True,
            p_scale_mode=int(os.environ.get("VLLM_ASCEND_C4_P_SCALE_MODE", "2")),
            kv_skip_prefix=0,
            kv_tail_align=0,
        )
        qfa_out_t = qfa_out.view(num_tokens, self.num_heads, self.head_size)
        qfa_lse_t = qfa_lse.view(self.num_heads, num_tokens)

        # Step 4: BF16 sliding tail attention & exact FP32 online softmax LSE merge (+ learned sink_key).
        has_sink = sink_key is not None
        if has_sink:
            sk_in = self._get_cached_sink_key(layer, sink_key)
        else:
            sk_in = q_act  # unused when HAS_SINK=False

        out_act = output[:num_tokens]
        use_cube_st = os.environ.get("VLLM_ASCEND_C4_CUBE_ST_MERGE", "1").strip() != "0"
        bf16_ok = (
            self.num_kv_heads == 1
            and q_act.dtype == torch.bfloat16
            and tail_buf.tail_k.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
        )
        uniform_q_len = (
            max_seqlen_q
            if attn_metadata.max_query_len is not None
            else (1 if (attn_metadata.num_prefills == 0 and num_tokens == valid_reqs) else 0)
        )
        is_decode_uniform = (
            use_cube_st
            and bf16_ok
            and valid_reqs > 0
            and valid_reqs == num_qfa_reqs
            and 1 <= uniform_q_len <= _MAX_IN_GRAPH_Q_LEN
            and num_tokens == valid_reqs * uniform_q_len
        )
        if is_decode_uniform:
            self._forward_decode_tail_cube(
                q_act=q_act,
                qfa_out_t=qfa_out_t,
                qfa_lse_t=qfa_lse_t,
                out_act=out_act,
                cu_q=cu_q,
                seq_i32=seq_i32,
                cur_tslots=cur_tslots,
                tail_buf=tail_buf,
                sk_in=sk_in,
                has_sink=has_sink,
                valid_reqs=valid_reqs,
                q_len_req=uniform_q_len,
                win_val=win_val,
                T=T,
                step_cache=step_cache,
            )
            return output

        actual_seq_lengths_q = getattr(attn_metadata, "actual_seq_lengths_q", None)
        seq_lens_list = getattr(attn_metadata, "seq_lens_list", None)
        is_prefill_cube = (
            use_cube_st
            and bf16_ok
            and 0 < valid_reqs <= _MAX_PREFILL_CUBE_REQS
            and max_seqlen_q > _MAX_IN_GRAPH_Q_LEN
            and actual_seq_lengths_q is not None
            and seq_lens_list is not None
            and len(actual_seq_lengths_q) >= valid_reqs
            and len(seq_lens_list) >= valid_reqs
        )
        if (
            is_prefill_cube
            and valid_reqs > 1
            and actual_seq_lengths_q[valid_reqs - 1] == num_tokens
            and q_act.data_ptr() != out_act.data_ptr()
            # Bound padded score/probability workspaces for larger configured rings.
            and T <= 128
            and all(length > 0 for length in seq_lens_list[:valid_reqs])
        ):
            self._forward_batched_prefill_tail(
                q_act, qfa_out_t, qfa_lse_t, out_act, cu_q, seq_i32, cur_tslots, tail_buf, sk_in,
                has_sink, valid_reqs, num_tokens, max_seqlen_q, win_val, T,
            )
            return output

        if is_prefill_cube:
            self._forward_prefill_tail_cube(
                q_act=q_act,
                qfa_out_t=qfa_out_t,
                qfa_lse_t=qfa_lse_t,
                out_act=out_act,
                actual_seq_lengths_q=actual_seq_lengths_q,
                seq_lens_list=seq_lens_list,
                cur_tslots=cur_tslots,
                tail_buf=tail_buf,
                sk_in=sk_in,
                has_sink=has_sink,
                valid_reqs=valid_reqs,
                num_tokens=num_tokens,
                win_val=win_val,
                T=T,
            )
            return output

        # Pure-AIV fallback for H_KV > 1, large ragged mixed batches, or non-BF16 dtypes.
        block_h = max(8, triton.next_power_of_2(self.num_heads))
        _c4_bf16_tail_merge_kernel[(num_tokens,)](
            cu_q,
            seq_i32,
            cur_tslots,
            qfa_out_t,
            qfa_lse_t,
            q_act,
            tail_buf.tail_k,
            tail_buf.tail_v,
            sk_in,
            out_act,
            num_tokens,
            num_qfa_reqs,
            valid_reqs,
            win_val,
            qfa_out_t.stride(0),
            qfa_lse_t.stride(0),
            q_act.stride(0),
            out_act.stride(0),
            tail_buf.tail_k.stride(0),
            tail_buf.tail_k.stride(1),
            self.scale,
            H_Q=self.num_heads,
            H_KV=self.num_kv_heads,
            D=self.head_size,
            TAIL_TOKENS=T,
            HAS_SINK=has_sink,
            BLOCK_H=block_h,
            BLOCK_N=16,
            num_warps=4,
            enable_graph_optimize=False,
        )
        return output


def ensure_c4_hybrid_side_state(
    vllm_config: "VllmConfig",
    kv_caches: dict[str, tuple[torch.Tensor, ...]],
) -> tuple[_DeviceTailSlotAllocator, _C4HybridSharedSideArena] | None:
    """Eagerly initialize and return the shared C4 side allocator and 2 MiB aligned arena."""
    sfc = getattr(getattr(vllm_config, "compilation_config", None), "static_forward_context", None) or {}
    for layer_name in sorted(sfc):
        layer = sfc[layer_name]
        impl = getattr(layer, "impl", None)
        if (
            isinstance(impl, AscendC4HybridMXFPAttentionBackendImpl)
            and getattr(impl, "kv_sharing_target_layer_name", None) is None
            and layer_name in kv_caches
        ):
            alloc, _ = impl._ensure_tail_alloc_and_buffer(kv_caches[layer_name], owner_impl=impl)
            arena = getattr(vllm_config, "_c4_shared_side_arena", None)
            if arena is not None:
                return alloc, arena
    return None
