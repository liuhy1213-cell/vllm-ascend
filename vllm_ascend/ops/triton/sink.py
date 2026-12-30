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
"""Fused Triton kernel for the iQuest-Q1 learned sink-key correction.

The reference computation (see
``vllm_ascend/models/iquest_q1/attention.py::_apply_sink_key``) folds a
learned per-kv-head sink key into the attention output:

    logit[t, h]  = scale * sum_d(q[t, h, d] * sink_k[h // group, d])
    factor[t, h] = sigmoid(lse[t, h] - logit[t, h])
    out[t, h, d] *= factor[t, h]

The pure-torch implementation needs ~6 device kernels per call (bmm,
casts, Muls, Sub, Sigmoid, in-place Mul). At decode batch sizes every one
of those kernels costs a fixed few us of launch/tile overhead, which
dwarfs the actual data volume (~0.4MB per call per rank), so the chain
still costs ~2ms per decode step across 88 layers (2-2.5% of device time,
measured on 8x950DT at conc28).

This kernel fuses the whole chain into a single elementwise pass that
reads q, lse and sink directly (no permute copy) and updates the output
in place.

Numerics: bf16 products are exact in the fp32 accumulator, so versus the
torch path the only differences are (a) fp32 summation order inside the
dot product and (b) one ULP-level sigmoid difference - both far below the
bf16 output quantum. The kernel hard-codes the torch path's intermediate
bf16 roundings (sink cast, bmm output, factor cast) so the outputs stay
bit-identical for the vast majority of elements (microbench on 950DT:
100% bitwise over production-like and adversarial shapes).
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

# Rows (one row = one (token, head) pair of HEAD_DIM elements) processed
# per program iteration. A (BLOCK_ROWS, HEAD_DIM) fp32 tile costs
# ~3 * BLOCK_ROWS * HEAD_DIM * 4 bytes of unified buffer, which keeps
# BLOCK_ROWS=32 at ~48KB - well within the 950DT UB budget.
_SINK_BLOCK_ROWS = 32


@triton.jit
def _triton_sink_apply(
    q_ptr,  # [T*H, D] bf16 (kv-major head layout, contiguous rows)
    out_ptr,  # [T*H, D] bf16, updated in place
    sink_ptr,  # [KV, D] fp32 master weights
    lse_ptr,  # [T*H] fp32 (TND LSE flattened)
    scale,
    num_rows,
    NUM_HEADS: tl.constexpr,  # H (per rank)
    GROUP: tl.constexpr,  # query heads per kv head
    HEAD_DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    SINK_1D: tl.constexpr,  # single kv head: load the sink row once
):
    # One program per BLOCK_ROWS tile, no row loop: each tile has a serial
    # load -> dot -> sigmoid -> store dependency chain, so per-program
    # sequential tiles kill throughput on prefill (one program per tile keeps
    # every vector core busy instead). Max grid = 8192*H/32 = 1536 programs.
    pid = tl.program_id(0)
    d_offs = tl.arange(0, HEAD_DIM)
    rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)

    mask = rows < num_rows
    if SINK_1D:
        # Single kv head per rank (this model under TP8): every row of the
        # tile shares one sink vector, so load it once as a flat 1-D load and
        # broadcast. The generic 2-D gather below has non-affine addresses
        # and defeats vectorized loads (~25x slower on prefill).
        sink_row = tl.load(sink_ptr + d_offs).to(tl.bfloat16).to(tl.float32)
        sink = tl.broadcast_to(sink_row[None, :], (BLOCK_ROWS, HEAD_DIM))
    else:
        # head h belongs to kv head h // group (kv-major head layout)
        kv = (rows % NUM_HEADS) // GROUP
        sink = tl.load(
            sink_ptr + kv[:, None] * HEAD_DIM + d_offs[None, :],
            mask=mask[:, None],
            other=0,
        )
        sink = sink.to(tl.bfloat16).to(tl.float32)
    q_tile = tl.load(
        q_ptr + rows[:, None] * HEAD_DIM + d_offs[None, :],
        mask=mask[:, None],
        other=0,
    ).to(tl.float32)
    logit = tl.sum(q_tile * sink, axis=1)
    # replicate the torch path's bf16 bmm output rounding
    logit = logit.to(tl.bfloat16).to(tl.float32)
    lse_val = tl.load(lse_ptr + rows, mask=mask, other=0).to(tl.float32)
    factor = tl.sigmoid(lse_val - logit * scale)
    # replicate factor.to(attn_output.dtype): >=0.998 rounds to exactly
    # 1.0 in bf16, keeping the common case bit-exact.
    factor = factor.to(tl.bfloat16).to(tl.float32)
    out_tile = tl.load(
        out_ptr + rows[:, None] * HEAD_DIM + d_offs[None, :],
        mask=mask[:, None],
        other=0,
    ).to(tl.float32)
    result = (out_tile * factor[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + rows[:, None] * HEAD_DIM + d_offs[None, :],
        result,
        mask=mask[:, None],
    )


def sink_apply_triton(
    query: torch.Tensor,
    attn_output: torch.Tensor,
    lse: torch.Tensor,
    sink_key: torch.Tensor,
    scale: float,
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    """Fold the learned sink into ``attn_output[:num_tokens]`` in place.

    ``query`` and ``attn_output`` are the FIA operand/output slices with the
    kv-major head layout ``(num_tokens, num_heads, head_dim)`` (a flat
    ``(num_tokens, num_heads * head_dim)`` view works too); ``lse`` is the
    TND softmax LSE, ``(num_tokens, num_heads[, 1])``. ``attn_output`` must
    be contiguous (the FIA output buffer is) since the update is in place.
    """
    if not query.is_contiguous():
        query = query.contiguous()
    assert attn_output.is_contiguous(), "in-place sink update needs a contiguous output"
    q2d = query.reshape(num_tokens * num_heads, head_dim)
    out2d = attn_output.reshape(num_tokens * num_heads, head_dim)
    # LSE arrives as (T, H, 1) or (T, H); both flatten to one fp32 value per
    # (token, head) pair. Reshape first (free for contiguous input), then
    # materialize if a non-contiguous layout slips through.
    lse2d = lse.reshape(num_tokens, num_heads)
    if not lse2d.is_contiguous():
        lse2d = lse2d.contiguous()

    num_rows = num_tokens * num_heads
    if num_rows == 0:
        return
    init_device_properties_triton()  # idempotent; needed for standalone callers
    # One program per tile: max grid = 8192-token chunk -> 1536 programs, all
    # vector cores busy; smaller token counts launch proportionally less.
    grid = triton.cdiv(num_rows, _SINK_BLOCK_ROWS)
    _triton_sink_apply[(grid,)](
        q2d,
        out2d,
        sink_key,
        lse2d,
        scale,
        num_rows,
        NUM_HEADS=num_heads,
        GROUP=num_heads // num_kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_ROWS=_SINK_BLOCK_ROWS,
        SINK_1D=(num_kv_heads == 1),
    )


@triton.jit
def _triton_qfa_sink_apply(
    q_ptr,
    q_scale_ptr,
    attn_ptr,
    lse_ptr,
    sink_ptr,
    v_scale_ptr,
    out_ptr,
    scale,
    num_rows,
    NUM_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_TOKEN_STRIDE: tl.constexpr,
    Q_HEAD_STRIDE: tl.constexpr,
    Q_SCALE_TOKEN_STRIDE: tl.constexpr,
    Q_SCALE_HEAD_STRIDE: tl.constexpr,
    Q_SCALE_GROUP_STRIDE: tl.constexpr,
    Q_SCALE_GROUP_SIZE: tl.constexpr,
    LSE_HEAD_STRIDE: tl.constexpr,
    LSE_TOKEN_STRIDE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    SINK_1D: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HAS_Q_SCALE: tl.constexpr,
    HAS_V_SCALE: tl.constexpr,
    V_SCALE_HEAD_STRIDE: tl.constexpr,
    V_SCALE_DIM_STRIDE: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    dim = tl.arange(0, HEAD_DIM)
    valid = rows < num_rows
    token = rows // NUM_HEADS
    head = rows % NUM_HEADS
    if HAS_SINK:
        if Q_TOKEN_STRIDE == NUM_HEADS * HEAD_DIM and Q_HEAD_STRIDE == HEAD_DIM:
            q_offsets = rows[:, None] * HEAD_DIM + dim[None, :]
        else:
            q_offsets = token[:, None] * Q_TOKEN_STRIDE + head[:, None] * Q_HEAD_STRIDE + dim[None, :]
        query = tl.load(
            q_ptr + q_offsets,
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        if HAS_Q_SCALE:
            scale_offsets = (
                token[:, None] * Q_SCALE_TOKEN_STRIDE
                + head[:, None] * Q_SCALE_HEAD_STRIDE
                + (dim[None, :] // Q_SCALE_GROUP_SIZE) * Q_SCALE_GROUP_STRIDE
            )
            codes = tl.load(q_scale_ptr + scale_offsets, mask=valid[:, None], other=0).to(tl.int32)
            # E8M0 bytes encode 2**(code-127); 255 denotes NaN.
            descale = tl.where(codes == 255, float("nan"), tl.exp2((codes - 127).to(tl.float32)))
            query = query * descale
        if SINK_1D:
            sink_row = tl.load(sink_ptr + dim).to(tl.float32)
            sink = tl.broadcast_to(sink_row[None, :], (BLOCK_ROWS, HEAD_DIM))
        else:
            kv_head = head // GROUP
            sink = tl.load(sink_ptr + kv_head[:, None] * HEAD_DIM + dim[None, :], mask=valid[:, None], other=0).to(
                tl.float32
            )
        logit = tl.sum(query * sink, axis=1) * scale
        lse = tl.load(lse_ptr + head * LSE_HEAD_STRIDE + token * LSE_TOKEN_STRIDE, mask=valid, other=0).to(tl.float32)
        factor = tl.sigmoid(lse - logit)
    offsets = rows[:, None] * HEAD_DIM + dim[None, :]
    attn = tl.load(attn_ptr + offsets, mask=valid[:, None], other=0).to(tl.float32)
    if HAS_V_SCALE:
        if SINK_1D:
            # One KV head shares one channel vector across all query rows.
            # Use a vector load instead of the non-affine repeated gather.
            channel_row = tl.load(v_scale_ptr + dim * V_SCALE_DIM_STRIDE).to(tl.float32)
            channel_scale = tl.broadcast_to(channel_row[None, :], (BLOCK_ROWS, HEAD_DIM))
        else:
            channel_scale = tl.load(
                v_scale_ptr + (head // GROUP)[:, None] * V_SCALE_HEAD_STRIDE + dim[None, :] * V_SCALE_DIM_STRIDE,
                mask=valid[:, None],
                other=0,
            ).to(tl.float32)
        attn = attn * channel_scale
    if HAS_SINK:
        attn = attn * factor[:, None]
    tl.store(out_ptr + offsets, attn, mask=valid[:, None])


def qfa_sink_apply_triton(
    query: torch.Tensor | None,
    query_scale: torch.Tensor | None,
    attn_output: torch.Tensor,
    lse: torch.Tensor | None,
    sink_key: torch.Tensor | None,
    scale: float,
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    output: torch.Tensor,
    v_output_scale: torch.Tensor | None = None,
) -> None:
    """Write QFA output with the learned-key sink directly to ``output``.

    Q descales are paired group32 E8M0 ``[T, Hq, D/64, 2]``; ``None`` uses
    the raw BF16 query. Optional static V scales ``[Hkv, D]`` are restored in
    the same kernel as the learned-key sink. LSE is head-major ``[Hq, T]``.
    Without a sink, only the V channel restoration is performed. Qhat (or raw
    Q), sink weights, channel restoration and sink arithmetic stay FP32 until
    the final store, without the FIA path's intermediate BF16 roundings.
    """
    num_rows = num_tokens * num_heads
    if num_rows == 0:
        return
    has_sink = sink_key is not None
    if has_sink:
        assert query is not None and lse is not None
        query = query.reshape(num_tokens, num_heads, head_dim)
        # Avoid the nonunit-D-stride variant that fails in the current Ascend
        # Triton compiler. Token/head-strided D1 views still need no copy.
        if query.stride(-1) != 1:
            query = query.contiguous()
        lse = lse.reshape(num_heads, num_tokens)
    has_q_scale = has_sink and query_scale is not None
    if has_q_scale:
        query_scale = query_scale.view(torch.uint8).flatten(-2)
    init_device_properties_triton()
    grid = triton.cdiv(num_rows, _SINK_BLOCK_ROWS)
    q_arg = query if has_sink else attn_output
    _triton_qfa_sink_apply[(grid,)](
        q_arg,
        query_scale if has_q_scale else q_arg,
        attn_output,
        lse if has_sink else attn_output,
        sink_key if has_sink else q_arg,
        v_output_scale if v_output_scale is not None else attn_output,
        output,
        scale,
        num_rows,
        NUM_HEADS=num_heads,
        GROUP=num_heads // num_kv_heads,
        HEAD_DIM=head_dim,
        Q_TOKEN_STRIDE=query.stride(0) if has_sink else 0,
        Q_HEAD_STRIDE=query.stride(1) if has_sink else 0,
        Q_SCALE_TOKEN_STRIDE=query_scale.stride(0) if has_q_scale else 0,
        Q_SCALE_HEAD_STRIDE=query_scale.stride(1) if has_q_scale else 0,
        Q_SCALE_GROUP_STRIDE=query_scale.stride(2) if has_q_scale else 0,
        Q_SCALE_GROUP_SIZE=32 if has_q_scale else 0,
        LSE_HEAD_STRIDE=lse.stride(0) if sink_key is not None else 0,
        LSE_TOKEN_STRIDE=lse.stride(1) if sink_key is not None else 0,
        BLOCK_ROWS=_SINK_BLOCK_ROWS,
        SINK_1D=(num_kv_heads == 1),
        HAS_SINK=sink_key is not None,
        HAS_Q_SCALE=query_scale is not None,
        HAS_V_SCALE=v_output_scale is not None,
        V_SCALE_HEAD_STRIDE=v_output_scale.stride(0) if v_output_scale is not None else 0,
        V_SCALE_DIM_STRIDE=v_output_scale.stride(1) if v_output_scale is not None else 0,
    )


@triton.jit
def _triton_qfa_sink_apply_mx_quant(
    q_ptr,
    attn_ptr,
    lse_ptr,
    sink_ptr,
    v_scale_ptr,
    out_q_ptr,
    out_s_ptr,
    scale,
    num_tokens,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_TOKEN_STRIDE: tl.constexpr,
    Q_HEAD_STRIDE: tl.constexpr,
    LSE_HEAD_STRIDE: tl.constexpr,
    LSE_TOKEN_STRIDE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HAS_V_SCALE: tl.constexpr,
    V_SCALE_DIM_STRIDE: tl.constexpr,
    SCALE_ALG: tl.constexpr = 0,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    dim = tl.arange(0, HEAD_DIM)
    num_rows = num_tokens * NUM_HEADS
    valid = rows < num_rows
    token = rows // NUM_HEADS
    head = rows % NUM_HEADS
    if HAS_SINK:
        q_off = token[:, None] * Q_TOKEN_STRIDE + head[:, None] * Q_HEAD_STRIDE + dim[None, :]
        q = tl.load(q_ptr + q_off, mask=valid[:, None], other=0.0).to(tl.float32)
        s_row = tl.load(sink_ptr + dim).to(tl.float32)
        logit = tl.sum(q * s_row[None, :], axis=1) * scale
        lse = tl.load(lse_ptr + head * LSE_HEAD_STRIDE + token * LSE_TOKEN_STRIDE, mask=valid, other=0.0).to(tl.float32)
        factor = tl.sigmoid(lse - logit)
    offsets = rows[:, None] * HEAD_DIM + dim[None, :]
    attn = tl.load(attn_ptr + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    if HAS_V_SCALE:
        vs_row = tl.load(v_scale_ptr + dim * V_SCALE_DIM_STRIDE).to(tl.float32)
        attn = attn * vs_row[None, :]
    if HAS_SINK:
        attn = attn * factor[:, None]
    # Round to BF16 to match unfused pipeline bit-for-bit (0 byte diffs verified on A5).
    attn = attn.to(tl.bfloat16).to(tl.float32)
    reshaped = tl.reshape(attn, (BLOCK_ROWS, HEAD_DIM // 32, 32))
    amax = tl.max(tl.abs(reshaped), axis=2)
    abits = amax.to(tl.int32, bitcast=True)
    e = ((abits >> 23) & 0xFF) - 135
    e = tl.where(amax == 0.0, 0, e)
    e = tl.minimum(tl.maximum(e, -127), 127)
    if SCALE_ALG == 1:
        inv0 = ((127 - e) << 23).to(tl.float32, bitcast=True)
        e = tl.where(amax * inv0 > 448.0, e + 1, e)
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
    qf = tl.minimum(tl.maximum(reshaped * inv[:, :, None], -448.0), 448.0)
    q_fp8 = tl.reshape(qf.to(tl.float8e4nv), (BLOCK_ROWS, HEAD_DIM))
    tl.store(out_q_ptr + offsets, q_fp8, mask=valid[:, None])
    g = tl.arange(0, HEAD_DIM // 32)
    s_off = rows[:, None] * (HEAD_DIM // 32) + g[None, :]
    tl.store(out_s_ptr + s_off, (e + 127).to(tl.uint8), mask=valid[:, None])


def qfa_sink_apply_mx_quant_triton(
    query: torch.Tensor | None,
    attn_output: torch.Tensor,
    lse: torch.Tensor | None,
    sink_key: torch.Tensor | None,
    scale: float,
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    v_output_scale: torch.Tensor | None = None,
    block_rows_small: int = 8,
    block_rows_large: int = 64,
    scale_alg: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused QFA sink apply + V scale restore + MXFP8 quant (scale_alg=0)."""
    out_q = torch.empty((num_tokens, num_heads * head_dim), dtype=torch.float8_e4m3fn, device=attn_output.device)
    out_s = torch.empty((num_tokens, (num_heads * head_dim) // 64, 2), dtype=torch.uint8, device=attn_output.device)
    num_rows = num_tokens * num_heads
    if num_rows == 0:
        return out_q, out_s
    has_sink = sink_key is not None
    if has_sink:
        assert query is not None and lse is not None
        query = query.reshape(num_tokens, num_heads, head_dim)
        if query.stride(-1) != 1:
            query = query.contiguous()
        lse = lse.reshape(num_heads, num_tokens)
    init_device_properties_triton()
    br = block_rows_small if num_tokens <= 16 else block_rows_large
    grid = (triton.cdiv(num_rows, br),)
    q_arg = query if has_sink else attn_output
    _triton_qfa_sink_apply_mx_quant[grid](
        q_arg,
        attn_output,
        lse if has_sink else attn_output,
        sink_key if has_sink else q_arg,
        v_output_scale if v_output_scale is not None else attn_output,
        out_q,
        out_s,
        scale,
        num_tokens,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        Q_TOKEN_STRIDE=query.stride(0) if has_sink else 0,
        Q_HEAD_STRIDE=query.stride(1) if has_sink else 0,
        LSE_HEAD_STRIDE=lse.stride(0) if has_sink else 0,
        LSE_TOKEN_STRIDE=lse.stride(1) if has_sink else 0,
        BLOCK_ROWS=br,
        HAS_SINK=has_sink,
        HAS_V_SCALE=v_output_scale is not None,
        V_SCALE_DIM_STRIDE=v_output_scale.stride(1) if v_output_scale is not None else 0,
        SCALE_ALG=scale_alg,
    )
    return out_q, out_s


@triton.jit
def _max_combine_i32(a, b):
    return tl.maximum(a, b)


@triton.jit
def _triton_cummax_clamp_1d_kernel(x_ptr, out_ptr, max_val, n_elems, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n_elems
    vals = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.int32)
    vals = tl.maximum(vals, 0)
    vals = tl.minimum(vals, max_val.to(tl.int32))
    res = tl.cummax(vals, axis=0) if hasattr(tl, "cummax") else tl.associative_scan(vals, 0, _max_combine_i32)
    tl.store(out_ptr + offs, res, mask=mask)


def cummax_clamp_1d_triton(x: torch.Tensor, max_val: int) -> torch.Tensor:
    """Exact AICore clamp(0, max_val).cummax(dim=0) for 1D int32 tensors (N <= 1024).

    Avoids dispatching ATen Cummax to AICPU, where it contends with HCCL/HIXL AICPU kernels.
    """
    n = x.shape[0]
    if x.ndim != 1 or x.dtype != torch.int32 or n == 0 or n > 1024 or not x.is_contiguous():
        return x.clamp(min=0, max=max_val).cummax(dim=0).values
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    init_device_properties_triton()
    out = torch.empty_like(x)
    block = triton.next_power_of_2(n)
    _triton_cummax_clamp_1d_kernel[(1,)](x, out, int(max_val), n, BLOCK=block)
    return out
