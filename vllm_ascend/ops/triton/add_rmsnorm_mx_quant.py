# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Fused dual-output Triton kernel: AddRMSNorm -> (bf16 y, mxfp8 q, e8m0 scale).

Replaces ``npu_add_rms_norm`` + ``npu_dynamic_mx_quant(scale_alg=0)`` across
decoder layer boundaries where the BF16 normalized hidden state ``y`` is also
retained for the next layer's attention residual add (so CANN's single-output
``npu_add_rms_norm_dynamic_mx_quant`` fusion cannot fire).

Numerics: ``y`` is rounded to BF16 before per-32-element MXFP8 quantization
(``scale_alg=0``), verified 0 byte diffs against the unfused 2-op sequence on
Ascend950DT at H=3072.
"""

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

ENABLE_K3_DUAL = True
K3_MAX_TOKENS = 256


@triton.jit
def _add_rmsnorm_mx_quant_dual_kernel(
    h_ptr,
    r_ptr,
    w_ptr,
    y_ptr,
    q_ptr,
    s_ptr,
    eps,
    num_tokens,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    OUT_GROUPS: tl.constexpr,
):
    tid = tl.program_id(0)
    if tid >= num_tokens:
        return
    d = tl.arange(0, BLOCK_H)
    dm = d < H
    row_off = tid * H + d
    h = tl.load(h_ptr + row_off, mask=dm, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row_off, mask=dm, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + d, mask=dm, other=0.0).to(tl.float32)
    s = h + r
    var = tl.sum(s * s, axis=0) / H
    rstd = tl.rsqrt(var + eps)
    y_bf16 = (s * rstd * w).to(tl.bfloat16)
    tl.store(y_ptr + row_off, y_bf16, mask=dm)

    yf = y_bf16.to(tl.float32)
    yr = tl.reshape(yf, (NUM_GROUPS, 32))
    amax = tl.max(tl.abs(yr), axis=1)
    abits = amax.to(tl.int32, bitcast=True)
    e = ((abits >> 23) & 0xFF) - 135
    e = tl.where(amax == 0.0, 0, e)
    e = tl.minimum(tl.maximum(e, -127), 127)
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
    qf = tl.minimum(tl.maximum(yr * inv[:, None], -448.0), 448.0)
    tl.store(q_ptr + row_off, tl.reshape(qf.to(tl.float8e4nv), (BLOCK_H,)), mask=dm)

    g = tl.arange(0, NUM_GROUPS)
    gm = g < OUT_GROUPS
    tl.store(s_ptr + tid * OUT_GROUPS + g, (e + 127).to(tl.uint8), mask=gm)


def add_rmsnorm_mx_quant_dual_impl(
    h: torch.Tensor,
    r: torch.Tensor,
    w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch_npu
    orig_shape = h.shape
    H = orig_shape[-1]
    T = h.numel() // H
    if (not ENABLE_K3_DUAL) or T > K3_MAX_TOKENS:
        y, _, _ = torch_npu.npu_add_rms_norm(h, r, w, eps)
        q, s = torch_npu.npu_dynamic_mx_quant(y.view(T, H), dst_type=torch.float8_e4m3fn, scale_alg=0)
        return y, q.view(orig_shape), s
    if not h.is_contiguous():
        h = h.contiguous()
    if not r.is_contiguous():
        r = r.contiguous()
    if not w.is_contiguous():
        w = w.contiguous()
    y = torch.empty((T, H), dtype=h.dtype, device=h.device)
    q = torch.empty((T, H), dtype=torch.float8_e4m3fn, device=h.device)
    s = torch.empty((T, H // 64, 2), dtype=torch.uint8, device=h.device)
    if T > 0:
        init_device_properties_triton()
        block_h = triton.next_power_of_2(H)
        _add_rmsnorm_mx_quant_dual_kernel[(T,)](
            h,
            r,
            w,
            y,
            q,
            s,
            eps,
            T,
            H=H,
            BLOCK_H=block_h,
            NUM_GROUPS=block_h // 32,
            OUT_GROUPS=H // 32,
        )
    if len(orig_shape) != 2:
        y = y.view(orig_shape)
        q = q.view(orig_shape)
    return y, q, s


def add_rmsnorm_mx_quant_dual_fake(
    h: torch.Tensor,
    r: torch.Tensor,
    w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    H = h.shape[-1]
    T = h.numel() // H
    return (
        torch.empty_like(h),
        torch.empty_like(h, dtype=torch.float8_e4m3fn),
        torch.empty((T, H // 64, 2), dtype=torch.uint8, device=h.device),
    )


direct_register_custom_op(
    op_name="add_rmsnorm_mx_quant_dual",
    op_func=add_rmsnorm_mx_quant_dual_impl,
    fake_impl=add_rmsnorm_mx_quant_dual_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


@triton.jit
def _rms_add_rmsnorm_kernel(
    x_ptr,
    a_ptr,
    w1_ptr,
    w2_ptr,
    y_ptr,
    h_ptr,
    attn_out_scale,
    eps,
    T,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tid = tl.program_id(0)
    if tid >= T:
        return
    d = tl.arange(0, BLOCK_H)
    dm = d < H
    off = tid * H + d
    a = tl.load(a_ptr + off, mask=dm, other=0.0).to(tl.float32)
    w1 = tl.load(w1_ptr + d, mask=dm, other=0.0).to(tl.float32)
    rstd1 = tl.rsqrt(tl.sum(a * a, axis=0) * (1.0 / H) + eps)
    a_norm = a * rstd1 * w1 * attn_out_scale
    x = tl.load(x_ptr + off, mask=dm, other=0.0).to(tl.float32)
    h = x + a_norm
    tl.store(h_ptr + off, h.to(tl.bfloat16), mask=dm)
    w2 = tl.load(w2_ptr + d, mask=dm, other=0.0).to(tl.float32)
    rstd2 = tl.rsqrt(tl.sum(h * h, axis=0) * (1.0 / H) + eps)
    y = h * rstd2 * w2
    tl.store(y_ptr + off, y.to(tl.bfloat16), mask=dm)


def rms_add_rmsnorm_impl(
    x: torch.Tensor,
    a: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    attn_out_scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.is_contiguous():
        x = x.contiguous()
    if not a.is_contiguous():
        a = a.contiguous()
    if not w1.is_contiguous():
        w1 = w1.contiguous()
    if not w2.is_contiguous():
        w2 = w2.contiguous()
    H = x.shape[-1]
    T = x.numel() // H
    if T > 128:
        import torch_npu
        branch = torch_npu.npu_rms_norm(a, w1, eps)[0]
        if attn_out_scale != 1.0:
            branch = branch * attn_out_scale
        y, _, h = torch_npu.npu_add_rms_norm(x, branch, w2, eps)
        return y, h
    y = torch.empty_like(x)
    h = torch.empty_like(x)
    if T > 0:
        init_device_properties_triton()
        block_h = triton.next_power_of_2(H)
        _rms_add_rmsnorm_kernel[(T,)](
            x, a, w1, w2, y, h, attn_out_scale, eps, T,
            H=H, BLOCK_H=block_h,
        )
    return y, h


def rms_add_rmsnorm_fake(
    x: torch.Tensor,
    a: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    attn_out_scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(x)


direct_register_custom_op(
    op_name="iquest_rms_add_rmsnorm",
    op_func=rms_add_rmsnorm_impl,
    fake_impl=rms_add_rmsnorm_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
