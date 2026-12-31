# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Fused MXFP8 quantize + PA_NZ packet scatter for the C8 KV cache.

Replaces four kernels per layer (``npu_dynamic_mx_quant`` for K,
``npu_quantize`` for V, ``npu_scatter_pa_kv_cache`` and the Triton
``scatter_k_scales``) with a single kernel that

* computes the per-token-group E8M0 scale and FP8 E4M3 payload of K,
* converts V with the checkpoint's static per-channel reciprocal scale,
* writes K/V into the PA_NZ packet views and the K scales into the 6-D
  NZ scale view.

The K quantization follows ``npu_dynamic_mx_quant``: for every 32-element
group ``exp = floor(log2(amax)) - 8`` (all-zero group -> scale 1), payload
``= x / 2**exp`` rounded to E4M3 (RNE). The FP8 cast is the hardware
conversion (verified bit-identical to torch's ``float8_e4m3fn`` on NPU);
values above 448 are clamped first because the Triton cast yields NaN
where the CANN op saturates.
"""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _quant_scatter_kernel(
    key_ptr,  # bf16 [T, N, D]
    value_ptr,  # bf16 [T, N, D]
    vscale_ptr,  # bf16 [N * D] reciprocal static scale
    slot_ptr,  # int32 [T]
    k_ptr,  # fp8 PA_NZ [Bn, N, D // 32, Bs, 32]
    v_ptr,  # fp8 PA_NZ [Bn, N, D // 32, Bs, 32]
    ks_ptr,  # e8m0 [Bn, N, Bs // 16, D // 64, 16, 2]
    num_pairs,
    NUM_HEADS: tl.constexpr,  # KV heads (input rows are [T, KV, D])
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    K_PAGE_STRIDE: tl.constexpr,
    K_HEAD_STRIDE: tl.constexpr,
    V_PAGE_STRIDE: tl.constexpr,
    V_HEAD_STRIDE: tl.constexpr,
    KS_PAGE_STRIDE: tl.constexpr,
    KS_HEAD_STRIDE: tl.constexpr,
    KS_SEG_STRIDE: tl.constexpr,
    KS_D1_STRIDE: tl.constexpr,
    KS_FRAG_STRIDE: tl.constexpr,
    KS_PAIR_STRIDE: tl.constexpr,
    TOKENS_PER_PROGRAM: tl.constexpr,
    SCALE_ALG: tl.constexpr = 1,
):
    pid = tl.program_id(0)
    for i in tl.static_range(TOKENS_PER_PROGRAM):
        pair_index = pid * TOKENS_PER_PROGRAM + i
        tok = pair_index // NUM_HEADS
        head = pair_index % NUM_HEADS
        if pair_index < num_pairs:
            slot = tl.load(slot_ptr + tok)
            if slot >= 0:
                blk = slot // BLOCK_SIZE
                off = slot % BLOCK_SIZE

                d32 = tl.arange(0, 32)
                row = tok * (NUM_HEADS * HEAD_DIM) + head * HEAD_DIM
                k_row = k_ptr + blk * K_PAGE_STRIDE + head * K_HEAD_STRIDE + off * 32
                v_row = v_ptr + blk * V_PAGE_STRIDE + head * V_HEAD_STRIDE + off * 32
                ks_base = (
                    blk * KS_PAGE_STRIDE
                    + head * KS_HEAD_STRIDE
                    + (off // 16) * KS_SEG_STRIDE
                    + (off % 16) * KS_FRAG_STRIDE
                )

                # K: one 32-element MX group per iteration over the head dimension.
                for g in tl.static_range(HEAD_DIM // 32):
                    x = tl.load(key_ptr + row + g * 32 + d32).to(tl.float32)
                    amax = tl.max(tl.abs(x))
                    # floor(log2(amax)) via the fp32 exponent field, then -8.
                    abits = amax.to(tl.int32, bitcast=True)
                    e = ((abits >> 23) & 0xFF) - 135
                    e = tl.where(amax == 0.0, 0, e)
                    e = tl.minimum(tl.maximum(e, -127), 127)
                    # scale_alg=1（线上默认）：scale 取到让 amax 不饱和，
                    # 即 exp = ceil(log2(amax/448))；alg0 则是 floor(log2(amax))-8。
                    # 两者只差一次进位：floor 口径下 amax/2^e ∈ [256,512)，>448 就 +1。
                    if SCALE_ALG == 1:
                        e0 = ((e + 127) << 23).to(tl.float32, bitcast=True)   # 2^e
                        inv0 = ((127 - e) << 23).to(tl.float32, bitcast=True)  # 2^-e
                        need = amax * inv0 > 448.0
                        e = tl.where(need, e + 1, e)
                    # 2^e and 2^-e from the exponent field (no exp2/div).
                    scale = ((e + 127) << 23).to(tl.float32, bitcast=True)
                    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
                    qf = tl.minimum(tl.maximum(x * inv, -448.0), 448.0)
                    q = qf.to(tl.float8e4nv)
                    tl.store(k_row + g * (BLOCK_SIZE * 32) + d32, q)
                    sbyte = (e + 127).to(tl.uint8)
                    tl.store(
                        ks_ptr
                        + ks_base
                        + (g // 2) * KS_D1_STRIDE
                        + (g % 2) * KS_PAIR_STRIDE,
                        sbyte,
                    )

                # V: static per-channel scale, no per-token reduction.
                dv = tl.arange(0, HEAD_DIM)
                v = tl.load(value_ptr + row + dv).to(tl.float32)
                vs = tl.load(vscale_ptr + head * HEAD_DIM + dv).to(tl.float32)
                vf = tl.minimum(tl.maximum(v * vs, -448.0), 448.0)
                qv = vf.to(tl.float8e4nv)
                tl.store(v_row + (dv // 32) * (BLOCK_SIZE * 32) + (dv % 32), qv)


@triton.jit
def _wide_quant_scatter_kernel(
    key_ptr,
    value_ptr,
    vscale_ptr,
    slot_ptr,
    k_ptr,
    v_ptr,
    ks_ptr,
    k_center_ptr,
    num_tokens,
    HAS_K_CENTER: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    K_PAGE_STRIDE: tl.constexpr,
    V_PAGE_STRIDE: tl.constexpr,
    KS_PAGE_STRIDE: tl.constexpr,
    KS_SEG_STRIDE: tl.constexpr,
    KS_D1_STRIDE: tl.constexpr,
    KS_FRAG_STRIDE: tl.constexpr,
    KS_PAIR_STRIDE: tl.constexpr,
    SCALE_ALG: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    """Wide-tile variant: BLOCK_TOKENS tokens per program, 2-D [BT, 32] tiles.

    Only valid for NUM_HEADS == 1 (adjacent tokens are contiguous in [T, 1, D]).
    At T=65536 this runs ~4.9x faster than the per-token kernel and ~1.18x
    faster than the native 4-op path, so the prefill-side batch gate can go.
    """
    pid = tl.program_id(0)
    tok = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    valid = tok < num_tokens

    slot_raw = tl.load(slot_ptr + tok, mask=valid, other=0)
    slot_ok = slot_raw >= 0          # 与 npu_scatter_pa_kv_cache 一致：PAD 不写 K/V
    slot = tl.where(slot_ok, slot_raw, 0)   # 但 k_scale 与生产链一致：PAD clamp 到 slot 0
    blk = slot // BLOCK_SIZE
    off = slot % BLOCK_SIZE

    d32 = tl.arange(0, 32)
    row = tok * HEAD_DIM

    for g in tl.static_range(HEAD_DIM // 32):
        x_raw = tl.load(key_ptr + row[:, None] + g * 32 + d32[None, :],
                        mask=valid[:, None], other=0.0)
        if HAS_K_CENTER:
            kc = tl.load(k_center_ptr + g * 32 + d32)
            x_raw = (x_raw.to(tl.float32) - kc[None, :].to(tl.float32)).to(tl.bfloat16)
        x = x_raw.to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        abits = amax.to(tl.int32, bitcast=True)
        e = ((abits >> 23) & 0xFF) - 135
        e = tl.where(amax == 0.0, 0, e)
        e = tl.minimum(tl.maximum(e, -127), 127)
        if SCALE_ALG == 1:
            inv0 = ((127 - e) << 23).to(tl.float32, bitcast=True)
            e = tl.where(amax * inv0 > 448.0, e + 1, e)
        inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
        qf = tl.minimum(tl.maximum(x * inv[:, None], -448.0), 448.0)
        q = qf.to(tl.float8e4nv)

        k_off = (blk[:, None] * K_PAGE_STRIDE + off[:, None] * 32
                 + g * (BLOCK_SIZE * 32) + d32[None, :])
        tl.store(k_ptr + k_off, q, mask=valid[:, None] & slot_ok[:, None])

        ks_off = (blk * KS_PAGE_STRIDE + (off // 16) * KS_SEG_STRIDE
                  + (off % 16) * KS_FRAG_STRIDE
                  + (g // 2) * KS_D1_STRIDE + (g % 2) * KS_PAIR_STRIDE)
        tl.store(ks_ptr + ks_off, (e + 127).to(tl.uint8), mask=valid)

    dv = tl.arange(0, HEAD_DIM)
    vs = tl.load(vscale_ptr + dv).to(tl.float32)
    v = tl.load(value_ptr + row[:, None] + dv[None, :],
                mask=valid[:, None], other=0.0).to(tl.float32)
    vf = tl.minimum(tl.maximum(v * vs[None, :], -448.0), 448.0)
    qv = vf.to(tl.float8e4nv)
    v_off = (blk[:, None] * V_PAGE_STRIDE + off[:, None] * 32
             + (dv[None, :] // 32) * (BLOCK_SIZE * 32) + (dv[None, :] % 32))
    tl.store(v_ptr + v_off, qv, mask=valid[:, None] & slot_ok[:, None])


def quant_scatter_mxfp8(
    key: torch.Tensor,
    value: torch.Tensor,
    v_scale_reciprocal: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    tokens_per_program: int = 1,
    num_warps: int = 4,
    scale_alg: int = 1,
    k_center: torch.Tensor | None = None,
) -> None:
    """Quantize K/V to MXFP8 and scatter into the C8 packet caches.

    ``key``/``value``: ``[T, N, D]`` bf16 (not yet quantized). Non-contiguous
    inputs are materialized to a contiguous layout first, because the kernel
    addresses rows with the flat ``[T, N, D]`` stride.
    ``key_cache``/``value_cache``: 5-D PA_NZ views ``(Bn, N, D // 32, Bs, 32)``
    whose dim-0 stride is the full packet pitch.
    ``k_scale_cache``: 6-D view ``(Bn, N, Bs // 16, D // 64, 16, 2)``.
    ``slot_mapping``: ``[T]`` int32; negative slots (padding) are skipped, matching
    ``npu_scatter_pa_kv_cache`` (the production K/V path).
    """
    # Callers may hand over strided views: e.g. ``v`` stays a slice of the
    # fused QKV output when enable_iquest_split_qkv_rmsnorm_rope is off, and
    # ``k`` is a strided view before the K-centering subtraction. The kernel
    # computes flat [T, N, D] addresses, so make the layout explicit here.
    if not key.is_contiguous():
        key = key.contiguous()
    if not value.is_contiguous():
        value = value.contiguous()
    num_tokens, num_heads, head_dim = key.shape
    if num_tokens == 0:
        return
    block_size = key_cache.shape[3]

    ks_view = k_scale_cache.view(torch.uint8) if k_scale_cache.dtype != torch.uint8 else k_scale_cache
    # 宽 tile 路径：NUM_HEADS == 1 时相邻 token 连续，按 T 选 BLOCK_TOKENS
    # （实测 T<=8192 时 32 最优、T>8192 时 64 最优；65536 下 1.18x 于原生）
    if num_heads == 1:
        block_tokens = 32 if num_tokens <= 8192 else 64
        grid = (triton.cdiv(num_tokens, block_tokens),)
        has_kc = k_center is not None
        kc_arg = k_center.reshape(head_dim).contiguous() if has_kc else key
        _wide_quant_scatter_kernel[grid](
            key,
            value,
            v_scale_reciprocal,
            slot_mapping,
            key_cache,
            value_cache,
            ks_view,
            kc_arg,
            num_tokens,
            HAS_K_CENTER=has_kc,
            HEAD_DIM=head_dim,
            BLOCK_SIZE=block_size,
            K_PAGE_STRIDE=key_cache.stride(0),
            V_PAGE_STRIDE=value_cache.stride(0),
            KS_PAGE_STRIDE=k_scale_cache.stride(0),
            KS_SEG_STRIDE=k_scale_cache.stride(2),
            KS_D1_STRIDE=k_scale_cache.stride(3),
            KS_FRAG_STRIDE=k_scale_cache.stride(4),
            KS_PAIR_STRIDE=k_scale_cache.stride(5),
            SCALE_ALG=scale_alg,
            BLOCK_TOKENS=block_tokens,
            num_warps=num_warps,
        )
        return

    if k_center is not None:
        key = key - k_center.reshape(1, num_heads, head_dim)
        if not key.is_contiguous():
            key = key.contiguous()
    num_pairs = num_tokens * num_heads
    grid = (triton.cdiv(num_pairs, tokens_per_program),)
    _quant_scatter_kernel[grid](
        key,
        value,
        v_scale_reciprocal,
        slot_mapping,
        key_cache,
        value_cache,
        k_scale_cache.view(torch.uint8) if k_scale_cache.dtype != torch.uint8 else k_scale_cache,
        num_pairs,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        BLOCK_SIZE=block_size,
        K_PAGE_STRIDE=key_cache.stride(0),
        K_HEAD_STRIDE=key_cache.stride(1),
        V_PAGE_STRIDE=value_cache.stride(0),
        V_HEAD_STRIDE=value_cache.stride(1),
        KS_PAGE_STRIDE=k_scale_cache.stride(0),
        KS_HEAD_STRIDE=k_scale_cache.stride(1),
        KS_SEG_STRIDE=k_scale_cache.stride(2),
        KS_D1_STRIDE=k_scale_cache.stride(3),
        KS_FRAG_STRIDE=k_scale_cache.stride(4),
        KS_PAIR_STRIDE=k_scale_cache.stride(5),
        TOKENS_PER_PROGRAM=tokens_per_program,
        SCALE_ALG=scale_alg,
        num_warps=num_warps,
    )


@triton.jit
def _fused_q_kv_quant_scatter_kernel(
    q_ptr,       # bf16 [T, Q_H, D]
    k_ptr,       # bf16 [T, 1, D]
    v_ptr,       # bf16 [T, 1, D]
    kc_ptr,      # bf16/fp32 [D]
    vs_ptr,      # bf16/fp32 [D] reciprocal static scale
    slot_ptr,    # int32 [T]
    q_out_ptr,   # fp8 [T, Q_H, D]
    qs_out_ptr,  # uint8 [T, Q_H, D//32]
    kc_out_ptr,  # fp8 PA_NZ
    vc_out_ptr,  # fp8 PA_NZ
    ks_out_ptr,  # uint8 6-D NZ
    num_tokens,
    Q_H: tl.constexpr,
    Q_H_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    K_PAGE_STRIDE: tl.constexpr,
    V_PAGE_STRIDE: tl.constexpr,
    KS_PAGE_STRIDE: tl.constexpr,
    KS_SEG_STRIDE: tl.constexpr,
    KS_D1_STRIDE: tl.constexpr,
    KS_FRAG_STRIDE: tl.constexpr,
    KS_PAIR_STRIDE: tl.constexpr,
    HAS_K_CENTER: tl.constexpr,
    SCALE_ALG: tl.constexpr,
):
    """Fused Q dynamic MXFP8 quant + K (optional center) MXFP8 quant & scatter + V static quant & scatter."""
    tid = tl.program_id(0)
    if tid >= num_tokens:
        return
    d = tl.arange(0, HEAD_DIM)
    g = tl.arange(0, NUM_GROUPS)

    # --- Q: [Q_H, HEAD_DIM] ---
    hq = tl.arange(0, Q_H_PAD)
    hq_m = hq < Q_H
    q_row_off = tid * (Q_H * HEAD_DIM) + hq[:, None] * HEAD_DIM + d[None, :]
    qv = tl.load(q_ptr + q_row_off, mask=hq_m[:, None], other=0.0).to(tl.float32)
    qr = tl.reshape(qv, (Q_H_PAD, NUM_GROUPS, 32))
    q_amax = tl.max(tl.abs(qr), axis=2)
    q_abits = q_amax.to(tl.int32, bitcast=True)
    qe = ((q_abits >> 23) & 0xFF) - 135
    qe = tl.where(q_amax == 0.0, 0, qe)
    qe = tl.minimum(tl.maximum(qe, -127), 127)
    if SCALE_ALG == 1:
        q_inv0 = ((127 - qe) << 23).to(tl.float32, bitcast=True)
        qe = tl.where(q_amax * q_inv0 > 448.0, qe + 1, qe)
    q_inv = ((127 - qe) << 23).to(tl.float32, bitcast=True)
    qf = tl.minimum(tl.maximum(qr * q_inv[:, :, None], -448.0), 448.0)
    tl.store(q_out_ptr + q_row_off, tl.reshape(qf.to(tl.float8e4nv), (Q_H_PAD, HEAD_DIM)), mask=hq_m[:, None])
    qs_off = tid * (Q_H * NUM_GROUPS) + hq[:, None] * NUM_GROUPS + g[None, :]
    tl.store(qs_out_ptr + qs_off, (qe + 127).to(tl.uint8), mask=hq_m[:, None])

    # --- K & V: [1, HEAD_DIM] ---
    slot_raw = tl.load(slot_ptr + tid)
    slot_ok = slot_raw >= 0
    slot = tl.where(slot_ok, slot_raw, 0)
    blk = slot // BLOCK_SIZE
    off = slot % BLOCK_SIZE

    k_raw = tl.load(k_ptr + tid * HEAD_DIM + d)
    if HAS_K_CENTER:
        k_cen = tl.load(kc_ptr + d)
        k_raw = (k_raw.to(tl.float32) - k_cen.to(tl.float32)).to(tl.bfloat16)
    kv = k_raw.to(tl.float32)
    kr = tl.reshape(kv, (NUM_GROUPS, 32))
    k_amax = tl.max(tl.abs(kr), axis=1)
    k_abits = k_amax.to(tl.int32, bitcast=True)
    ke = ((k_abits >> 23) & 0xFF) - 135
    ke = tl.where(k_amax == 0.0, 0, ke)
    ke = tl.minimum(tl.maximum(ke, -127), 127)
    if SCALE_ALG == 1:
        k_inv0 = ((127 - ke) << 23).to(tl.float32, bitcast=True)
        ke = tl.where(k_amax * k_inv0 > 448.0, ke + 1, ke)
    k_inv = ((127 - ke) << 23).to(tl.float32, bitcast=True)
    kf = tl.minimum(tl.maximum(kr * k_inv[:, None], -448.0), 448.0)
    k_fp8 = tl.reshape(kf.to(tl.float8e4nv), (HEAD_DIM,))
    if slot_ok:
        k_off = blk * K_PAGE_STRIDE + off * 32 + (d // 32) * (BLOCK_SIZE * 32) + (d % 32)
        tl.store(kc_out_ptr + k_off, k_fp8)
    ks_off = (
        blk * KS_PAGE_STRIDE
        + (off // 16) * KS_SEG_STRIDE
        + (off % 16) * KS_FRAG_STRIDE
        + (g // 2) * KS_D1_STRIDE
        + (g % 2) * KS_PAIR_STRIDE
    )
    tl.store(ks_out_ptr + ks_off, (ke + 127).to(tl.uint8))

    if slot_ok:
        vv = tl.load(v_ptr + tid * HEAD_DIM + d).to(tl.float32)
        vs = tl.load(vs_ptr + d).to(tl.float32)
        vf = tl.minimum(tl.maximum(vv * vs, -448.0), 448.0)
        v_off = blk * V_PAGE_STRIDE + off * 32 + (d // 32) * (BLOCK_SIZE * 32) + (d % 32)
        tl.store(vc_out_ptr + v_off, vf.to(tl.float8e4nv))


def quant_q_scatter_kv_mxfp8(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    v_scale_reciprocal: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    scale_alg: int = 1,
    k_center: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q MXFP8 dynamic quant + K/V quant-scatter (num_kv_heads == 1)."""
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    if not query.is_contiguous():
        query = query.contiguous()
    if not key.is_contiguous():
        key = key.contiguous()
    if not value.is_contiguous():
        value = value.contiguous()
    num_tokens, num_heads, head_dim = query.shape
    query_mxfp8 = torch.empty((num_tokens, num_heads, head_dim), dtype=torch.float8_e4m3fn, device=query.device)
    query_scale = torch.empty((num_tokens, num_heads, head_dim // 64, 2), dtype=torch.uint8, device=query.device)
    if num_tokens == 0:
        return query_mxfp8, query_scale
    init_device_properties_triton()
    block_size = key_cache.shape[3]
    ks_view = k_scale_cache.view(torch.uint8) if k_scale_cache.dtype != torch.uint8 else k_scale_cache
    has_kc = k_center is not None
    kc_arg = k_center.reshape(head_dim).contiguous() if has_kc else key
    _fused_q_kv_quant_scatter_kernel[(num_tokens,)](
        query,
        key,
        value,
        kc_arg,
        v_scale_reciprocal,
        slot_mapping,
        query_mxfp8,
        query_scale,
        key_cache,
        value_cache,
        ks_view,
        num_tokens,
        Q_H=num_heads,
        Q_H_PAD=triton.next_power_of_2(num_heads),
        HEAD_DIM=head_dim,
        NUM_GROUPS=head_dim // 32,
        BLOCK_SIZE=block_size,
        K_PAGE_STRIDE=key_cache.stride(0),
        V_PAGE_STRIDE=value_cache.stride(0),
        KS_PAGE_STRIDE=k_scale_cache.stride(0),
        KS_SEG_STRIDE=k_scale_cache.stride(2),
        KS_D1_STRIDE=k_scale_cache.stride(3),
        KS_FRAG_STRIDE=k_scale_cache.stride(4),
        KS_PAIR_STRIDE=k_scale_cache.stride(5),
        HAS_K_CENTER=has_kc,
        SCALE_ALG=scale_alg,
    )
    return query_mxfp8, query_scale
