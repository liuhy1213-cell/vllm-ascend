"""GPU flash_attn-compatible Python API over Ascend 950DT MXFP4 kernels."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from .cache import CACHE_LAYOUT_PA_NZ, allocate_mxfp4_kv_cache, make_hadamard_rotation

# Cached identity/Hadamard rotations and reciprocals per (device, head_dim)
_ROT_CACHE: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}


class _Mxfp4OpNamespace:
    """Dispatch to the native ops registered by ``vllm_ascend_C``."""

    @staticmethod
    def qkv_rotate_quant_cache(*args):
        return torch.ops._C_ascend.qkv_rotate_quant_cache(*args)

    @staticmethod
    def mxfp4_flash_attn(*args):
        return torch.ops._C_ascend.mxfp4_flash_attn(*args)


_MXFP4_OPS = None


def _require_ext():
    global _MXFP4_OPS
    if _MXFP4_OPS is None:
        from vllm_ascend.utils import bootstrap_custom_op_env

        bootstrap_custom_op_env()
        import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401

        _MXFP4_OPS = _Mxfp4OpNamespace()
    return _MXFP4_OPS


def _get_default_rotation_and_recip(
    head_dim: int, num_kv_heads: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), head_dim, num_kv_heads)
    if key not in _ROT_CACHE:
        rot = make_hadamard_rotation(head_dim, device=device, dtype=torch.bfloat16)
        # Unit reciprocal for C4 dynamic Q/K; V static uses 1.0 when v_scales=127.
        recip = torch.ones((num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        _ROT_CACHE[key] = (rot, recip)
    return _ROT_CACHE[key]


def _resolve_mask(causal: bool, window_size: Tuple[int, int]) -> tuple[int, int, int]:
    """Map GPU flash_attn (causal, window_size) -> (mask_mode, win_left, win_right)."""
    left, right = int(window_size[0]), int(window_size[1])
    if left >= 0 or right >= 0:
        eff_right = 0 if causal else right
        return 4, left, eff_right
    if causal:
        return 3, -1, 0
    return 0, 0, 0


def _empty_byte_like(t: torch.Tensor) -> torch.Tensor:
    return torch.empty((0,), dtype=torch.uint8, device=t.device)


def _lse_shape_from_q(q: torch.Tensor, layout_q: str) -> tuple[int, ...]:
    if layout_q == "TND":
        return (q.size(1), q.size(0))
    if layout_q == "BNSD":
        return (q.size(0), q.size(1), q.size(2))
    return (q.size(0), q.size(2), q.size(1))


def _q_out_shapes(q: torch.Tensor, k: torch.Tensor, n2tgd: bool, kv_mode: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    tokens, q_heads, head_dim = q.size(0), q.size(1), q.size(2)
    kv_heads = k.size(1)
    packed_d = (head_dim // 2) if kv_mode == 0 else head_dim
    scale_d = head_dim // 32
    qp_shape = (tokens, q_heads, packed_d)
    if n2tgd:
        return qp_shape, (kv_heads, tokens, q_heads // kv_heads, scale_d)
    return qp_shape, (tokens, q_heads, scale_d)


@torch.library.custom_op("vllm_ascend_mxfp4::qkv_rotate_quant_cache_op", mutates_args=("k_cache", "v_cache", "k_scale_cache", "v_scale_cache"))
def _qkv_rotate_quant_cache_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qk_rotation_t: torch.Tensor,
    reciprocal: torch.Tensor,
    v_scales: Optional[torch.Tensor],
    slots: torch.Tensor,
    v_rotation_t: Optional[torch.Tensor],
    k_smooth: Optional[torch.Tensor],
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
    n2tgd: bool,
    cache_layout: int,
    page_tokens: int,
    num_pages: int,
    page_stride_bytes: int,
    write_v_scale: bool,
    kv_mode: int,
    k_scale_search: bool,
    dual_residual_q: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    qp, qs, qrp, qrs = _require_ext().qkv_rotate_quant_cache(
        q, k, v, qk_rotation_t, reciprocal, v_scales, slots, v_rotation_t, k_smooth,
        k_cache, v_cache, k_scale_cache, v_scale_cache,
        n2tgd, cache_layout, page_tokens, num_pages, page_stride_bytes,
        write_v_scale, kv_mode, k_scale_search, dual_residual_q,
    )
    if qrp is None:
        qrp = _empty_byte_like(qp)
    if qrs is None:
        qrs = _empty_byte_like(qs)
    return qp, qs, qrp, qrs


@_qkv_rotate_quant_cache_op.register_fake
def _qkv_rotate_quant_cache_op_fake(
    q, k, v, qk_rotation_t, reciprocal, v_scales, slots, v_rotation_t, k_smooth,
    k_cache, v_cache, k_scale_cache, v_scale_cache,
    n2tgd, cache_layout, page_tokens, num_pages, page_stride_bytes,
    write_v_scale, kv_mode, k_scale_search, dual_residual_q,
):
    qp_shape, qs_shape = _q_out_shapes(q, k, n2tgd, kv_mode)
    qp = torch.empty(qp_shape, dtype=torch.uint8, device=q.device)
    qs = torch.empty(qs_shape, dtype=torch.uint8, device=q.device)
    if dual_residual_q:
        return qp, qs, torch.empty_like(qp), torch.empty_like(qs)
    return qp, qs, torch.empty((0,), dtype=torch.uint8, device=q.device), torch.empty((0,), dtype=torch.uint8, device=q.device)


@torch.library.custom_op("vllm_ascend_mxfp4::qkv_rotate_quant_cache_novs_op", mutates_args=("k_cache", "v_cache", "k_scale_cache"))
def _qkv_rotate_quant_cache_novs_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qk_rotation_t: torch.Tensor,
    reciprocal: torch.Tensor,
    v_scales: Optional[torch.Tensor],
    slots: torch.Tensor,
    v_rotation_t: Optional[torch.Tensor],
    k_smooth: Optional[torch.Tensor],
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    n2tgd: bool,
    cache_layout: int,
    page_tokens: int,
    num_pages: int,
    page_stride_bytes: int,
    write_v_scale: bool,
    kv_mode: int,
    k_scale_search: bool,
    dual_residual_q: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    qp, qs, qrp, qrs = _require_ext().qkv_rotate_quant_cache(
        q, k, v, qk_rotation_t, reciprocal, v_scales, slots, v_rotation_t, k_smooth,
        k_cache, v_cache, k_scale_cache, None,
        n2tgd, cache_layout, page_tokens, num_pages, page_stride_bytes,
        write_v_scale, kv_mode, k_scale_search, dual_residual_q,
    )
    if qrp is None:
        qrp = _empty_byte_like(qp)
    if qrs is None:
        qrs = _empty_byte_like(qs)
    return qp, qs, qrp, qrs


@_qkv_rotate_quant_cache_novs_op.register_fake
def _qkv_rotate_quant_cache_novs_op_fake(
    q, k, v, qk_rotation_t, reciprocal, v_scales, slots, v_rotation_t, k_smooth,
    k_cache, v_cache, k_scale_cache,
    n2tgd, cache_layout, page_tokens, num_pages, page_stride_bytes,
    write_v_scale, kv_mode, k_scale_search, dual_residual_q,
):
    qp_shape, qs_shape = _q_out_shapes(q, k, n2tgd, kv_mode)
    qp = torch.empty(qp_shape, dtype=torch.uint8, device=q.device)
    qs = torch.empty(qs_shape, dtype=torch.uint8, device=q.device)
    if dual_residual_q:
        return qp, qs, torch.empty_like(qp), torch.empty_like(qs)
    return qp, qs, torch.empty((0,), dtype=torch.uint8, device=q.device), torch.empty((0,), dtype=torch.uint8, device=q.device)


@torch.library.custom_op("vllm_ascend_mxfp4::mxfp4_flash_attn_op", mutates_args=())
def _mxfp4_flash_attn_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_descale: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    block_table: Optional[torch.Tensor],
    p_scale: Optional[torch.Tensor],
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_kv: Optional[torch.Tensor],
    seqused_q: Optional[torch.Tensor],
    seqused_kv: Optional[torch.Tensor],
    sinks: Optional[torch.Tensor],
    attn_mask: Optional[torch.Tensor],
    metadata: Optional[torch.Tensor],
    q_residual: Optional[torch.Tensor],
    q_residual_descale: Optional[torch.Tensor],
    quant_mode: int,
    softmax_scale: float,
    mask_mode: int,
    win_left: int,
    win_right: int,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    layout_q: str,
    layout_q_descale: str,
    layout_kv: str,
    layout_out: str,
    p_scale_mode: int,
    kv_skip_prefix: int,
    kv_tail_align: int,
) -> torch.Tensor:
    out, _ = _require_ext().mxfp4_flash_attn(
        q, k, v, q_descale, k_descale, v_descale,
        block_table, p_scale, cu_seqlens_q, cu_seqlens_kv,
        seqused_q, seqused_kv, sinks, attn_mask, metadata,
        q_residual, q_residual_descale,
        quant_mode, float(softmax_scale), mask_mode, win_left, win_right,
        max_seqlen_q, max_seqlen_kv, layout_q, layout_q_descale,
        layout_kv, layout_out, False, p_scale_mode, kv_skip_prefix, kv_tail_align,
    )
    return out


@_mxfp4_flash_attn_op.register_fake
def _mxfp4_flash_attn_op_fake(
    q, k, v, q_descale, k_descale, v_descale,
    block_table, p_scale, cu_seqlens_q, cu_seqlens_kv,
    seqused_q, seqused_kv, sinks, attn_mask, metadata,
    q_residual, q_residual_descale,
    quant_mode, softmax_scale, mask_mode, win_left, win_right,
    max_seqlen_q, max_seqlen_kv, layout_q, layout_q_descale,
    layout_kv, layout_out, p_scale_mode, kv_skip_prefix, kv_tail_align,
):
    out_shape = list(q.shape)
    out_shape[-1] *= 2
    return torch.empty(out_shape, dtype=torch.bfloat16, device=q.device)


@torch.library.custom_op("vllm_ascend_mxfp4::mxfp4_flash_attn_lse_op", mutates_args=())
def _mxfp4_flash_attn_lse_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_descale: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    block_table: Optional[torch.Tensor],
    p_scale: Optional[torch.Tensor],
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_kv: Optional[torch.Tensor],
    seqused_q: Optional[torch.Tensor],
    seqused_kv: Optional[torch.Tensor],
    sinks: Optional[torch.Tensor],
    attn_mask: Optional[torch.Tensor],
    metadata: Optional[torch.Tensor],
    q_residual: Optional[torch.Tensor],
    q_residual_descale: Optional[torch.Tensor],
    quant_mode: int,
    softmax_scale: float,
    mask_mode: int,
    win_left: int,
    win_right: int,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    layout_q: str,
    layout_q_descale: str,
    layout_kv: str,
    layout_out: str,
    p_scale_mode: int,
    kv_skip_prefix: int,
    kv_tail_align: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    out, lse = _require_ext().mxfp4_flash_attn(
        q, k, v, q_descale, k_descale, v_descale,
        block_table, p_scale, cu_seqlens_q, cu_seqlens_kv,
        seqused_q, seqused_kv, sinks, attn_mask, metadata,
        q_residual, q_residual_descale,
        quant_mode, float(softmax_scale), mask_mode, win_left, win_right,
        max_seqlen_q, max_seqlen_kv, layout_q, layout_q_descale,
        layout_kv, layout_out, True, p_scale_mode, kv_skip_prefix, kv_tail_align,
    )
    return out, lse


@_mxfp4_flash_attn_lse_op.register_fake
def _mxfp4_flash_attn_lse_op_fake(
    q, k, v, q_descale, k_descale, v_descale,
    block_table, p_scale, cu_seqlens_q, cu_seqlens_kv,
    seqused_q, seqused_kv, sinks, attn_mask, metadata,
    q_residual, q_residual_descale,
    quant_mode, softmax_scale, mask_mode, win_left, win_right,
    max_seqlen_q, max_seqlen_kv, layout_q, layout_q_descale,
    layout_kv, layout_out, p_scale_mode, kv_skip_prefix, kv_tail_align,
):
    out_shape = list(q.shape)
    out_shape[-1] *= 2
    return (
        torch.empty(out_shape, dtype=torch.bfloat16, device=q.device),
        torch.empty(_lse_shape_from_q(q, layout_q), dtype=torch.float32, device=q.device),
    )


def qkv_rotate_quant_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qk_rotation_t: torch.Tensor,
    reciprocal: torch.Tensor,
    slots: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_scale_cache: Optional[torch.Tensor] = None,
    *,
    v_scales: Optional[torch.Tensor] = None,
    v_rotation_t: Optional[torch.Tensor] = None,
    k_smooth: Optional[torch.Tensor] = None,
    n2tgd: bool = False,
    cache_layout: int = CACHE_LAYOUT_PA_NZ,
    page_tokens: int = 512,
    num_pages: Optional[int] = None,
    page_stride_bytes: int = 0,
    write_v_scale: bool = True,
    kv_mode: int = 0,
    k_scale_search: bool = True,
    dual_residual_q: bool = False,
):
    """Fused QKV Hadamard rotation + static K smoothing + MXFP4 quant (scale search / dual-Q) + paged KV write."""
    if num_pages is None:
        num_pages = k_cache.shape[0]
    if not torch.compiler.is_compiling():
        qp, qs, qrp, qrs = _require_ext().qkv_rotate_quant_cache(
            q,
            k,
            v,
            qk_rotation_t,
            reciprocal,
            v_scales,
            slots,
            v_rotation_t,
            k_smooth,
            k_cache,
            v_cache,
            k_scale_cache,
            v_scale_cache,
            n2tgd,
            cache_layout,
            page_tokens,
            num_pages,
            page_stride_bytes,
            write_v_scale,
            kv_mode,
            k_scale_search,
            dual_residual_q,
        )
        return qp, qs, (qrp if dual_residual_q else None), (qrs if dual_residual_q else None)
    if v_scale_cache is not None:
        qp, qs, qrp, qrs = _qkv_rotate_quant_cache_op(
            q,
            k,
            v,
            qk_rotation_t,
            reciprocal,
            v_scales,
            slots,
            v_rotation_t,
            k_smooth,
            k_cache,
            v_cache,
            k_scale_cache,
            v_scale_cache,
            n2tgd,
            cache_layout,
            page_tokens,
            num_pages,
            page_stride_bytes,
            write_v_scale,
            kv_mode,
            k_scale_search,
            dual_residual_q,
        )
    else:
        qp, qs, qrp, qrs = _qkv_rotate_quant_cache_novs_op(
            q,
            k,
            v,
            qk_rotation_t,
            reciprocal,
            v_scales,
            slots,
            v_rotation_t,
            k_smooth,
            k_cache,
            v_cache,
            k_scale_cache,
            n2tgd,
            cache_layout,
            page_tokens,
            num_pages,
            page_stride_bytes,
            write_v_scale,
            kv_mode,
            k_scale_search,
            dual_residual_q,
        )
    return qp, qs, (qrp if dual_residual_q else None), (qrs if dual_residual_q else None)


def mxfp4_flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_descale: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    *,
    block_table: Optional[torch.Tensor] = None,
    p_scale: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_kv: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    attn_mask: Optional[torch.Tensor] = None,
    metadata: Optional[torch.Tensor] = None,
    q_residual: Optional[torch.Tensor] = None,
    q_residual_descale: Optional[torch.Tensor] = None,
    quant_mode: int = 5,
    softmax_scale: float = 0.0,
    mask_mode: int = 0,
    win_left: int = 0,
    win_right: int = 0,
    max_seqlen_q: int = -1,
    max_seqlen_kv: int = -1,
    layout_q: str = "BNSD",
    layout_q_descale: Optional[str] = None,
    layout_kv: str = "PA_NZ",
    layout_out: Optional[str] = None,
    return_softmax_lse: bool = False,
    p_scale_mode: int = 0,
    kv_skip_prefix: int = 0,
    kv_tail_align: int = 0,
):
    """Zero-overhead direct entry to Ascend 950DT Mxfp4FlashAttn kernel (ACLGraph & npugraph_ex compatible)."""
    if layout_q_descale is None:
        layout_q_descale = layout_q
    if layout_out is None:
        layout_out = layout_q
    if not torch.compiler.is_compiling():
        out, lse = _require_ext().mxfp4_flash_attn(
            q,
            k,
            v,
            q_descale,
            k_descale,
            v_descale,
            block_table,
            p_scale,
            cu_seqlens_q,
            cu_seqlens_kv,
            seqused_q,
            seqused_kv,
            sinks,
            attn_mask,
            metadata,
            q_residual,
            q_residual_descale,
            quant_mode,
            float(softmax_scale),
            mask_mode,
            win_left,
            win_right,
            max_seqlen_q,
            max_seqlen_kv,
            layout_q,
            layout_q_descale,
            layout_kv,
            layout_out,
            bool(return_softmax_lse),
            p_scale_mode,
            int(kv_skip_prefix),
            int(kv_tail_align),
        )
        return (out, lse) if return_softmax_lse else out
    if return_softmax_lse:
        return _mxfp4_flash_attn_lse_op(
            q,
            k,
            v,
            q_descale,
            k_descale,
            v_descale,
            block_table,
            p_scale,
            cu_seqlens_q,
            cu_seqlens_kv,
            seqused_q,
            seqused_kv,
            sinks,
            attn_mask,
            metadata,
            q_residual,
            q_residual_descale,
            quant_mode,
            float(softmax_scale),
            mask_mode,
            win_left,
            win_right,
            max_seqlen_q,
            max_seqlen_kv,
            layout_q,
            layout_q_descale,
            layout_kv,
            layout_out,
            p_scale_mode,
            int(kv_skip_prefix),
            int(kv_tail_align),
        )
    return _mxfp4_flash_attn_op(
        q,
        k,
        v,
        q_descale,
        k_descale,
        v_descale,
        block_table,
        p_scale,
        cu_seqlens_q,
        cu_seqlens_kv,
        seqused_q,
        seqused_kv,
        sinks,
        attn_mask,
        metadata,
        q_residual,
        q_residual_descale,
        quant_mode,
        float(softmax_scale),
        mask_mode,
        win_left,
        win_right,
        max_seqlen_q,
        max_seqlen_kv,
        layout_q,
        layout_q_descale,
        layout_kv,
        layout_out,
        p_scale_mode,
        int(kv_skip_prefix),
        int(kv_tail_align),
    )


def _quantize_kv_pa_nz(
    k_bsnd: torch.Tensor,
    v_bsnd: torch.Tensor,
    q_bsnd: torch.Tensor,
    page_tokens: int,
    rot: torch.Tensor,
    recip: torch.Tensor,
    k_smooth: Optional[torch.Tensor],
    k_scale_search: bool,
    dual_residual_q: bool,
):
    """Quantize BF16 [B, Sq, Hq, D] / [B, Skv, Hkv, D] into PA_NZ paged buffers using the fused NPU kernel."""
    b, sq, hq, d = q_bsnd.shape
    _, skv, hkv, _ = k_bsnd.shape
    device = q_bsnd.device
    pages_per_b = (skv + page_tokens - 1) // page_tokens
    num_pages = b * pages_per_b
    k_cache, v_cache, k_scale, v_scale = allocate_mxfp4_kv_cache(
        num_pages, page_tokens, hkv, d, layout=CACHE_LAYOUT_PA_NZ, device=device
    )
    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).reshape(b, pages_per_b)

    # Calibrate per-channel static E8M0 V scales from rotated V so every channel uses full [-6, 6] E2M1 range.
    total_kv = b * skv
    v_rot = torch.matmul(v_bsnd.reshape(total_kv, hkv, d).float(), rot.float().T)
    v_amax = v_rot.abs().amax(dim=0).clamp(min=1e-12)
    v_exp_u8 = (torch.ceil(torch.log2(v_amax / 6.0)) + 127.0).clamp(1, 254).to(torch.uint8)
    v_recip = torch.pow(2.0, 127.0 - v_exp_u8.float()).to(torch.bfloat16).contiguous()
    v_scales_in = v_exp_u8.contiguous()

    # Quantize K/V using dummy Q of matching token count when sq != skv; then quantize Q cleanly.
    slots = (
        torch.arange(b, device=device, dtype=torch.int32).unsqueeze(1) * (pages_per_b * page_tokens)
        + torch.arange(skv, device=device, dtype=torch.int32).unsqueeze(0)
    ).reshape(-1)
    q_dummy = torch.zeros((total_kv, hq, d), dtype=torch.bfloat16, device=device)
    qkv_rotate_quant_cache(
        q_dummy,
        k_bsnd.reshape(total_kv, hkv, d).contiguous(),
        v_bsnd.reshape(total_kv, hkv, d).contiguous(),
        rot,
        v_recip,
        slots,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        v_scales=v_scales_in,
        v_rotation_t=rot,
        k_smooth=k_smooth,
        n2tgd=False,
        cache_layout=CACHE_LAYOUT_PA_NZ,
        page_tokens=page_tokens,
        num_pages=num_pages,
        write_v_scale=True,
        kv_mode=0,
        k_scale_search=k_scale_search,
        dual_residual_q=False,
    )

    total_q = b * sq
    q_slots = torch.zeros((total_q,), dtype=torch.int32, device=device)
    tmp_k, tmp_v, tmp_ks, tmp_vs = allocate_mxfp4_kv_cache(
        (total_q + page_tokens - 1) // page_tokens, page_tokens, hkv, d, layout=CACHE_LAYOUT_PA_NZ, device=device
    )
    q_p, q_s, qr_p, qr_s = qkv_rotate_quant_cache(
        q_bsnd.reshape(total_q, hq, d).contiguous(),
        torch.zeros((total_q, hkv, d), dtype=torch.bfloat16, device=device),
        torch.zeros((total_q, hkv, d), dtype=torch.bfloat16, device=device),
        rot,
        recip,
        q_slots,
        tmp_k,
        tmp_v,
        tmp_ks,
        tmp_vs,
        v_scales=v_scales_in,
        v_rotation_t=rot,
        k_smooth=None,
        n2tgd=False,
        cache_layout=CACHE_LAYOUT_PA_NZ,
        page_tokens=page_tokens,
        num_pages=tmp_k.shape[0],
        write_v_scale=False,
        kv_mode=0,
        k_scale_search=False,
        dual_residual_q=dual_residual_q,
    )
    q_p = q_p.reshape(b, sq, hq, d // 2).contiguous()
    q_s = q_s.reshape(b, sq, hq, d // 64, 2).contiguous()
    if dual_residual_q:
        qr_p = qr_p.reshape(b, sq, hq, d // 2).contiguous()
        qr_s = qr_s.reshape(b, sq, hq, d // 64, 2).contiguous()
    return q_p, q_s, qr_p, qr_s, k_cache, v_cache, k_scale, v_scale, block_table


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    *,
    sinks: Optional[torch.Tensor] = None,
    k_smooth: Optional[torch.Tensor] = None,
    rotation: Optional[torch.Tensor] = None,
    dual_residual_q: bool = True,
    k_scale_search: bool = True,
    p_scale_mode: int = 0,
):
    """GPU flash_attn_func-compatible drop-in wrapper over MXFP4 Ascend 950DT kernels.

    Input layout matches FlashAttention: [B, S, H, D] (BF16).
    """
    if dropout_p != 0.0 or softcap != 0.0 or alibi_slopes is not None:
        raise NotImplementedError("dropout_p, softcap, and alibi_slopes are not supported.")
    b, sq, hq, d = q.shape
    skv = k.shape[1]
    scale = (1.0 / math.sqrt(d)) if softmax_scale is None else float(softmax_scale)
    mask_mode, win_left, win_right = _resolve_mask(causal, window_size)
    hkv = k.shape[2]
    if rotation is None:
        rot, recip = _get_default_rotation_and_recip(d, hkv, q.device)
    else:
        rot = rotation
        recip = torch.ones((hkv, d), dtype=torch.bfloat16, device=q.device)
    page_tokens = 512 if skv > 256 else 128
    q_p, q_s, qr_p, qr_s, k_c, v_c, k_sc, v_sc, bt = _quantize_kv_pa_nz(
        k, v, q, page_tokens, rot, recip, k_smooth, k_scale_search, dual_residual_q
    )
    seq_q = torch.full((b,), sq, dtype=torch.int32, device=q.device)
    seq_kv = torch.full((b,), skv, dtype=torch.int32, device=q.device)
    res = mxfp4_flash_attn(
        q_p,
        k_c,
        v_c,
        q_s,
        k_sc,
        v_sc,
        block_table=bt,
        seqused_q=seq_q,
        seqused_kv=seq_kv,
        sinks=sinks,
        q_residual=qr_p,
        q_residual_descale=qr_s,
        quant_mode=5,
        softmax_scale=scale,
        mask_mode=mask_mode,
        win_left=win_left,
        win_right=win_right,
        max_seqlen_q=sq,
        max_seqlen_kv=skv,
        layout_q="BSND",
        layout_q_descale="BSND",
        layout_kv="PA_NZ",
        layout_out="BSND",
        return_softmax_lse=return_attn_probs,
        p_scale_mode=p_scale_mode,
    )
    if return_attn_probs:
        out = torch.matmul(res[0].float(), rot.float()).to(res[0].dtype)
        return (out, res[1], None)
    return torch.matmul(res.float(), rot.float()).to(res.dtype)


def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    *,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    q_residual: Optional[torch.Tensor] = None,
    q_residual_descale: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    layout_q_descale: str = "TND",
    p_scale_mode: int = 0,
):
    """GPU flash_attn_varlen_func-compatible interface (accepts pre-quantized MXFP4 TND/PA_NZ)."""
    if dropout_p != 0.0 or softcap != 0.0 or alibi_slopes is not None:
        raise NotImplementedError("dropout_p, softcap, and alibi_slopes are not supported.")
    if q.dtype != torch.uint8:
        raise ValueError("For varlen BF16 inputs, pre-quantize via qkv_rotate_quant_cache or pass uint8 MXFP4 tensors.")
    d = q.shape[-1] * 2
    scale = (1.0 / math.sqrt(d)) if softmax_scale is None else float(softmax_scale)
    mask_mode, win_left, win_right = _resolve_mask(causal, window_size)
    layout_kv = "PA_NZ" if block_table is not None else "TND"
    seqused_kv = None
    cu_seqlens_kv_arg = cu_seqlens_k
    if block_table is not None:
        seqused_kv = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).to(torch.int32).contiguous()
        cu_seqlens_kv_arg = None
    res = mxfp4_flash_attn(
        q,
        k,
        v,
        q_descale,
        k_descale,
        v_descale,
        block_table=block_table,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv_arg,
        seqused_kv=seqused_kv,
        sinks=sinks,
        q_residual=q_residual,
        q_residual_descale=q_residual_descale,
        quant_mode=5,
        softmax_scale=scale,
        mask_mode=mask_mode,
        win_left=win_left,
        win_right=win_right,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_k,
        layout_q="TND",
        layout_q_descale=layout_q_descale,
        layout_kv=layout_kv,
        layout_out="TND",
        return_softmax_lse=return_attn_probs,
        p_scale_mode=p_scale_mode,
    )
    if return_attn_probs:
        return (res[0], res[1], None)
    return res


def flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = True,
    window_size: Tuple[int, int] = (-1, -1),
    return_softmax_lse: bool = False,
    *,
    q_descale: Optional[torch.Tensor] = None,
    k_scale_cache: Optional[torch.Tensor] = None,
    v_scale_cache: Optional[torch.Tensor] = None,
    q_residual: Optional[torch.Tensor] = None,
    q_residual_descale: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    layout_q: str = "BSND",
    layout_kv: str = "PA_NZ",
    p_scale_mode: int = 0,
):
    """GPU flash_attn_with_kvcache-compatible interface over pre-quantized MXFP4 paged KV cache."""
    if k is not None or v is not None:
        raise NotImplementedError("Append k/v inside qkv_rotate_quant_cache before calling flash_attn_with_kvcache.")
    d = q.shape[-1] * 2
    scale = (1.0 / math.sqrt(d)) if softmax_scale is None else float(softmax_scale)
    mask_mode, win_left, win_right = _resolve_mask(causal, window_size)
    max_sq = q.shape[1] if layout_q == "BSND" else q.shape[2]
    max_skv = int(block_table.shape[1] * k_cache.shape[3]) if (block_table is not None and layout_kv == "PA_NZ") else -1
    return mxfp4_flash_attn(
        q,
        k_cache,
        v_cache,
        q_descale,
        k_scale_cache,
        v_scale_cache,
        block_table=block_table,
        seqused_kv=cache_seqlens,
        sinks=sinks,
        q_residual=q_residual,
        q_residual_descale=q_residual_descale,
        quant_mode=5,
        softmax_scale=scale,
        mask_mode=mask_mode,
        win_left=win_left,
        win_right=win_right,
        max_seqlen_q=max_sq,
        max_seqlen_kv=max_skv,
        layout_q=layout_q,
        layout_q_descale=layout_q,
        layout_kv=layout_kv,
        layout_out=layout_q,
        return_softmax_lse=return_softmax_lse,
        p_scale_mode=p_scale_mode,
    )
