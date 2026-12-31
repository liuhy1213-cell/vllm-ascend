"""Cache layout helpers for MXFP4 paged KV cache and Hadamard rotation."""

from __future__ import annotations

import math
import torch

CACHE_LAYOUT_PA_NZ = 0
CACHE_LAYOUT_PA_BBND = 1
CACHE_LAYOUT_PA_BNBD = 2


def make_hadamard_rotation(dim: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Construct normalized Sylvester Hadamard rotation matrix R (dim x dim, R @ R.T = I)."""
    assert dim > 0 and (dim & (dim - 1)) == 0, f"dim must be a power of 2, got {dim}"
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(dim)
    return h.to(device=device, dtype=dtype).contiguous()


def allocate_mxfp4_kv_cache(
    num_pages: int,
    page_tokens: int,
    num_kv_heads: int,
    head_dim: int,
    layout: int = CACHE_LAYOUT_PA_NZ,
    device: torch.device | str = "npu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate packet-packed (k_cache, v_cache, k_scale_cache, v_scale_cache) sharing one page pitch."""
    assert head_dim in (128, 256)
    assert page_tokens in (128, 256, 512, 1024)
    packed_d = head_dim // 2
    scale_d = head_dim // 32
    k_bytes = num_kv_heads * page_tokens * packed_d
    v_bytes = num_kv_heads * page_tokens * packed_d
    ks_bytes = num_kv_heads * page_tokens * scale_d
    vs_bytes = num_kv_heads * page_tokens * scale_d
    raw_pitch = k_bytes + v_bytes + ks_bytes + vs_bytes
    pitch = ((raw_pitch + 511) // 512) * 512
    # Allocate one contiguous backing slab [num_pages, pitch] so all four views share dim0 stride == pitch.
    backing = torch.zeros((num_pages, pitch), dtype=torch.uint8, device=device)
    flat = backing.view(-1)
    k_off = 0
    v_off = k_bytes
    ks_off = k_bytes + v_bytes
    vs_off = k_bytes + v_bytes + ks_bytes

    if layout == CACHE_LAYOUT_PA_NZ:
        # K/V: [num_pages, num_kv_heads, head_dim // 64, page_tokens, 32]
        dn = head_dim // 64
        k_strides = (pitch, dn * page_tokens * 32, page_tokens * 32, 32, 1)
        k_cache = torch.as_strided(flat[k_off:], (num_pages, num_kv_heads, dn, page_tokens, 32), k_strides)
        v_cache = torch.as_strided(flat[v_off:], (num_pages, num_kv_heads, dn, page_tokens, 32), k_strides)
        # K scale: [num_pages, num_kv_heads, page_tokens // 16, head_dim // 64, 16, 2]
        tb16 = page_tokens // 16
        ks_strides = (pitch, tb16 * dn * 32, dn * 32, 32, 2, 1)
        k_scale = torch.as_strided(flat[ks_off:], (num_pages, num_kv_heads, tb16, dn, 16, 2), ks_strides)
        # V scale: [num_pages, num_kv_heads, head_dim // 16, page_tokens // 64, 16, 2]
        db16 = head_dim // 16
        tb64 = page_tokens // 64
        vs_strides = (pitch, db16 * tb64 * 32, tb64 * 32, 32, 2, 1)
        v_scale = torch.as_strided(flat[vs_off:], (num_pages, num_kv_heads, db16, tb64, 16, 2), vs_strides)
    elif layout == CACHE_LAYOUT_PA_BBND:
        d_strides = (pitch, num_kv_heads * packed_d, packed_d, 1)
        s_strides = (pitch, num_kv_heads * scale_d, scale_d, 1)
        k_cache = torch.as_strided(flat[k_off:], (num_pages, page_tokens, num_kv_heads, packed_d), d_strides)
        v_cache = torch.as_strided(flat[v_off:], (num_pages, page_tokens, num_kv_heads, packed_d), d_strides)
        k_scale = torch.as_strided(flat[ks_off:], (num_pages, page_tokens, num_kv_heads, scale_d), s_strides)
        v_scale = torch.as_strided(flat[vs_off:], (num_pages, page_tokens, num_kv_heads, scale_d), s_strides)
    elif layout == CACHE_LAYOUT_PA_BNBD:
        d_strides = (pitch, page_tokens * packed_d, packed_d, 1)
        s_strides = (pitch, page_tokens * scale_d, scale_d, 1)
        k_cache = torch.as_strided(flat[k_off:], (num_pages, num_kv_heads, page_tokens, packed_d), d_strides)
        v_cache = torch.as_strided(flat[v_off:], (num_pages, num_kv_heads, page_tokens, packed_d), d_strides)
        k_scale = torch.as_strided(flat[ks_off:], (num_pages, num_kv_heads, page_tokens, scale_d), s_strides)
        v_scale = torch.as_strided(flat[vs_off:], (num_pages, num_kv_heads, page_tokens, scale_d), s_strides)
    else:
        raise ValueError(f"Unsupported layout: {layout}")
    return k_cache, v_cache, k_scale, v_scale
