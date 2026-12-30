"""Native Ascend 950DT MXFP4 QKV preprocessing and FlashAttention wrappers."""

from __future__ import annotations

from .cache import (
    CACHE_LAYOUT_PA_BBND,
    CACHE_LAYOUT_PA_BNBD,
    CACHE_LAYOUT_PA_NZ,
    allocate_mxfp4_kv_cache,
    make_hadamard_rotation,
)
from .flash_attn_interface import (
    flash_attn_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    mxfp4_flash_attn,
    qkv_rotate_quant_cache,
)

__all__ = [
    "CACHE_LAYOUT_PA_NZ",
    "CACHE_LAYOUT_PA_BBND",
    "CACHE_LAYOUT_PA_BNBD",
    "allocate_mxfp4_kv_cache",
    "make_hadamard_rotation",
    "qkv_rotate_quant_cache",
    "mxfp4_flash_attn",
    "flash_attn_func",
    "flash_attn_varlen_func",
    "flash_attn_with_kvcache",
]
