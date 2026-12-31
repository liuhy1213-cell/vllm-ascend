# SPDX-License-Identifier: Apache-2.0
"""Plan mixed MXFP8/BF16 attention pools from per-rank cache specifications."""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_ascend.distributed.kv_transfer import supports_mixed_attention_transfer
from vllm_ascend.utils import enable_sfa, model_uses_kpool_indexer

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def _can_share_c4_attention(
    cfg: "VllmConfig",
    mx: FullAttentionSpec,
    window: SlidingWindowSpec,
    bf: FullAttentionSpec,
) -> bool:
    extra = getattr(cfg, "additional_config", None) or {}
    if not extra.get("enable_c4_hybrid_kv"):
        return False
    if window.block_size <= 0 or mx.block_size not in (window.block_size, window.block_size * 2):
        return False
    if bf.block_size != mx.block_size or bf.state_content_bytes is not None:
        return False
    if mx.page_size_padded is not None or bf.page_size_padded is not None:
        return False
    from vllm_ascend.attention.attention_c4_hybrid_mxfp import mxfp4_hybrid_cache_spec
    from vllm_ascend.attention.attention_c8_mxfp import mxfp_cache_spec

    try:
        expected_mx = mxfp4_hybrid_cache_spec(bf)
        base_swa = SlidingWindowSpec(
            block_size=window.block_size,
            num_kv_heads=window.num_kv_heads,
            head_size=window.head_size,
            head_size_v=window.head_size_v,
            dtype=torch.bfloat16,
            sliding_window=window.sliding_window,
        )
        if mx.page_size_bytes != expected_mx.page_size_bytes:
            return False
        # C4 Full and C4 SWA already share one packet size. Never double
        # the Full block or pad the SWA page in this layout.
        if window.state_content_bytes == expected_mx.state_content_bytes:
            return (
                mx.block_size == window.block_size
                and window.page_size_padded is None
                and window.page_size_bytes == mx.page_size_bytes
            )
        # C8 SWA fits in two consecutive C4 packets. Check both the input
        # specs and the expanded Full / padded SWA specs used by the runner.
        expected_swa = mxfp_cache_spec(base_swa, force_mxfp8=True)
        expected_c4_2x = mxfp4_hybrid_cache_spec(replace(bf, block_size=window.block_size * 2))
    except ValueError:
        return False
    if window.state_content_bytes != expected_swa.state_content_bytes:
        return False
    if expected_c4_2x.page_size_bytes < expected_swa.page_size_bytes:
        return False
    if mx.block_size == window.block_size:
        return (
            window.page_size_padded is None
            and window.page_size_bytes == expected_swa.page_size_bytes
        )
    return (
        window.page_size_padded == expected_c4_2x.page_size_bytes
        and window.unpadded_page_size_bytes == expected_swa.page_size_bytes
    )


def requires_iquest_c4_hma(cfg: "VllmConfig") -> bool:
    """Keep iQuest C4 on the shared pool whenever HMA is enabled."""
    model = getattr(cfg, "model_config", None)
    text = getattr(model, "hf_text_config", None)
    return (
        getattr(text, "model_type", None) == "iquest_q1"
        and bool((getattr(cfg, "additional_config", None) or {}).get("enable_c4_hybrid_kv"))
        and not cfg.scheduler_config.disable_hybrid_kv_cache_manager
    )


def can_share_mixed_attention(cfg: "VllmConfig", specs: Sequence[KVCacheSpec]) -> bool:
    """Check physical compatibility independently of layer multiplicity.

    The budget probe can supply one representative per sliding group. Layer
    counts are needed only when constructing or validating the actual groups.
    """
    return _mixed_attention_rejection(cfg, specs) is None


def _mixed_attention_rejection(cfg: "VllmConfig", specs: Sequence[KVCacheSpec]) -> str | None:
    cache = getattr(cfg, "cache_config", None)
    if getattr(cache, "cache_dtype", None) != "mxfp8":
        return "requires cache_dtype=mxfp8"
    if not specs or any(type(s) not in (FullAttentionSpec, SlidingWindowSpec) for s in specs):
        return "expected only Full and SWA attention specs"
    full = {s for s in specs if type(s) is FullAttentionSpec and s.dtype == torch.float8_e4m3fn}
    swa = {s for s in specs if type(s) is SlidingWindowSpec}
    dense = {s for s in specs if type(s) is FullAttentionSpec and s.dtype == torch.bfloat16}
    if len(full) != 1 or len(swa) != 1 or len(dense) != 1 or set(specs) != full | swa | dense:
        return "expected one spec each for quantized Full, SWA and BF16 draft layers"
    mx, window, bf = next(iter(full)), next(iter(swa)), next(iter(dense))
    if window.dtype != mx.dtype or (window.sliding_window or 0) <= 0:
        return "expected a positive sliding window and matching Full/SWA storage dtypes"
    extra = getattr(cfg, "additional_config", None) or {}
    # C8 pages require neutral scales. C4 writes dynamic scale bytes with each group.
    if extra.get("c8_full_mx_scale_alg") != 1 or extra.get("c8_swa_mx_scale_alg") != 1:
        return "requires c8_full_mx_scale_alg=1 and c8_swa_mx_scale_alg=1"
    # V2 routes indexer caches and KV layer sharding to separate allocators.
    model = getattr(cfg, "model_config", None)
    if extra.get("enable_kvpp") or enable_sfa(cfg) or model_uses_kpool_indexer(model):
        return "incompatible KV sharding or indexer configuration"
    if any(hasattr(getattr(model, field, None), "compress_ratios") for field in ("hf_config", "hf_text_config")):
        return "compressed caches cannot use this shared layout"
    pc = cfg.parallel_config
    if cfg.scheduler_config.disable_hybrid_kv_cache_manager or not cfg.use_v2_model_runner:
        return "requires HMA and V2 model runner"
    if pc.pipeline_parallel_size != 1 or pc.decode_context_parallel_size != 1 or pc.prefill_context_parallel_size != 1:
        return "requires PP, DCP and PCP sizes of 1"
    layout = cache.get_resolved_kv_cache_layout().name
    if layout != "LBNHC":
        return f"requires LBNHC layout, got {layout}"
    if not supports_mixed_attention_transfer(cfg):
        return "KV transfer connector configuration does not support shared HMA"
    if any(
        s.num_kv_heads != mx.num_kv_heads
        or s.head_size != mx.head_size
        or s.head_size_v != mx.head_size
        or s.tokens_per_state != 1
        or s.num_head_slots is not None
        for s in (mx, window, bf)
    ):
        return "incompatible KV heads, head dimensions or state layout"
    if mx.block_size <= 0 or mx.head_size <= 0:
        return "invalid block size or head size"

    if extra.get("enable_c4_hybrid_kv"):
        if not _can_share_c4_attention(cfg, mx, window, bf):
            return (
                "incompatible C4 Full / SWA pages "
                f"(Full={mx.block_size} tokens/{mx.page_size_bytes} B, "
                f"SWA={window.block_size} tokens/{window.page_size_bytes} B, draft={bf.block_size} tokens)"
            )
        return None

    if any(s.block_size != mx.block_size or s.page_size_padded is not None for s in (mx, window, bf)):
        return "MXFP8 pages must have equal block sizes and no padding"
    if bf.state_content_bytes is not None:
        return "unexpected BF16 state size"

    # Lazy import: the MXFP backend loads torch_npu and attention plugins.
    from vllm_ascend.attention.attention_c8_mxfp import mxfp_cache_spec

    try:
        expected = mxfp_cache_spec(bf)
    except ValueError:
        return "invalid MXFP8 packet layout"
    if mx.page_size_bytes != window.page_size_bytes or mx.page_size_bytes != expected.page_size_bytes:
        return "incompatible MXFP8 pages"
    return None


def group_mixed_attention(cfg: "VllmConfig", specs: Mapping[str, KVCacheSpec]) -> list[KVCacheGroupSpec] | None:
    """Share full block IDs across formats and balance SWA over the MX/C4 slots."""
    rejection = _mixed_attention_rejection(cfg, list(specs.values()))
    if rejection is not None:
        if requires_iquest_c4_hma(cfg):
            raise ValueError(f"iQuest C4 HMA cannot group KV layers: {rejection}. Refusing per-layer fallback.")
        return None
    extra = getattr(cfg, "additional_config", None) or {}
    full = {n: s for n, s in specs.items() if type(s) is FullAttentionSpec and s.dtype == torch.float8_e4m3fn}
    slots = len(full)
    dense = {n: s for n, s in specs.items() if s.dtype == torch.bfloat16}
    swa = [n for n, s in specs.items() if type(s) is SlidingWindowSpec]
    swa_spec = specs[swa[0]]
    mx_spec = next(iter(full.values()))
    if (
        extra.get("enable_c4_hybrid_kv")
        and mx_spec.block_size == swa_spec.block_size
        and mx_spec.page_size_bytes < swa_spec.page_size_bytes
    ):
        new_bs = mx_spec.block_size * 2
        full = {n: replace(s, block_size=new_bs) for n, s in full.items()}
        dense = {n: replace(s, block_size=new_bs) for n, s in dense.items()}
        c4_2x_page = next(iter(full.values())).page_size_bytes
        swa_spec = replace(swa_spec, page_size_padded=c4_2x_page)
    # The scheduler uses the first full spec as its representative.
    full.update(dense)
    mixed = UniformTypeKVCacheSpecs.from_specs(full)
    if mixed is None:
        if requires_iquest_c4_hma(cfg):
            raise ValueError("iQuest C4 HMA cannot combine Full and BF16 draft specs. Refusing per-layer fallback.")
        return None
    count = cdiv(len(swa), slots)
    return [KVCacheGroupSpec(list(full), mixed)] + [
        KVCacheGroupSpec(swa[i::count], swa_spec) for i in range(count)
    ]


def has_mixed_attention_pool(config: KVCacheConfig) -> bool:
    """Identify the overlay even after the scheduler flattens the full group's spec."""
    groups = config.kv_cache_groups
    tensors = getattr(config, "kv_cache_tensors", None)
    if not tensors:
        return False
    if len(groups) < 2 or len(tensors) != len(groups) + 1:
        return False
    if not all(type(g.kv_cache_spec) is SlidingWindowSpec for g in groups[1:]):
        return False
    full, *windows, dense = tensors
    return (
        full.layers + dense.layers == groups[0].layer_names
        and full.offset == 0
        and dense.offset == len(full.layers) * full.layer_stride
        and dense.offset + len(dense.layers) * dense.layer_stride == full.size
        and all(t.size == full.size and t.layer_stride == config.num_blocks * t.block_stride for t in tensors)
        and all(
            t.offset == 0 and t.layer_stride == full.layer_stride and t.layers == g.layer_names
            for t, g in zip(windows, groups[1:])
        )
    )


def mixed_attention_layout(config: KVCacheConfig, tp_size: int) -> str | None:
    """Fingerprint logical groups, including draft placement, independently of TP and pool capacity."""
    if not has_mixed_attention_pool(config):
        return None
    window = config.kv_cache_groups[1].kv_cache_spec
    groups = [(g.layer_names, getattr(g.kv_cache_spec, "sliding_window", None)) for g in config.kv_cache_groups]
    pages = [(t.layers, t.block_stride // window.num_kv_heads) for t in config.kv_cache_tensors]
    key = (window.block_size, window.head_size, window.num_kv_heads * tp_size, groups, pages)
    return hashlib.sha256(repr(key).encode()).hexdigest()


def plan_mixed_attention(cfg: "VllmConfig", groups: Sequence[KVCacheGroupSpec], available: int) -> KVCacheConfig | None:
    """Build descriptors only for valid shared groups. SWA must never reach BF16 storage."""
    from vllm.v1.core.kv_cache_utils import may_override_num_blocks

    if len(groups) < 2 or not isinstance(groups[0].kv_cache_spec, UniformTypeKVCacheSpecs):
        return None
    first = groups[0].kv_cache_spec
    specs = first.kv_cache_specs
    if list(specs) != groups[0].layer_names or any(type(s) is not FullAttentionSpec for s in specs.values()):
        return None
    if any(type(g.kv_cache_spec) is not SlidingWindowSpec for g in groups[1:]):
        return None
    if not can_share_mixed_attention(cfg, [*specs.values(), *(g.kv_cache_spec for g in groups[1:])]):
        return None
    mx = [n for n, s in specs.items() if s.dtype == torch.float8_e4m3fn]
    dense = [n for n, s in specs.items() if s.dtype == torch.bfloat16]
    names = [n for g in groups for n in g.layer_names]
    if len(set(names)) != len(names) or any(not 0 < len(g.layer_names) <= len(mx) for g in groups[1:]):
        return None
    stride = specs[mx[0]].page_size_bytes
    bf = specs[dense[0]].page_size_bytes
    block = first.page_size_bytes
    count = may_override_num_blocks(cfg, available // block)
    size = count * block
    # The shared allocator never gives a live block ID to two groups at once.
    tensors = [
        KVCacheTensor(size=size, layers=layers, layer_stride=count * stride, block_stride=stride)
        for layers in [mx] + [g.layer_names for g in groups[1:]]
    ]
    tensors.append(
        KVCacheTensor(
            size=size, layers=dense, layer_stride=count * bf, block_stride=bf, offset=count * len(mx) * stride
        )
    )
    return KVCacheConfig(
        num_blocks=count,
        kv_cache_groups=list(groups),
        kv_cache_tensors=tensors,
        prefix_cache_retention_interval=cfg.cache_config.prefix_cache_retention_interval,
    )
