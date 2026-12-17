# SPDX-License-Identifier: Apache-2.0
"""IQuest-Q1 TP4/TP8: keep the BF16 EAGLE plane outside the MXFP8 overlay."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


# Q1 has 8 KV heads. One 512-token block of one head is 135168 bytes in
# MXFP8 (K, V and their scales) and 262144 bytes in BF16.
Q1_KV_HEADS = 8
Q1_TP_SIZES = (4, 8)
Q1_MX_PAGE = 135168
Q1_BF16_PAGE = 262144


def _q1_pd_enabled(cfg: "VllmConfig") -> bool:
    """Explicit opt-in, matching TP peers, no layerwise store."""
    if (getattr(cfg, "additional_config", None) or {}).get("iquest_hma_pd") is not True:
        return False
    transfer = cfg.kv_transfer_config
    if getattr(transfer, "kv_connector", None) == "MultiConnector":
        children = (transfer.kv_connector_extra_config or {}).get("connectors") or []
        names = [child.get("kv_connector") for child in children]
        if names.count("MooncakeConnectorV1") != 1 or not set(names) <= {
            "MooncakeConnectorV1",
            "AscendStoreConnector",
            "PreemptOffloadConnector",
        }:
            return False
        if any((child.get("kv_connector_extra_config") or {}).get("use_layerwise") for child in children):
            return False
        extra = children[names.index("MooncakeConnectorV1")].get("kv_connector_extra_config", {})
    elif getattr(transfer, "kv_connector", None) == "MooncakeConnectorV1":
        extra = transfer.kv_connector_extra_config
    else:
        return False
    tp_size = cfg.parallel_config.tensor_parallel_size
    if not extra or extra.get("use_layerwise"):
        return False
    return all((extra.get(role) or {}).get("tp_size") == tp_size for role in ("prefill", "decode"))


def is_q1_layout(cfg: "VllmConfig", specs: Sequence[KVCacheSpec]) -> bool:
    """Match the exact layout shared by the planner, V2 runner and Mooncake."""
    model = getattr(cfg, "model_config", None)
    if len(specs) != 89 or getattr(getattr(model, "hf_text_config", None), "model_type", None) != "iquest_q1":
        return False
    pc = cfg.parallel_config
    if (
        (cfg.kv_transfer_config is not None and not _q1_pd_enabled(cfg))
        or cfg.scheduler_config.disable_hybrid_kv_cache_manager
        or not cfg.use_v2_model_runner
        or pc.pipeline_parallel_size != 1
        or pc.tensor_parallel_size not in Q1_TP_SIZES
        or pc.decode_context_parallel_size != 1
        or pc.prefill_context_parallel_size != 1
        or cfg.cache_config.cache_dtype != "mxfp8"
        or cfg.cache_config.get_resolved_kv_cache_layout().name != "LBNHC"
        or getattr(cfg.speculative_config, "method", None) != "eagle"
        or (cfg.additional_config or {}).get("c8_full_mx_scale_alg") != 1
        or (cfg.additional_config or {}).get("c8_swa_mx_scale_alg") != 1
    ):
        return False
    heads = Q1_KV_HEADS // pc.tensor_parallel_size
    if any(
        type(s) not in (FullAttentionSpec, SlidingWindowSpec)
        or s.block_size != 512
        or s.head_size != 128
        or s.head_size_v != 128
        or s.num_kv_heads != heads
        or s.page_size_padded is not None
        for s in specs
    ):
        return False
    full = [s for s in specs if type(s) is FullAttentionSpec and s.dtype == torch.float8_e4m3fn]
    swa = [s for s in specs if type(s) is SlidingWindowSpec and s.dtype == torch.float8_e4m3fn]
    draft = [s for s in specs if type(s) is FullAttentionSpec and s.dtype == torch.bfloat16]
    return (
        len(full) == 25
        and len(swa) == 63
        and len(draft) == 1
        and len(set(full)) == len(set(swa)) == 1
        and swa[0].sliding_window == 4096
        and full[0].page_size_bytes == swa[0].page_size_bytes == Q1_MX_PAGE * heads
        and draft[0].page_size_bytes == Q1_BF16_PAGE * heads
    )


def group_q1(cfg: "VllmConfig", specs: Mapping[str, KVCacheSpec]) -> list[KVCacheGroupSpec] | None:
    """Group by token lifetime while retaining each layer's physical page size."""
    if not is_q1_layout(cfg, list(specs.values())):
        return None
    # Full and draft share token lifetime and block IDs, not storage or dtype.
    full = {n: s for n, s in specs.items() if type(s) is FullAttentionSpec and s.dtype == torch.float8_e4m3fn}
    full.update((n, s) for n, s in specs.items() if s.dtype == torch.bfloat16)
    mixed = UniformTypeKVCacheSpecs.from_specs(full)
    if mixed is None:
        return None
    swa = [n for n, s in specs.items() if type(s) is SlidingWindowSpec]
    return [KVCacheGroupSpec(list(full), mixed)] + [KVCacheGroupSpec(swa[i::3], specs[swa[0]]) for i in range(3)]


def plan_q1(cfg: "VllmConfig", groups: Sequence[KVCacheGroupSpec], available: int) -> KVCacheConfig | None:
    """Allocate one pool with 25 MXFP8 slots and a separate BF16 slot per block."""
    from vllm.v1.core.kv_cache_utils import may_override_num_blocks

    if [len(g.layer_names) for g in groups] != [26, 21, 21, 21]:
        return None
    first = groups[0].kv_cache_spec
    if not isinstance(first, UniformTypeKVCacheSpecs):
        return None
    specs = first.kv_cache_specs
    if not is_q1_layout(cfg, list(specs.values()) + [g.kv_cache_spec for g in groups[1:] for _ in g.layer_names]):
        return None
    target = [n for n, s in specs.items() if s.dtype == torch.float8_e4m3fn]
    draft = [n for n, s in specs.items() if s.dtype == torch.bfloat16]
    assert len(target) == 25 and len(draft) == 1
    stride = specs[target[0]].page_size_bytes
    bf = specs[draft[0]].page_size_bytes
    block = len(target) * stride + bf
    count = may_override_num_blocks(cfg, available // block)
    size = count * block
    # SWA planes alias only MX planes with the same stride. The allocator
    # never gives a live block ID to two different groups simultaneously.
    tensors = [
        KVCacheTensor(size=size, layers=names, layer_stride=count * stride, block_stride=stride)
        for names in [target] + [g.layer_names for g in groups[1:]]
    ]
    tensors.append(
        KVCacheTensor(
            size=size, layers=draft, layer_stride=count * bf, block_stride=bf, offset=count * len(target) * stride
        )
    )
    return KVCacheConfig(
        num_blocks=count,
        kv_cache_groups=groups,
        kv_cache_tensors=tensors,
        prefix_cache_retention_interval=cfg.cache_config.prefix_cache_retention_interval,
    )
