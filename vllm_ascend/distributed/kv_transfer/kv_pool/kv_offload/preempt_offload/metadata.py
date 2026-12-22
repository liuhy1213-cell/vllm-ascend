# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metadata for PreemptOffloadConnector."""

from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_ascend.core.mixed_kv_cache import has_mixed_attention_pool
from vllm_ascend.utils import get_kv_cache_tensor_layers

INVALID_JOB_ID = -1


def has_shared_offload_backing(config: KVCacheConfig) -> bool:
    """Recognize mixed overlays and a single, densely packed layer-major pool."""
    if has_mixed_attention_pool(config):
        return True
    tensors = config.kv_cache_tensors
    if len(config.kv_cache_groups) != 1 or len(tensors) < 2 or config.num_blocks <= 0:
        return False
    # Every descriptor carries the whole allocation size. Equal sizes alone
    # are insufficient: independent allocations can have identical sizes.
    size = tensors[0].size
    end = 0
    for tensor in sorted(tensors, key=lambda t: t.offset):
        if (
            not tensor.layers
            or tensor.size != size
            or tensor.offset != end
            or tensor.block_stride <= 0
            or tensor.layer_stride != tensor.block_stride * config.num_blocks
        ):
            return False
        end += len(tensor.layers) * tensor.layer_stride
    return end == size


def offload_cache_bytes(config: KVCacheConfig) -> int:
    """Count the backing allocation once for all views of a shared pool."""
    if has_shared_offload_backing(config):
        return config.kv_cache_tensors[0].size
    return sum(t.size for t in config.kv_cache_tensors if get_kv_cache_tensor_layers(t))


@dataclass
class MambaConvLoadMeta:
    """Conv-only correction applied after the normal Mamba H2D restore.

    The normal block copy remains authoritative for temporal/SSM state. Conv
    state instead lives in the running-state block and must be shifted by the
    accepted speculative-token offset before the resumed forward.
    """

    gpu_block_id: int
    cpu_block_id: int
    source_offset: int


@dataclass
class PreemptOffloadMetadata(KVConnectorMetadata):
    """Recompute offload transfers passed from scheduler to worker."""

    # Whether any requests were preempted this step and need flush pending transfers.
    need_flush: bool = False

    # Store blocks of newly preempted requests before their GPU blocks can
    # be reused. The list may include a final partial block without a hash.
    preempt_store_event: int = INVALID_JOB_ID
    preempt_store_gpu_blocks: list[int] = field(default_factory=list)
    preempt_store_cpu_blocks: list[int] = field(default_factory=list)

    # Preemption load event. Used when a previously preempted request resumes.
    preempt_load_event: int = INVALID_JOB_ID
    preempt_load_gpu_blocks: list[int] = field(default_factory=list)
    preempt_load_cpu_blocks: list[int] = field(default_factory=list)
    preempt_load_mamba_conv: list[MambaConvLoadMeta] = field(default_factory=list)
    preempt_load_event_to_reqs: dict[int, list[str]] = field(default_factory=dict)


@dataclass
class PreemptOffloadWorkerMetadata(KVConnectorWorkerMetadata):
    """Worker -> Scheduler metadata for completed store events.

    Each worker reports {event_idx: 1} for newly completed stores.
    ``aggregate()`` sums counts across workers within a step.
    The scheduler-side manager accumulates across steps and processes
    a store completion only when count reaches ``world_size``.
    """

    completed_store_events: dict[int, int]

    def aggregate(self, other: "KVConnectorWorkerMetadata") -> "KVConnectorWorkerMetadata":
        assert isinstance(other, PreemptOffloadWorkerMetadata)
        merged = dict(self.completed_store_events)
        for k, v in other.completed_store_events.items():
            merged[k] = merged.get(k, 0) + v
        return PreemptOffloadWorkerMetadata(completed_store_events=merged)
