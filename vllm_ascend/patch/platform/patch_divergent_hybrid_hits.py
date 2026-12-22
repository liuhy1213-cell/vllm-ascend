# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Report the dense group's local hit to the connector for Full+SWA hybrids.

Upstream ``KVCacheManager.get_computed_blocks_for_connector`` only takes the
per-group path for Mamba hybrids. For a full-attention + sliding-window hybrid
under PD the reconciled hit is 0 whenever the decoder never received the
sliding-window pages at the shared-prefix boundary, which discards the dense
group's local hit and makes every request pull the whole prompt again.

Mooncake supplies the missing window independently of the dense suffix,
including window pages before the dense hit on short suffixes. Report the
dense group's hit as the local prefix and flag the lagging groups, as upstream
does for Mamba. The scheduler only calls this entry point when the connector
declares ``supports_divergent_local_hybrid_hits``, and it falls back to the
reconciled hit when no external tokens back the deeper hit.
"""

import vllm.v1.core.kv_cache_manager as vllm_kv_cache_manager
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator

_orig_get_computed_blocks_for_connector = vllm_kv_cache_manager.KVCacheManager.get_computed_blocks_for_connector


def _get_computed_blocks_for_connector(self, request, max_cache_hit_length=None):
    coordinator = self.coordinator
    params = getattr(request, "kv_transfer_params", None) or {}
    if (
        self.kv_cache_config.has_mamba_layers
        or not params.get("do_remote_prefill")
        or not params.get("mixed_attention_layout")
        or not params.get("remote_block_ids")
        or not isinstance(coordinator, HybridKVCacheCoordinator)
        or coordinator.full_attention_group_id is None
    ):
        return _orig_get_computed_blocks_for_connector(self, request, max_cache_hit_length)

    if not self.prefix_cache_lookup_enabled(request):
        return self.empty_kv_cache_blocks, 0, 0, False

    max_cache_hit_length = request.get_max_cache_hit_length(max_cache_hit_length)
    dense_group_id = coordinator.full_attention_group_id
    computed, per_group_hits = coordinator.find_longest_cache_hit_per_group(
        request.block_hashes, max_cache_hit_length
    )
    if any(hit > per_group_hits[dense_group_id] for hit in per_group_hits):
        # A group hit deeper than the dense one means the dense blocks were
        # evicted; use the boundary every group agrees on.
        return *self.get_computed_blocks(request, max_cache_hit_length), False

    num_local = per_group_hits[dense_group_id]
    blocks = self.create_kv_cache_blocks(computed)
    # Per-group lookups do not detect an uncached shared prefix (boundary 0).
    return blocks, num_local, 0, min(per_group_hits) < num_local


vllm_kv_cache_manager.KVCacheManager.get_computed_blocks_for_connector = _get_computed_blocks_for_connector
