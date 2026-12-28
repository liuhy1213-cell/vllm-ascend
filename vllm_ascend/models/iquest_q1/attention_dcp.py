# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""IQuest-Q1 sink attention with decode context parallelism (DCP).

DCP shards the KV cache along the sequence dimension and reuses TP (or
PCP) ranks. The learned sink is a correction on the **globally merged**
softmax denominator, so unlike PCP this path cannot apply the sink per
rank: each rank first returns its partial output/LSE for its KV shard, the
DCP collective merges them, and only then the sink is folded into the
merged output with the merged LSE.

Supported on the bf16 sink path. The C8-MXFP8/QFA backend keeps rejecting
DCP (``AscendC8MXFPAttentionBackend.get_impl_cls``).

Sliding-window layers: with ``cp_kv_cache_interleave_size == 1`` and the
window divisible by ``dcp_size``, the rank-local window
``pre_tokens = sliding_window // dcp_size - 1`` selects exactly the owned
tokens inside the original window (the shard preserves original order and
each window position contains exactly ``sliding_window / dcp_size`` owned
tokens). This is exact for single-token decode and for a prefill whose
``chunked_context`` is empty (no sharded history). Continuing chunked
prefill and speculative multi-token verification need a per-query window
that a constant FIA ``pre_tokens`` cannot express; those combinations are
rejected until the window-gather path lands.
"""

import logging

import torch
import torch_npu

from vllm_ascend import envs
from vllm.v1.attention.backend import AttentionType

from vllm_ascend.attention.attention_v1 import AscendMetadata
from vllm_ascend.attention.context_parallel.attention_cp import (
    AscendAttentionDCPImpl,
    AscendAttentionDCPMetadata,
    DCPFIAParamProvider,
)
from vllm_ascend.attention.context_parallel.common_cp import (
    CPKVScope,
    get_pcp_num_replicated_tokens,
    use_history_current_split_decode,
)
from vllm_ascend.attention.utils import notify_kv_cache_written
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.compilation.updatable_graph import get_capture_resource, register_task
from vllm_ascend.device.device_config import is_950
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    record_attention_compute_start,
)
from vllm_ascend.models.iquest_q1.attention import IQuestQ1AscendAttentionImpl
from vllm_ascend.ops.triton.dcp.dcp_a2a import fused_dcp_lse_combine
from vllm_ascend.ops.triton.dcp.dcp_decode_fast import (
    FastDcpDecodeMerge,
    FastSinkApply,
    PrefillKVGather,
    _current_raw_stream,
    is_torch_compiling,
)
from vllm_ascend.utils import cp_decode_comm_stream, cp_chunkedprefill_comm_stream

logger = logging.getLogger(__name__)

# Bound the per-step eager FIA keyword-argument cache stored on metadata.
_FIA_KWARGS_CACHE_LIMIT = 16
# Bound the per-step prefill FIA metadata cache stored on metadata.
_PREFILL_META_CACHE_LIMIT = 8
# Bounds for the shared eager-prefill FIA .out workspace/LSE cache. The FIA
# max workspace is ~34 MB for SWA and ~204 MB for full attention on 950DT;
# one cached buffer per sparse mode/stream keeps the peak bounded while all
# layers of a step share it on the serialized prefill stream.
_MIXED_FUSED_MAX_HISTORY = 4096
_MAX_PREFILL_FIA_OUT_WORKSPACE_BYTES = 384 * 1024 * 1024
_MAX_PREFILL_FIA_OUT_LSE_BYTES = 64 * 1024 * 1024
# The shared .out workspace/LSE caches (~237 MB for SWA + full) must not be
# held through a large prefill's MoE working set. Only small prefills use the
# .out path; at larger local query counts the cache is cleared and plain FIA
# runs with its transient workspace freed before MoE.
_MAX_PREFILL_FIA_OUT_TOKENS = 4096
_PREFILL_FIA_OUT_MIN_FREE_BYTES = 4 * 1024 * 1024 * 1024
# Microbench-gated: PrefillKVGather measured ~2x slower than two
# torch.index_select calls on 950DT at c1/c4 row counts, so the prefill path
# keeps the legacy-proven index_select gather. Set to True only if a future
# microbench shows the kernel winning.
_PREFILL_KV_GATHER_ENABLED = False
# Decode FIA .out direct write: bound the max-workspace cache. A microbench on
# 44.14 (950DT, FIA v1 paged decode) measured a fixed max workspace per sparse
# mode independent of T (1..16) and KV length (1..442,368):
# full attention 203,456,512 B, sliding window 33,628,160 B. The cache key
# therefore excludes token/KV lengths and only names the static mode/layout.
_MAX_DECODE_FIA_OUT_WORKSPACE_BYTES = 384 * 1024 * 1024
# Eager small-prefill current-KV FIA v2: bitwise output+LSE parity with v1
# dense was verified on 44.14 for c1/c4/2K SWA and full shapes. Keep the v1
# .out/plain path as automatic fallback (and for large/uncached shapes).
_PREFILL_FIA_V2_ENABLED = True
_PREFILL_FIA_V2_BLOCK_SIZE = 128
_PREFILL_FIA_V2_PRE_TOKENS_FULL = 2147483647


class _PrefillFiaOutCache:
    """Bounded cache of FIA max-workspace and reusable LSE buffers.

    All attention layers of a model share these buffers because they execute
    sequentially on the same stream; the key includes the raw stream id so a
    second stream never aliases a workspace. Oversized caches return None so
    the caller keeps the non-out FIA call.
    """

    def __init__(self) -> None:
        self._workspaces: dict[tuple, torch.Tensor] = {}
        self._workspace_bytes = 0
        self._lse: dict[tuple, torch.Tensor] = {}
        self._lse_bytes = 0
        # Bumped whenever cached buffers are dropped/cleared so per-step state
        # can discard tensor references even when it was not passed to clear().
        self.generation = 0

    def workspace(self, key: tuple, create) -> torch.Tensor | None:
        cached = self._workspaces.get(key)
        if cached is not None:
            return cached
        try:
            workspace = create()
        except Exception:
            return None
        if not isinstance(workspace, torch.Tensor) or workspace.numel() <= 0:
            return None
        size = int(workspace.numel()) * int(workspace.element_size())
        if size > _MAX_PREFILL_FIA_OUT_WORKSPACE_BYTES:
            return None
        if self._workspace_bytes + size > _MAX_PREFILL_FIA_OUT_WORKSPACE_BYTES:
            return None
        self._workspaces[key] = workspace
        self._workspace_bytes += size
        return workspace

    def drop_workspace(self, key: tuple) -> None:
        workspace = self._workspaces.pop(key, None)
        if workspace is not None:
            self._workspace_bytes -= int(workspace.numel()) * int(workspace.element_size())
            self.generation += 1

    def has_workspace(self, key: tuple) -> bool:
        return key in self._workspaces

    def lse_buffer(self, key: tuple, shape: tuple, device) -> torch.Tensor | None:
        cached = self._lse.get(key)
        if cached is not None:
            return cached
        numel = 1
        for dim in shape:
            numel *= int(dim)
        size = numel * 4
        if size > _MAX_PREFILL_FIA_OUT_LSE_BYTES:
            return None
        if self._lse_bytes + size > _MAX_PREFILL_FIA_OUT_LSE_BYTES:
            self._lse.clear()
            self._lse_bytes = 0
        buffer = torch.empty(shape, dtype=torch.float32, device=device)
        self._lse[key] = buffer
        self._lse_bytes += size
        return buffer

    def clear(self) -> int:
        """Release every cached workspace/LSE buffer; returns freed bytes."""
        freed = self._workspace_bytes + self._lse_bytes
        self._workspaces.clear()
        self._lse.clear()
        self._workspace_bytes = 0
        self._lse_bytes = 0
        self.generation += 1
        return freed

    def total_bytes(self) -> int:
        return self._workspace_bytes + self._lse_bytes

    def stats(self) -> dict:
        return {
            "workspaces": len(self._workspaces),
            "workspace_bytes": self._workspace_bytes,
            "lse": len(self._lse),
            "lse_bytes": self._lse_bytes,
            "total_bytes": self._workspace_bytes + self._lse_bytes,
        }


_PREFILL_FIA_OUT_CACHE = _PrefillFiaOutCache()


class _DecodeFiaOutCache:
    """Bounded cache of FIA max-workspace buffers for decode ``.out`` calls.

    The workspace size is invariant across decode token counts and KV lengths
    (see ``_MAX_DECODE_FIA_OUT_WORKSPACE_BYTES``), so keys name only the static
    device/stream/head/mode/mask layout. Oversized or failed allocations
    return None and let the caller use the non-out FIA + pack path.
    """

    def __init__(self) -> None:
        self._workspaces: dict[tuple, torch.Tensor] = {}
        self._workspace_bytes = 0

    def workspace(self, key: tuple, create) -> torch.Tensor | None:
        cached = self._workspaces.get(key)
        if cached is not None:
            return cached
        try:
            workspace = create()
        except Exception:
            return None
        if not isinstance(workspace, torch.Tensor) or workspace.numel() <= 0:
            return None
        size = int(workspace.numel()) * int(workspace.element_size())
        if size > _MAX_DECODE_FIA_OUT_WORKSPACE_BYTES:
            return None
        if self._workspace_bytes + size > _MAX_DECODE_FIA_OUT_WORKSPACE_BYTES:
            return None
        self._workspaces[key] = workspace
        self._workspace_bytes += size
        return workspace

    def drop(self, key: tuple) -> None:
        workspace = self._workspaces.pop(key, None)
        if workspace is not None:
            self._workspace_bytes -= int(workspace.numel()) * int(workspace.element_size())

    def has_workspace(self, key: tuple) -> bool:
        return key in self._workspaces

    def clear(self) -> int:
        freed = self._workspace_bytes
        self._workspaces.clear()
        self._workspace_bytes = 0
        return freed

    def stats(self) -> dict:
        return {
            "workspaces": len(self._workspaces),
            "workspace_bytes": self._workspace_bytes,
        }


_DECODE_FIA_OUT_CACHE = _DecodeFiaOutCache()


class _PrefillFiaStepState:
    """Per-step prefill FIA state reused by every layer of one step.

    Stored on attn_metadata and invalidated when the cheap step key changes or
    when the shared .out cache is cleared. Workspace/LSE tensor references are
    explicitly dropped on clear/large prefill so a metadata object never pins
    the ~237 MB SWA+full buffers through MoE.
    """

    __slots__ = (
        "key",
        "entry",
        "workspace_key",
        "workspace",
        "lse",
        "cache_generation",
        "sink_prepared",
        "sink_prepared_ready",
    )

    def __init__(self, key: tuple, entry: dict) -> None:
        self.key = key
        self.entry = entry
        self.workspace_key = entry.get("workspace_key")
        self.workspace = None
        self.lse = None
        self.cache_generation = -1
        self.sink_prepared = None
        self.sink_prepared_ready = False

    def drop_tensors(self) -> None:
        self.workspace = None
        self.lse = None
        self.cache_generation = -1

    def invalidate(self) -> None:
        self.key = None
        self.drop_tensors()
        self.sink_prepared = None
        self.sink_prepared_ready = False


def _extra_ctx_capturing() -> bool:
    """Read the capture flag without requiring an active forward context."""
    try:
        return bool(getattr(_EXTRA_CTX, "capturing", False))
    except Exception:
        return False


def _npu_free_memory_bytes(device=None) -> int | None:
    """Return free NPU HBM bytes, or None when unavailable (CPU tests)."""
    if device is not None and getattr(device, "type", None) != "npu":
        return None
    try:
        npu_mod = getattr(torch_npu, "npu", None)
        get_mem = getattr(npu_mod, "mem_get_info", None)
        if get_mem is None:
            torch_npu_api = getattr(torch, "npu", None)
            get_mem = getattr(torch_npu_api, "mem_get_info", None)
        if get_mem is None:
            return None
        info = get_mem()
        if info is None:
            return None
        return int(info[0])
    except Exception:
        return None


def _lengths_digest(lengths):
    """Hashable digest of FIA actual sequence lengths."""
    if lengths is None:
        return None
    if isinstance(lengths, torch.Tensor):
        try:
            return tuple(int(value) for value in lengths.tolist())
        except Exception:
            try:
                return tuple(int(value) for value in lengths.cpu().tolist())
            except Exception:
                return ("tensor", tuple(lengths.shape))
    try:
        return tuple(int(value) for value in lengths)
    except Exception:
        try:
            return tuple(lengths)
        except Exception:
            return repr(lengths)


class IQuestQ1AscendAttentionDCPImpl(AscendAttentionDCPImpl, IQuestQ1AscendAttentionImpl):
    """DCP specialization of the IQuest sink attention.

    MRO note: ``AscendAttentionDCPImpl`` provides the DCP forward/merge
    pipeline, ``IQuestQ1AscendAttentionImpl`` provides ``forward`` (sink-key
    stashing) and ``_apply_sink_key``. The sink is applied after the
    cross-rank merge, on the merged output and merged LSE.
    """

    # DCP needs the impl to produce softmax LSE during decode.
    can_return_lse_for_decode: bool = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._validate_gqa_dcp()
        self._validate_swa_dcp()
        # Read the fast-merge switch once per attention impl; 0 forces the
        # legacy dcp_a2a_fused path.
        self._dcp_fast_merge_enabled = bool(envs.VLLM_ASCEND_DCP_FAST_MERGE)
        self._dcp_fast_merge = None
        self._dcp_fast_sink = None
        self._dcp_prefill_kv_gather = None
        self._dcp_merge_groups_result = None
        self._dcp_fast_merge_used_logged = False
        self._dcp_fast_merge_fallback_logged = False
        self._dcp_overlap_used_logged = False
        self._dcp_overlap_rejected_logged = False
        self._dcp_prefill_fia_out_skip_logged = False
        self._dcp_prefill_fia_out_cache_logged = False
        self._dcp_prefill_fia_out_clear_logged = False
        self._dcp_decode_direct_out_used_logged = False
        self._dcp_decode_direct_out_fallback_logged = False
        self._dcp_decode_direct_out_disabled = set()
        self._dcp_prefill_fia_v2_disabled = set()
        self._dcp_prefill_fia_v2_enabled = None

    # ------------------------------------------------------------------
    # Standalone-DCP topology checks
    # ------------------------------------------------------------------
    def _reshape_and_cache_pcp_fast(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ):
        """Pure-prefill fast path: cache step slot view + direct scatter.

        Env VLLM_ASCEND_DCP_PREFILL_CACHE_FAST only. Returns None before any
        collective when the batch/layout is outside this c1 prefill-only case
        (caller falls back to the existing path). Default env=0 keeps the
        original base path untouched.
        """
        if len(kv_cache) <= 1:
            return None
        if int(getattr(attn_metadata, "num_decode_tokens", 0)) != 0:
            return None
        if getattr(self, "attn_type", None) == getattr(AttentionType, "ENCODER_DECODER", object()):
            return None
        if getattr(self, "kv_sharing_target_layer_name", None) is not None:
            return None
        if bool(getattr(self, "use_bnsd_kv_cache", False)):
            return None
        pcp_group = getattr(self, "pcp_group", None)
        if pcp_group is None or int(getattr(pcp_group, "world_size", 1)) <= 1:
            return None
        expanded_slot_mapping = getattr(attn_metadata, "slot_mapping", None)
        local_tokens = getattr(attn_metadata, "pcp_local_num_input_tokens", None)
        if not isinstance(expanded_slot_mapping, torch.Tensor) or local_tokens is None:
            return None
        local_tokens = int(local_tokens)
        pcp_size = int(pcp_group.world_size)
        total = pcp_size * local_tokens
        if local_tokens < 0 or expanded_slot_mapping.shape[0] < total:
            return None
        if key.shape[0] < local_tokens or value.shape[0] < local_tokens:
            return None
        sig = (
            expanded_slot_mapping.data_ptr(),
            tuple(expanded_slot_mapping.shape),
            tuple(expanded_slot_mapping.stride()),
            expanded_slot_mapping.dtype,
            str(expanded_slot_mapping.device),
            pcp_size,
            local_tokens,
            int(getattr(expanded_slot_mapping, "_version", 0)),
        )
        cached = getattr(attn_metadata, "_dcp_prefill_cache_step", None)
        if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == sig:
            cache_slot_mapping = cached[1]
        else:
            cache_slot_mapping = expanded_slot_mapping[:total]
            if not cache_slot_mapping.is_contiguous():
                cache_slot_mapping = cache_slot_mapping.contiguous()
            try:
                attn_metadata._dcp_prefill_cache_step = (sig, cache_slot_mapping)
            except Exception:
                pass
        key_local = key[:local_tokens]
        value_local = value[:local_tokens]
        if not key_local.is_contiguous():
            key_local = key_local.contiguous()
        if not value_local.is_contiguous():
            value_local = value_local.contiguous()
        cache_key = pcp_group.all_gather(key_local, dim=0)
        cache_value = pcp_group.all_gather(value_local, dim=0)
        if not cache_key.is_contiguous():
            cache_key = cache_key.contiguous()
        if not cache_value.is_contiguous():
            cache_value = cache_value.contiguous()
        if self.key_cache is None or self.value_cache is None:
            self.key_cache, self.value_cache = kv_cache[0], kv_cache[1]
        torch_npu.npu_scatter_pa_kv_cache(
            key=cache_key,
            value=cache_value,
            key_cache=self.key_cache,
            value_cache=self.value_cache,
            slot_mapping=cache_slot_mapping,
            cache_mode="Norm",
        )
        notify_kv_cache_written()
        return query, cache_key, cache_value, output

    def _reshape_and_cache_pcp(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ):
        """Gather PCP-local prefill K/V and write them to the KV cache.

        Default delegates to the base implementation (two PCP all-gathers,
        one for K and one for V). With VLLM_ASCEND_DCP_COMBINED_KV_GATHER=1
        K and V are concatenated on the head dimension and gathered in one
        collective, then sliced back into contiguous tensors; decode prefix
        and slot-mapping handling mirror vllm's _gather_prefill_cache_inputs.
        """
        if bool(envs.VLLM_ASCEND_DCP_PREFILL_CACHE_FAST):
            fast = self._reshape_and_cache_pcp_fast(query, key, value, kv_cache, attn_metadata, output)
            if fast is not None:
                return fast
        if not bool(envs.VLLM_ASCEND_DCP_COMBINED_KV_GATHER):
            return super()._reshape_and_cache_pcp(query, key, value, kv_cache, attn_metadata, output)
        if len(kv_cache) <= 1:
            return query, key, value, output
        expanded_slot_mapping = attn_metadata.slot_mapping
        local_num_input_tokens = attn_metadata.pcp_local_num_input_tokens
        assert local_num_input_tokens is not None, "PCP GQA metadata must be finalized before execution."
        if key.shape[0] < local_num_input_tokens:
            raise RuntimeError(
                f"PCP GQA input is shorter than the rank-local padded batch: {key.shape[0]} < {local_num_input_tokens}."
            )
        local_num_actual_tokens = attn_metadata.num_actual_tokens
        num_decode = get_pcp_num_replicated_tokens(
            attn_metadata.num_decode_tokens,
            getattr(self, "is_pcp_decode_sharded", False),
        )
        if num_decode > local_num_input_tokens:
            num_decode = local_num_input_tokens
        key_local = key[:local_num_input_tokens]
        value_local = value[:local_num_input_tokens]
        if num_decode == local_num_input_tokens:
            cache_key, cache_value = key_local, value_local
            cache_slot_mapping = expanded_slot_mapping[:num_decode]
        else:
            pcp_group = getattr(self, "pcp_group", None)
            pcp_size = int(getattr(pcp_group, "world_size", 1))
            prefill_key = key_local[num_decode:]
            prefill_value = value_local[num_decode:]
            together = torch.cat((prefill_key, prefill_value), dim=-1)
            gathered = pcp_group.all_gather(together.contiguous(), dim=0)
            head_dim = int(key_local.shape[-1])
            gathered_key = gathered[..., :head_dim].contiguous()
            gathered_value = gathered[..., head_dim:].contiguous()
            gathered_slot_mapping = expanded_slot_mapping[: pcp_size * local_num_input_tokens]
            if num_decode == 0:
                cache_key = gathered_key
                cache_value = gathered_value
                cache_slot_mapping = gathered_slot_mapping
            else:
                cache_key = torch.cat((key_local[:num_decode], gathered_key), dim=0)
                cache_value = torch.cat((value_local[:num_decode], gathered_value), dim=0)
                rank_slot_mappings = gathered_slot_mapping.view(pcp_size, local_num_input_tokens)
                cache_slot_mapping = torch.cat(
                    (
                        rank_slot_mappings[0, :num_decode],
                        rank_slot_mappings[:, num_decode:].flatten(),
                    )
                )
        try:
            attn_metadata.slot_mapping = cache_slot_mapping
            attn_metadata.num_actual_tokens = cache_key.shape[0]
            self.reshape_and_cache(query, cache_key, cache_value, kv_cache, attn_metadata, output)
        finally:
            attn_metadata.slot_mapping = expanded_slot_mapping
            attn_metadata.num_actual_tokens = local_num_actual_tokens
        return query, cache_key, cache_value, output

    def _validate_gqa_dcp(self) -> None:
        """Apply the GQA head-sharding rule for standalone DCP.

        With PCP disabled DCP reuses TP ranks and every DCP rank owns a
        sequence shard of the same KV heads, so TP must be a multiple of the
        total KV-head count and that ratio must be divisible by DCP. Stacked
        PCP+DCP reuses the PCP ranks instead and is validated upstream
        (GQA requires ``DCP == PCP``).
        """
        parallel = self.vllm_config.parallel_config
        if parallel.prefill_context_parallel_size > 1 or self.dcp_size <= 1:
            return
        model_config = self.vllm_config.model_config
        total_kv_heads = model_config.get_total_num_kv_heads()
        tp_size = parallel.tensor_parallel_size
        ratio = tp_size // total_kv_heads if total_kv_heads else 0
        if ratio < self.dcp_size or ratio % self.dcp_size != 0:
            raise ValueError(
                "IQuest-Q1 DCP requires (tensor_parallel_size // num_kv_heads) "
                "to be at least and a multiple of decode_context_parallel_size: "
                f"TP={tp_size}, num_kv_heads={total_kv_heads}, DCP={self.dcp_size}."
            )

    # ------------------------------------------------------------------
    # Sliding-window helpers
    # ------------------------------------------------------------------
    def _validate_swa_dcp(self) -> None:
        if self.sliding_window is None:
            return
        parallel = self.vllm_config.parallel_config
        interleave = parallel.cp_kv_cache_interleave_size
        if interleave != 1:
            raise ValueError(
                "IQuest-Q1 sliding-window layers with DCP require "
                "cp_kv_cache_interleave_size=1: the rank-local window "
                "(pre_tokens = sliding_window // dcp_size - 1) only matches the "
                f"original positions under token interleaving; got {interleave}."
            )
        if self.sliding_window % self.dcp_size != 0:
            raise ValueError(
                "IQuest-Q1 sliding-window layers with DCP require the window to "
                "be divisible by decode_context_parallel_size; got "
                f"{self.sliding_window} % {self.dcp_size}."
            )

    def _swa_window_kwargs(self, *, is_current: bool, causal: bool) -> dict:
        """FIA window kwargs for the sink model's sliding window.

        ``shard`` windows divide by ``dcp_size`` because each rank sees only
        its owned positions; ``current`` K/V are replicated and contiguous.
        """
        if self.sliding_window is None or not causal:
            return {}
        pre_tokens = self.sliding_window - 1 if is_current else self.sliding_window // self.dcp_size - 1
        return {"sparse_mode": 4, "pre_tokens": pre_tokens, "next_tokens": 0}

    # ------------------------------------------------------------------
    # DCP merge helpers
    # ------------------------------------------------------------------
    def _dcp_merge_groups(self) -> tuple[int, str, str | None]:
        """Mirror AscendAttentionDCPImpl._merge_dcp_attention_output sizing."""
        pcp_group = getattr(self, "pcp_group", None)
        if pcp_group is not None and pcp_group.world_size > 1:
            tp_size = self.tp_group.world_size if self.dcp_size > pcp_group.world_size else 1
            return tp_size, self.tp_group.unique_name, pcp_group.unique_name
        return self.dcp_size, (self.dcp_group.unique_name if self.dcp_size > 1 else ""), None

    def _cached_merge_groups(self) -> tuple[int, str, str | None]:
        """Cache the topology-derived merge groups per attention impl."""
        cached = getattr(self, "_dcp_merge_groups_result", None)
        if cached is None:
            cached = self._dcp_merge_groups()
            try:
                self._dcp_merge_groups_result = cached
            except Exception:
                pass
        return cached

    def _merge_dcp_output_and_lse(
        self,
        attn_output: torch.Tensor,
        softmax_lse: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Merge rank shards and return (output, merged LSE).

        ``dcp_a2a_fused(return_lse=True)`` requires FP32 operands and packs the
        merged LSE into the last feature slot; the sink needs that global LSE.
        """
        scatter_size, group_name, pcp_name = self._cached_merge_groups()
        merged = torch.ops.vllm.dcp_a2a_fused(
            attn_output.float(),
            softmax_lse.float(),
            scatter_size,
            1,
            group_name,
            pcp_name,
            return_lse=True,
        )
        return merged[..., :-1].to(attn_output.dtype).contiguous(), merged[..., -1:].contiguous()

    def _pack_dcp_partial(self, attn_output: torch.Tensor, softmax_lse: torch.Tensor) -> torch.Tensor:
        scatter_size, group_name, pcp_name = self._cached_merge_groups()
        return torch.ops.vllm.dcp_a2a_fused(
            attn_output.float(),
            softmax_lse.float(),
            scatter_size,
            1,
            group_name,
            pcp_name,
            defer_combine=True,
        )

    # ------------------------------------------------------------------
    # Eager fast decode merge (stacked PCP+DCP, scatter_size == 1)
    # ------------------------------------------------------------------
    def _fast_merge_enabled(self) -> bool:
        enabled = getattr(self, "_dcp_fast_merge_enabled", None)
        if enabled is None:
            enabled = bool(envs.VLLM_ASCEND_DCP_FAST_MERGE)
            self._dcp_fast_merge_enabled = enabled
        return enabled

    def _note_fast_merge_decision(self, used: bool, reason: str) -> None:
        attr = "_dcp_fast_merge_used_logged" if used else "_dcp_fast_merge_fallback_logged"
        if getattr(self, attr, False):
            return
        setattr(self, attr, True)
        if used:
            logger.warning("IQuest-Q1 DCP decode fast merge enabled (%s).", reason)
        else:
            logger.warning(
                "IQuest-Q1 DCP decode fast merge unavailable (%s); using legacy dcp_a2a_fused.",
                reason,
            )

    def _get_fast_decode_merge(self, scatter_size: int, pcp_group) -> FastDcpDecodeMerge:
        helper = getattr(self, "_dcp_fast_merge", None)
        if helper is None:
            helper = FastDcpDecodeMerge(
                pcp_group,
                scatter_size,
                getattr(pcp_group, "device_group", None),
                enabled=True,
            )
            self._dcp_fast_merge = helper
        return helper

    def _fast_decode_merge_context(self):
        """Return (context, reason) for the eager fast decode merge."""
        if not self._fast_merge_enabled():
            return None, "VLLM_ASCEND_DCP_FAST_MERGE=0"
        capturing = _extra_ctx_capturing()
        if capturing:
            return None, "graph capturing"
        if is_torch_compiling():
            return None, "torch.compile"
        pcp_group = getattr(self, "pcp_group", None)
        if pcp_group is None or getattr(pcp_group, "world_size", 1) <= 1:
            return None, "no PCP group"
        if getattr(self, "dcp_size", None) is None:
            return None, "missing DCP topology"
        try:
            scatter_size, _, pcp_name = self._cached_merge_groups()
        except AttributeError:
            return None, "DCP groups unavailable"
        if scatter_size != 1 or pcp_name is None:
            return None, f"unsupported scatter_size={scatter_size}"
        helper = self._get_fast_decode_merge(scatter_size, pcp_group)
        return (helper, scatter_size, pcp_group, capturing), ""

    def _try_fast_decode_merge(
        self,
        query: torch.Tensor,
        attn_output: torch.Tensor,
        softmax_lse: torch.Tensor,
        out=None,
    ):
        """Try the eager fast merge; return (output, lse, sink_fused) or None."""
        context, reason = self._fast_decode_merge_context()
        if context is None:
            self._note_fast_merge_decision(False, reason)
            return None
        helper, scatter_size, pcp_group, capturing = context
        sink = self._decode_sink_bundle(query)
        merged = helper.merge(
            attn_output,
            softmax_lse,
            scatter_size=scatter_size,
            capturing=capturing,
            compiling=False,
            sink=sink,
            out=out,
        )
        if merged is None:
            self._note_fast_merge_decision(
                False,
                f"unsupported inputs shape={tuple(attn_output.shape)} dtype={attn_output.dtype}",
            )
            return None
        self._note_fast_merge_decision(True, f"PCP world_size={pcp_group.world_size}")
        return merged

    def _decode_sink_bundle(self, query: torch.Tensor):
        sink_key = getattr(self, "_sink_key", None)
        if sink_key is None:
            return None
        return (query, sink_key, self.scale, self.num_kv_heads)

    def _note_decode_direct_out_decision(self, used: bool, reason: str) -> None:
        attr = "_dcp_decode_direct_out_used_logged" if used else "_dcp_decode_direct_out_fallback_logged"
        if getattr(self, attr, False):
            return
        setattr(self, attr, True)
        if used:
            logger.warning("IQuest-Q1 decode FIA .out direct write enabled (%s).", reason)
        else:
            logger.warning(
                "IQuest-Q1 decode FIA .out direct write unavailable (%s); falling back to pack + all-gather.",
                reason,
            )

    def _decode_direct_out_disabled(self, shape_key: tuple) -> bool:
        disabled = getattr(self, "_dcp_decode_direct_out_disabled", None)
        return bool(disabled is not None and shape_key in disabled)

    def _disable_decode_direct_out(self, shape_key: tuple) -> None:
        disabled = getattr(self, "_dcp_decode_direct_out_disabled", None)
        if disabled is None:
            disabled = set()
            try:
                self._dcp_decode_direct_out_disabled = disabled
            except Exception:
                return
        disabled.add(shape_key)

    def _decode_direct_shape_key(self, history_query, key, value, attn_metadata, kind) -> tuple:
        mask = getattr(attn_metadata, "attn_mask", None)
        return (
            history_query.device,
            int(history_query.shape[0]),
            int(history_query.shape[1]),
            int(history_query.shape[2]),
            history_query.dtype,
            key.dtype,
            value.dtype,
            bool(getattr(attn_metadata, "causal", False)),
            getattr(kind, "value", kind),
            getattr(self, "sliding_window", None),
            getattr(self, "num_kv_heads", 0),
            getattr(self, "head_size", 0),
            bool(getattr(self, "pcp_enabled", False)),
            (tuple(mask.shape), mask.dtype) if isinstance(mask, torch.Tensor) else None,
        )

    def _decode_fia_out_cache_key(self, history_query, key, value, fia_kwargs, stream_id) -> tuple:
        mask = fia_kwargs.get("atten_mask")
        mask_sig = (tuple(mask.shape), mask.dtype) if isinstance(mask, torch.Tensor) else None
        key_cache = getattr(self, "key_cache", None)
        block_size = key_cache.shape[1] if key_cache is not None and key_cache.ndim >= 2 else None
        # Token count and KV length are deliberately excluded: the max
        # workspace is a fixed function of the sparse mode/layout on 950DT.
        return (
            history_query.device,
            stream_id,
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            history_query.dtype,
            key.dtype,
            value.dtype,
            block_size,
            fia_kwargs.get("sparse_mode"),
            fia_kwargs.get("pre_tokens"),
            fia_kwargs.get("next_tokens"),
            float(self.scale),
            mask_sig,
        )

    def _try_direct_decode_fia_out(
        self,
        history_query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata,
        kind,
        num_heads: int,
        helper,
        sink_bundle,
    ):
        """Run FIA ``.out`` into a prepared workspace; return ws or None.

        Never starts a collective: on any failure the caller falls back to the
        non-out FIA + ``helper.merge`` pack path so every rank still issues
        exactly one all-gather.
        """
        prepare = getattr(helper, "prepare_attention_destination", None)
        if not callable(prepare):
            return None
        if not history_query.is_contiguous():
            self._note_decode_direct_out_decision(False, "non-contiguous decode query")
            return None
        shape_key = self._decode_direct_shape_key(history_query, key, value, attn_metadata, kind)
        if self._decode_direct_out_disabled(shape_key):
            return None
        ws = prepare(
            int(history_query.shape[0]),
            int(num_heads),
            int(history_query.shape[2]),
            history_query.dtype,
            torch.float32,
            history_query.device,
            capturing=False,
            compiling=False,
            sink=sink_bundle,
            out=None,
        )
        if ws is None:
            self._disable_decode_direct_out(shape_key)
            self._note_decode_direct_out_decision(
                False, f"prepare_attention_destination declined shape={tuple(history_query.shape)}"
            )
            return None
        try:
            fia_kwargs = self._eager_dcp_fia_kwargs(attn_metadata, kind, num_heads)
        except Exception:
            self._note_decode_direct_out_decision(False, "FIA kwargs unavailable")
            return None
        stream_id = _current_raw_stream(history_query.device)
        cache_key = self._decode_fia_out_cache_key(history_query, key, value, fia_kwargs, stream_id)
        workspace = _DECODE_FIA_OUT_CACHE.workspace(
            cache_key,
            lambda: torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                history_query, key, value, **fia_kwargs
            ),
        )
        if workspace is None:
            self._disable_decode_direct_out(shape_key)
            self._note_decode_direct_out_decision(False, "decode FIA max workspace unavailable")
            return None
        try:
            torch_npu.npu_fused_infer_attention_score.out(
                history_query,
                key,
                value,
                **fia_kwargs,
                workspace=workspace,
                out=[ws.send_out_view, ws.send_lse_view],
            )
        except Exception:
            _DECODE_FIA_OUT_CACHE.drop(cache_key)
            self._disable_decode_direct_out(shape_key)
            self._note_decode_direct_out_decision(
                False, f"FIA .out failed shape={tuple(history_query.shape)}"
            )
            return None
        self._note_decode_direct_out_decision(
            True, f"FIA .out direct write shape={tuple(history_query.shape)}"
        )
        return ws

    def _get_fast_sink_launcher(self) -> FastSinkApply:
        launcher = getattr(self, "_dcp_fast_sink", None)
        if launcher is None:
            launcher = FastSinkApply()
            self._dcp_fast_sink = launcher
        return launcher

    def _try_fast_sink(
        self,
        query: torch.Tensor,
        attn_output: torch.Tensor,
        lse: torch.Tensor,
        num_tokens: int,
    ) -> bool:
        sink_key = getattr(self, "_sink_key", None)
        if sink_key is None:
            return False
        launcher = self._get_fast_sink_launcher()
        return launcher.apply(
            query,
            attn_output,
            lse,
            sink_key,
            self.scale,
            num_tokens,
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
        )

    def _prefill_fast_sink_eligible(self, query, attn_output, lse, num_tokens, attn_metadata) -> bool | None:
        """Return cached FastSinkApply eligibility for a prefill step.

        ``None`` means the decision could not be cached/evaluated (for example
        a bare test double); the caller then keeps the original
        ``_try_fast_sink`` path unchanged.
        """
        sink_key = getattr(self, "_sink_key", None)
        if sink_key is None:
            return None
        required = ("scale", "num_heads", "num_kv_heads", "head_size")
        if any(getattr(self, name, None) is None for name in required):
            return None
        signature = (
            tuple(query.shape),
            query.dtype,
            query.device,
            tuple(query.stride()),
            tuple(attn_output.shape),
            attn_output.dtype,
            attn_output.device,
            tuple(attn_output.stride()),
            tuple(lse.shape),
            lse.dtype,
            lse.device,
            tuple(lse.stride()),
            tuple(sink_key.shape),
            sink_key.dtype,
            sink_key.device,
            tuple(sink_key.stride()),
            float(self.scale),
            int(self.num_heads),
            int(self.num_kv_heads),
            int(self.head_size),
            int(num_tokens),
        )
        cache = getattr(attn_metadata, "_dcp_prefill_sink_cache", None) if attn_metadata is not None else None
        if cache is not None and cache[0] == signature:
            return bool(cache[1])
        checker = getattr(FastSinkApply, "is_eligible", None)
        if not callable(checker):
            return None
        try:
            eligible = bool(
                checker(
                    query,
                    attn_output,
                    lse,
                    sink_key,
                    self.scale,
                    num_tokens,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_size,
                )
            )
        except Exception:
            return None
        if attn_metadata is not None:
            try:
                attn_metadata._dcp_prefill_sink_cache = (signature, eligible)
            except Exception:
                pass
        return eligible

    def _apply_prefill_sink(
        self,
        query: torch.Tensor,
        attn_output: torch.Tensor,
        lse: torch.Tensor,
        attn_metadata=None,
        state=None,
    ) -> None:
        num_tokens = attn_output.shape[0]
        if not self._fast_merge_enabled():
            self._apply_sink_key(query, attn_output, lse, num_tokens)
            return
        sink_key = getattr(self, "_sink_key", None)
        if state is None and attn_metadata is not None:
            candidate = getattr(attn_metadata, "_dcp_prefill_step_state", None)
            if isinstance(candidate, _PrefillFiaStepState) and candidate.key is not None:
                state = candidate
        if isinstance(state, _PrefillFiaStepState) and sink_key is not None:
            # Prepared layout path: eligibility/static layout were validated
            # once for this step; each layer only rebuilds views/alignments.
            launcher = self._get_fast_sink_launcher()
            if not state.sink_prepared_ready:
                prepared = None
                prepare = getattr(launcher, "prepare", None)
                if callable(prepare):
                    try:
                        prepared = prepare(
                            query,
                            attn_output,
                            lse,
                            sink_key,
                            self.scale,
                            num_tokens,
                            self.num_heads,
                            self.num_kv_heads,
                            self.head_size,
                        )
                    except Exception:
                        prepared = None
                state.sink_prepared = prepared
                state.sink_prepared_ready = True
            prepared = state.sink_prepared
            if prepared is None:
                self._apply_sink_key(query, attn_output, lse, num_tokens)
                return
            apply_prepared = getattr(launcher, "apply_prepared", None)
            if callable(apply_prepared):
                try:
                    if apply_prepared(
                        query,
                        attn_output,
                        lse,
                        sink_key,
                        self.scale,
                        num_tokens,
                        self.num_heads,
                        self.num_kv_heads,
                        self.head_size,
                        prepared,
                    ):
                        return
                except Exception:
                    pass
            if not self._try_fast_sink(query, attn_output, lse, num_tokens):
                self._apply_sink_key(query, attn_output, lse, num_tokens)
            return
        if attn_metadata is not None:
            eligible = self._prefill_fast_sink_eligible(query, attn_output, lse, num_tokens, attn_metadata)
            if eligible is False:
                self._apply_sink_key(query, attn_output, lse, num_tokens)
                return
        if not self._try_fast_sink(query, attn_output, lse, num_tokens):
            self._apply_sink_key(query, attn_output, lse, num_tokens)

    # ------------------------------------------------------------------
    # Attention stages
    # ------------------------------------------------------------------
    def _compose_dcp_fia_kwargs(
        self,
        attn_metadata: AscendAttentionDCPMetadata,
        attention_kind: CPKVScope,
        num_heads: int,
        params: dict,
    ) -> dict:
        is_current = attention_kind == CPKVScope.CURRENT
        window = self._swa_window_kwargs(is_current=is_current, causal=attn_metadata.causal)
        if window:
            kwargs = {
                "num_heads": num_heads,
                "num_key_value_heads": self.num_kv_heads,
                "input_layout": "TND",
                # sparse_mode=4 still requires a non-empty mask operand.
                "atten_mask": attn_metadata.attn_mask,
                "scale": self.scale,
                "antiquant_mode": 0,
                "antiquant_scale": None,
                "softmax_lse_flag": True,
                **params,
                **window,
            }
        else:
            kwargs = {
                "num_heads": num_heads,
                "num_key_value_heads": self.num_kv_heads,
                "input_layout": "TND",
                "atten_mask": attn_metadata.attn_mask if is_current and attn_metadata.causal else None,
                "sparse_mode": 3 if is_current and attn_metadata.causal else 0,
                "scale": self.scale,
                "antiquant_mode": 0,
                "antiquant_scale": None,
                "softmax_lse_flag": True,
                **params,
            }
        if not is_current:
            assert self.key_cache is not None
            kwargs["block_size"] = self.key_cache.shape[1]
            kwargs["inner_precise"] = 1
        return kwargs

    def _eager_dcp_fia_kwargs(
        self,
        attn_metadata: AscendAttentionDCPMetadata,
        attention_kind: CPKVScope,
        num_heads: int,
    ) -> dict:
        """Build (and cache per-step) eager FIA kwargs without the provider.

        The cache lives on the per-step metadata object and is keyed by a
        signature covering every value that feeds the kwargs, so in-place
        metadata mutation invalidates it; the 88 layers of one step reuse a
        single dict instead of rebuilding it and calling ``.tolist()``.
        """
        decode = attn_metadata.decode
        assert decode is not None and decode.actual_seq_lengths_q is not None
        query_lens = decode.actual_seq_lengths_q
        mask = attn_metadata.attn_mask
        if attention_kind == CPKVScope.CURRENT:
            block_table = None
        else:
            block_table = decode.block_tables
        seq_lens_list = getattr(decode, "seq_lens_list", None)
        history_lens = getattr(decode, "cp_history_seq_len", None)
        num_computed = getattr(decode, "num_computed_tokens_of_dcp", None)
        dcp_rank = getattr(self, "dcp_rank", 0)
        kv_lens_pre = None
        if attention_kind == CPKVScope.FULL and seq_lens_list is None:
            if num_computed is not None:
                kv_lens_pre = num_computed[:, dcp_rank].tolist()
        signature = (
            attention_kind,
            getattr(self, "sliding_window", None),
            num_heads,
            self.num_kv_heads,
            float(self.scale),
            bool(attn_metadata.causal),
            tuple(query_lens),
            tuple(seq_lens_list) if seq_lens_list is not None else None,
            tuple(history_lens) if history_lens is not None else None,
            tuple(kv_lens_pre) if kv_lens_pre is not None else None,
            id(block_table) if block_table is not None else None,
            id(mask) if mask is not None else None,
            id(num_computed) if num_computed is not None else None,
            getattr(num_computed, "shape", None) if num_computed is not None else None,
            dcp_rank,
        )
        cache = getattr(attn_metadata, "_dcp_fia_kwargs_cache", None)
        if cache is None:
            cache = {}
            try:
                attn_metadata._dcp_fia_kwargs_cache = cache
            except Exception:
                cache = None
        if cache is not None:
            cached = cache.get(signature)
            if cached is not None:
                return cached
        if attention_kind == CPKVScope.CURRENT:
            kv_lens = query_lens
        elif attention_kind == CPKVScope.HISTORY:
            assert history_lens is not None
            kv_lens = history_lens
        else:
            if kv_lens_pre is not None:
                kv_lens = kv_lens_pre
            else:
                assert num_computed is not None
                kv_lens = num_computed[:, dcp_rank].tolist()
        params = {
            "actual_seq_lengths": query_lens,
            "actual_seq_lengths_kv": kv_lens,
            "block_table": block_table,
        }
        kwargs = self._compose_dcp_fia_kwargs(attn_metadata, attention_kind, num_heads, params)
        if cache is not None:
            if len(cache) >= _FIA_KWARGS_CACHE_LIMIT:
                cache.clear()
            cache[signature] = kwargs
        return kwargs

    def _run_dcp_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendAttentionDCPMetadata,
        attention_kind: CPKVScope,
        num_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not _extra_ctx_capturing():
            if self._fast_merge_enabled():
                kwargs = self._eager_dcp_fia_kwargs(attn_metadata, attention_kind, num_heads)
            else:
                provider = DCPFIAParamProvider(self._graph_metadata_layer_name(), self.dcp_rank, attention_kind)
                params = provider.resolve({provider.metadata_layer_name: attn_metadata})
                kwargs = self._compose_dcp_fia_kwargs(attn_metadata, attention_kind, num_heads, params)
            return torch_npu.npu_fused_infer_attention_score(query, key, value, **kwargs)

        # Match attention_v1: keep addresses stable and update only runtime
        # lengths/block tables through UpdatableGraph parameter providers.
        provider = DCPFIAParamProvider(self._graph_metadata_layer_name(), self.dcp_rank, attention_kind)
        params = provider.resolve({provider.metadata_layer_name: attn_metadata})
        kwargs = self._compose_dcp_fia_kwargs(attn_metadata, attention_kind, num_heads, params)
        workspace = get_capture_resource(
            (DCPFIAParamProvider, attention_kind, num_heads, self.num_kv_heads),
            lambda: torch_npu._npu_fused_infer_attention_score_get_max_workspace(query, key, value, **kwargs),
            self._use_max_workspace_for_fia_graph,
        )
        output = torch.empty_like(query)
        lse = torch.empty((query.shape[0], num_heads, 1), dtype=torch.float32, device=query.device)
        register_task(
            torch_npu.npu_fused_infer_attention_score.out,
            {
                "query": query,
                "key": key,
                "value": value,
                **kwargs,
                "workspace": workspace,
                "out": [output, lse],
            },
            provider,
        )
        return output, lse

    def _get_prefill_kv_gather(self) -> PrefillKVGather | None:
        gather = getattr(self, "_dcp_prefill_kv_gather", None)
        if gather is None:
            gather = PrefillKVGather()
            try:
                self._dcp_prefill_kv_gather = gather
            except Exception:
                pass
        return gather

    @staticmethod
    def _prefill_kv_slice_bounds(indices, key_rows: int | None = None):
        """Return (start, end) when indices is a contiguous ascending range."""
        if not isinstance(indices, torch.Tensor) or indices.ndim != 1 or indices.numel() <= 0:
            return None
        if indices.dtype not in (torch.int32, torch.int64):
            return None
        try:
            vals = indices.detach().to("cpu", copy=True).tolist()
        except Exception:
            return None
        start = int(vals[0])
        end = start + len(vals)
        if start < 0 or (key_rows is not None and end > int(key_rows)):
            return None
        if any(int(v) != start + i for i, v in enumerate(vals)):
            return None
        return (start, end)

    def _gather_prefill_kv(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        indices: torch.Tensor,
        use_fast: bool | None = None,
        slice_bounds: tuple[int, int] | None = None,
    ):
        if bool(envs.VLLM_ASCEND_DCP_PREFILL_KV_SLICE):
            rows = int(key.shape[0]) if isinstance(key, torch.Tensor) and key.ndim > 0 else None
            if slice_bounds is None:
                slice_bounds = self._prefill_kv_slice_bounds(indices, rows)
            if isinstance(slice_bounds, tuple) and len(slice_bounds) == 2:
                start, end = int(slice_bounds[0]), int(slice_bounds[1])
                if (
                    0 <= start <= end
                    and rows is not None
                    and end <= rows
                    and isinstance(value, torch.Tensor)
                    and value.ndim > 0
                    and value.shape[0] >= end
                ):
                    return key[start:end], value[start:end]
        if use_fast is None:
            use_fast = self._fast_merge_enabled() and self._prefill_kv_gather_allowed()
        if use_fast:
            gather = self._get_prefill_kv_gather()
            gathered = gather.run(key, value, indices) if gather is not None else None
            if gathered is not None:
                return gathered
        return torch.index_select(key, 0, indices), torch.index_select(value, 0, indices)

    def _prefill_kv_gather_allowed(self) -> bool:
        return bool(_PREFILL_KV_GATHER_ENABLED)

    def _prefill_kv_gather_eligible(self, key, value, indices) -> bool:
        if not self._prefill_kv_gather_allowed():
            return False
        try:
            return bool(PrefillKVGather.is_eligible(key, value, indices))
        except Exception:
            return False

    def _prefill_fia_out_enabled(self) -> bool:
        cached = getattr(self, "_dcp_prefill_fia_out_enabled", None)
        if cached is None:
            cached = bool(is_950())
            try:
                self._dcp_prefill_fia_out_enabled = cached
            except Exception:
                pass
        return cached

    def _prefill_fia_out_static_ok(self, local_query) -> bool:
        if not self._fast_merge_enabled():
            return False
        if _extra_ctx_capturing() or is_torch_compiling():
            return False
        if not self._prefill_fia_out_enabled():
            return False
        if not isinstance(local_query, torch.Tensor):
            return False
        if local_query.dtype != torch.bfloat16 or not local_query.is_contiguous():
            return False
        if int(local_query.shape[0]) > _MAX_PREFILL_FIA_OUT_TOKENS:
            return False
        return True

    def _prefill_fia_workspace_key(
        self,
        local_query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        fia_kwargs: dict,
        stream_id,
    ) -> tuple:
        mask = fia_kwargs.get("atten_mask")
        mask_sig = (tuple(mask.shape), mask.dtype) if isinstance(mask, torch.Tensor) else None
        return (
            local_query.device,
            stream_id,
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            local_query.dtype,
            key.dtype,
            value.dtype,
            mask_sig,
            fia_kwargs.get("sparse_mode"),
            fia_kwargs.get("pre_tokens"),
            fia_kwargs.get("next_tokens"),
            float(self.scale),
            int(local_query.shape[0]),
            int(key.shape[0]),
            int(value.shape[0]),
            _lengths_digest(fia_kwargs.get("actual_seq_lengths")),
            _lengths_digest(fia_kwargs.get("actual_seq_lengths_kv")),
        )

    def _note_prefill_fia_out_skip(self, reason: str) -> None:
        if getattr(self, "_dcp_prefill_fia_out_skip_logged", False):
            return
        self._dcp_prefill_fia_out_skip_logged = True
        logger.warning("IQuest-Q1 prefill FIA .out skipped (%s); using plain FIA.", reason)

    def _note_prefill_fia_out_cached(self) -> None:
        if getattr(self, "_dcp_prefill_fia_out_cache_logged", False):
            return
        self._dcp_prefill_fia_out_cache_logged = True
        stats = _PREFILL_FIA_OUT_CACHE.stats()
        logger.warning(
            "IQuest-Q1 prefill FIA .out cache active: workspaces=%d workspace_bytes=%d "
            "lse=%d lse_bytes=%d total_bytes=%d.",
            stats["workspaces"],
            stats["workspace_bytes"],
            stats["lse"],
            stats["lse_bytes"],
            stats["total_bytes"],
        )

    def _clear_prefill_fia_out_cache(self, reason: str) -> None:
        freed = _PREFILL_FIA_OUT_CACHE.clear()
        if freed > 0 and not getattr(self, "_dcp_prefill_fia_out_clear_logged", False):
            self._dcp_prefill_fia_out_clear_logged = True
            logger.warning("IQuest-Q1 cleared prefill FIA .out cache (%s, freed %d bytes).", reason, freed)

    def _invalidate_prefill_step_state(self, state) -> None:
        if isinstance(state, _PrefillFiaStepState):
            state.invalidate()

    def _maybe_clear_prefill_fia_out_cache(self, attn_metadata) -> None:
        local_tokens = int(getattr(attn_metadata, "num_actual_tokens", 0)) - int(
            getattr(attn_metadata, "num_decode_tokens", 0)
        )
        if local_tokens > _MAX_PREFILL_FIA_OUT_TOKENS:
            self._clear_prefill_fia_out_cache("large prefill step")
            self._invalidate_prefill_step_state(getattr(attn_metadata, "_dcp_prefill_step_state", None))

    @staticmethod
    def _cheap_lengths_digest(lengths):
        """Cheap hashable digest for the step key (full digest stays fallback)."""
        if lengths is None:
            return None
        if isinstance(lengths, (list, tuple)):
            if len(lengths) <= 64:
                return tuple(lengths)
            return (len(lengths), lengths[0], lengths[-1])
        if isinstance(lengths, torch.Tensor):
            # Avoid .tolist()/host sync in the per-layer step key; tensor
            # identity/shape changes cover the DCP metadata paths.
            return ("tensor", id(lengths), tuple(lengths.shape), lengths.dtype)
        try:
            return tuple(lengths)
        except Exception:
            return repr(lengths)

    def _prefill_step_key(
        self,
        attn_metadata: AscendAttentionDCPMetadata,
        local_query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        query_lens,
        kv_lens,
        indices,
        causal: bool,
    ) -> tuple:
        mask = getattr(attn_metadata, "attn_mask", None)
        prefill = getattr(attn_metadata, "prefill", None)
        return (
            id(prefill),
            id(mask),
            id(indices) if indices is not None else None,
            tuple(local_query.shape),
            local_query.dtype,
            local_query.device,
            tuple(key.shape),
            key.dtype,
            key.device,
            tuple(value.shape),
            value.dtype,
            value.device,
            int(getattr(attn_metadata, "num_decode_tokens", 0)),
            int(getattr(attn_metadata, "num_actual_tokens", 0)),
            _current_raw_stream(local_query.device),
            _extra_ctx_capturing(),
            is_torch_compiling(),
            bool(getattr(self, "pcp_enabled", False)),
            getattr(self, "sliding_window", None),
            bool(causal),
            getattr(self, "num_heads", None),
            getattr(self, "num_kv_heads", None),
            getattr(self, "head_size", None),
            float(getattr(self, "scale", 0.0)),
            self._fast_merge_enabled(),
            self._prefill_fia_out_enabled(),
            self._prefill_fia_v2_config_enabled(),
            self._cheap_lengths_digest(query_lens),
            self._cheap_lengths_digest(kv_lens),
        )

    def _prefill_step_state_lookup(
        self,
        attn_metadata: AscendAttentionDCPMetadata,
        local_query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        query_lens,
        kv_lens,
        indices,
        causal: bool,
    ) -> _PrefillFiaStepState:
        step_key = self._prefill_step_key(
            attn_metadata,
            local_query,
            key,
            value,
            query_lens,
            kv_lens,
            indices,
            causal,
        )
        state = getattr(attn_metadata, "_dcp_prefill_step_state", None) if attn_metadata is not None else None
        if isinstance(state, _PrefillFiaStepState) and state.key == step_key:
            return state
        entry = self._prefill_fia_cache_lookup(
            attn_metadata,
            local_query,
            key,
            value,
            query_lens,
            kv_lens,
            indices,
            causal,
        )
        state = _PrefillFiaStepState(step_key, entry)
        if attn_metadata is not None:
            try:
                attn_metadata._dcp_prefill_step_state = state
            except Exception:
                pass
        return state

    def _prefill_fia_v2_config_enabled(self) -> bool:
        cached = getattr(self, "_dcp_prefill_fia_v2_enabled", None)
        if cached is None:
            cached = bool(_PREFILL_FIA_V2_ENABLED and is_950())
            try:
                self._dcp_prefill_fia_v2_enabled = cached
            except Exception:
                pass
        return cached

    def _prefill_fia_v2_available(self) -> bool:
        if not self._prefill_fia_v2_config_enabled():
            return False
        op = getattr(torch_npu, "npu_fused_infer_attention_score_v2", None)
        ws_op = getattr(torch_npu, "_npu_fused_infer_attention_score_v2_get_max_workspace", None)
        return callable(getattr(op, "out", None)) and callable(ws_op)

    @staticmethod
    def _compose_prefill_fia_v2_kwargs(fia_kwargs: dict) -> dict | None:
        try:
            sparse_mode = fia_kwargs.get("sparse_mode")
            pre_tokens = fia_kwargs.get("pre_tokens")
            if pre_tokens is None:
                pre_tokens = _PREFILL_FIA_V2_PRE_TOKENS_FULL
            return {
                "num_query_heads": fia_kwargs["num_heads"],
                "num_key_value_heads": fia_kwargs["num_key_value_heads"],
                "input_layout": fia_kwargs["input_layout"],
                "pre_tokens": pre_tokens,
                "next_tokens": fia_kwargs.get("next_tokens", 0),
                "atten_mask": fia_kwargs.get("atten_mask"),
                "sparse_mode": sparse_mode if sparse_mode is not None else 3,
                "softmax_scale": fia_kwargs["scale"],
                "block_table": None,
                "block_size": _PREFILL_FIA_V2_BLOCK_SIZE,
                "actual_seq_qlen": fia_kwargs["actual_seq_lengths"],
                "actual_seq_kvlen": fia_kwargs["actual_seq_lengths_kv"],
                "return_softmax_lse": True,
            }
        except Exception:
            return None

    def _prefill_fia_v2_shape_key(self, local_query, key, value, fia_kwargs) -> tuple:
        mask = fia_kwargs.get("atten_mask")
        return (
            tuple(local_query.shape),
            local_query.dtype,
            key.dtype,
            value.dtype,
            (tuple(mask.shape), mask.dtype) if isinstance(mask, torch.Tensor) else None,
            fia_kwargs.get("sparse_mode"),
            fia_kwargs.get("pre_tokens"),
            fia_kwargs.get("next_tokens"),
        )

    def _prefill_fia_v2_disabled_for(self, shape_key: tuple) -> bool:
        disabled = getattr(self, "_dcp_prefill_fia_v2_disabled", None)
        return bool(disabled is not None and shape_key in disabled)

    def _disable_prefill_fia_v2(self, shape_key: tuple) -> None:
        disabled = getattr(self, "_dcp_prefill_fia_v2_disabled", None)
        if disabled is None:
            disabled = set()
            try:
                self._dcp_prefill_fia_v2_disabled = disabled
            except Exception:
                return
        disabled.add(shape_key)

    def _prefill_fia_signature(
        self,
        attn_metadata: AscendAttentionDCPMetadata,
        local_query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        query_lens,
        kv_lens,
        indices,
        causal: bool,
    ) -> tuple:
        mask = getattr(attn_metadata, "attn_mask", None)
        mask_sig = (id(mask), tuple(mask.shape), mask.dtype) if isinstance(mask, torch.Tensor) else None
        indices_sig = None
        if isinstance(indices, torch.Tensor):
            indices_sig = (id(indices), tuple(indices.shape), indices.dtype)
        return (
            _current_raw_stream(local_query.device),
            tuple(local_query.shape),
            local_query.dtype,
            local_query.device,
            tuple(key.shape),
            key.dtype,
            key.device,
            tuple(value.shape),
            value.dtype,
            value.device,
            bool(getattr(self, "pcp_enabled", False)),
            mask_sig,
            bool(causal),
            getattr(self, "sliding_window", None),
            int(attn_metadata.num_decode_tokens),
            int(attn_metadata.num_actual_tokens),
            _lengths_digest(query_lens),
            _lengths_digest(kv_lens),
            indices_sig,
            _extra_ctx_capturing(),
            is_torch_compiling(),
            getattr(self, "num_heads", None),
            getattr(self, "num_kv_heads", None),
            getattr(self, "head_size", None),
            float(getattr(self, "scale", 0.0)),
            self._prefill_fia_out_enabled(),
        )

    def _build_prefill_fia_entry(
        self,
        attn_metadata: AscendAttentionDCPMetadata,
        local_query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        query_lens,
        kv_lens,
        indices,
        causal: bool,
        signature: tuple,
    ) -> dict:
        window = self._swa_window_kwargs(is_current=True, causal=causal)
        mask = getattr(attn_metadata, "attn_mask", None)
        fia_kwargs = {
            "num_heads": self.num_heads,
            "num_key_value_heads": self.num_kv_heads,
            "input_layout": "TND",
            "scale": self.scale,
            "antiquant_mode": 0,
            "antiquant_scale": None,
            "softmax_lse_flag": True,
            "actual_seq_lengths": query_lens,
            "actual_seq_lengths_kv": kv_lens,
        }
        if window:
            # sparse_mode=4 still requires a non-empty mask operand.
            fia_kwargs["atten_mask"] = mask
            fia_kwargs.update(window)
        else:
            fia_kwargs["atten_mask"] = mask if causal else None
            fia_kwargs["sparse_mode"] = 3 if causal else 0
        stream_id = signature[0]
        if getattr(self, "pcp_enabled", False) and isinstance(indices, torch.Tensor):
            key_rows = int(indices.numel())
        else:
            key_rows = int(local_query.shape[0])
        kv_shape = tuple(int(dim) for dim in key.shape[1:]) if key.ndim >= 3 else ()
        expected_key_shape = (key_rows, *kv_shape)
        workspace_key = (
            local_query.device,
            stream_id,
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            local_query.dtype,
            key.dtype,
            value.dtype,
            (tuple(mask.shape), mask.dtype) if isinstance(mask, torch.Tensor) else None,
            fia_kwargs.get("sparse_mode"),
            fia_kwargs.get("pre_tokens"),
            fia_kwargs.get("next_tokens"),
            float(self.scale),
            int(local_query.shape[0]),
            key_rows,
            key_rows,
            _lengths_digest(fia_kwargs.get("actual_seq_lengths")),
            _lengths_digest(fia_kwargs.get("actual_seq_lengths_kv")),
        )
        use_fast_gather = False
        if getattr(self, "pcp_enabled", False) and indices is not None:
            use_fast_gather = self._prefill_kv_gather_eligible(key, value, indices)
        kv_slice_bounds = None
        if (
            bool(envs.VLLM_ASCEND_DCP_PREFILL_KV_SLICE)
            and getattr(self, "pcp_enabled", False)
            and isinstance(indices, torch.Tensor)
        ):
            key_rows = int(key.shape[0]) if isinstance(key, torch.Tensor) and key.ndim > 0 else None
            kv_slice_bounds = self._prefill_kv_slice_bounds(indices, key_rows)
        tokens_exceeded = int(local_query.shape[0]) > _MAX_PREFILL_FIA_OUT_TOKENS
        static_out_ok = False if tokens_exceeded else self._prefill_fia_out_static_ok(local_query)
        fia_v2_kwargs = None
        if (
            static_out_ok
            and bool(causal)
            and self._prefill_fia_v2_available()
            and not self._prefill_fia_v2_disabled_for(
                self._prefill_fia_v2_shape_key(local_query, key, value, fia_kwargs)
            )
        ):
            candidate = self._compose_prefill_fia_v2_kwargs(fia_kwargs)
            if candidate is not None:
                fia_v2_kwargs = candidate
        return {
            "fia_kwargs": fia_kwargs,
            "workspace_key": workspace_key,
            "expected_key_shape": expected_key_shape,
            "use_fast_gather": use_fast_gather,
            "kv_slice_bounds": kv_slice_bounds,
            "static_out_ok": static_out_ok,
            "tokens_exceeded": tokens_exceeded,
            "window": window,
            "fia_v2_kwargs": fia_v2_kwargs,
        }

    def _prefill_fia_cache_lookup(
        self,
        attn_metadata: AscendAttentionDCPMetadata,
        local_query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        query_lens,
        kv_lens,
        indices,
        causal: bool,
    ) -> dict:
        signature = self._prefill_fia_signature(
            attn_metadata,
            local_query,
            key,
            value,
            query_lens,
            kv_lens,
            indices,
            causal,
        )
        cache = getattr(attn_metadata, "_dcp_prefill_fia_cache", None)
        if cache is None:
            cache = {}
            try:
                attn_metadata._dcp_prefill_fia_cache = cache
            except Exception:
                cache = None
        if cache is not None:
            cached = cache.get(signature)
            if cached is not None:
                return cached
        entry = self._build_prefill_fia_entry(
            attn_metadata,
            local_query,
            key,
            value,
            query_lens,
            kv_lens,
            indices,
            causal,
            signature,
        )
        if cache is not None:
            if len(cache) >= _PREFILL_META_CACHE_LIMIT:
                cache.clear()
            cache[signature] = entry
        return entry

    def _prefill_fia_out_dest(
        self, out, local_query: torch.Tensor, entry: dict | None = None, state=None
    ):
        if out is None:
            return None
        if entry is not None and entry.get("tokens_exceeded"):
            self._note_prefill_fia_out_skip(
                f"local_query_tokens={int(local_query.shape[0])} > {_MAX_PREFILL_FIA_OUT_TOKENS}"
            )
            self._clear_prefill_fia_out_cache("large prefill")
            self._invalidate_prefill_step_state(state)
            return None
        if entry is not None:
            if not entry.get("static_out_ok", False):
                return None
        elif not self._prefill_fia_out_static_ok(local_query):
            return None
        if not isinstance(out, torch.Tensor):
            return None
        if out.dtype != torch.bfloat16 or out.device != local_query.device:
            return None
        if out.shape != local_query.shape or not out.is_contiguous():
            return None
        return out

    def _run_prefill_fia_out(
        self,
        local_query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        fia_kwargs: dict,
        dest: torch.Tensor,
        workspace_key: tuple | None = None,
        state=None,
        fia_v2_kwargs: dict | None = None,
    ):
        if int(local_query.shape[0]) > _MAX_PREFILL_FIA_OUT_TOKENS:
            self._note_prefill_fia_out_skip(
                f"local_query_tokens={int(local_query.shape[0])} > {_MAX_PREFILL_FIA_OUT_TOKENS}"
            )
            self._clear_prefill_fia_out_cache("large prefill")
            self._invalidate_prefill_step_state(state)
            return None
        state_entry = getattr(state, "entry", None) if isinstance(state, _PrefillFiaStepState) else None
        state_static_ok = isinstance(state_entry, dict) and bool(state_entry.get("static_out_ok", False))
        if (
            (not state_static_ok and not self._prefill_fia_out_static_ok(local_query))
            or not isinstance(dest, torch.Tensor)
            or dest.dtype != torch.bfloat16
            or dest.device != local_query.device
            or dest.shape != local_query.shape
            or not dest.is_contiguous()
            or key.dtype != torch.bfloat16
            or value.dtype != torch.bfloat16
            or not key.is_contiguous()
            or not value.is_contiguous()
        ):
            self._clear_prefill_fia_out_cache("ineligible prefill FIA .out inputs")
            self._invalidate_prefill_step_state(state)
            return None
        device = local_query.device
        # Fast reuse path: the step state already holds the cached workspace
        # and LSE for the same (stream, shape, lengths); skip the per-layer
        # stream query and cache lookups.
        cache = _PREFILL_FIA_OUT_CACHE
        state_ws = None
        state_lse = None
        state_key = None
        expected_key = None
        if workspace_key is not None:
            expected_key = (*workspace_key, "fia_v2") if fia_v2_kwargs is not None else workspace_key
        if isinstance(state, _PrefillFiaStepState):
            if state.cache_generation != cache.generation:
                state.drop_tensors()
                state.cache_generation = cache.generation
            if (
                state.workspace is not None
                and state.lse is not None
                and expected_key is not None
                and state.workspace_key == expected_key
            ):
                state_ws = state.workspace
                state_lse = state.lse
                state_key = state.workspace_key
        if state_ws is not None and state_lse is not None:
            workspace = state_ws
            lse = state_lse
            effective_key = state_key
        else:
            stream_id = _current_raw_stream(device)
            if workspace_key is None:
                workspace_key = self._prefill_fia_workspace_key(local_query, key, value, fia_kwargs, stream_id)
            effective_key = (*workspace_key, "fia_v2") if fia_v2_kwargs is not None else workspace_key
            if not cache.has_workspace(effective_key):
                # Only probe free HBM on a workspace cache miss; a hot buffer
                # is already accounted for in the allocator's heuristics.
                free_bytes = _npu_free_memory_bytes(device)
                if free_bytes is not None and free_bytes < _PREFILL_FIA_OUT_MIN_FREE_BYTES:
                    self._note_prefill_fia_out_skip(
                        f"free HBM {free_bytes} < {_PREFILL_FIA_OUT_MIN_FREE_BYTES}"
                    )
                    self._clear_prefill_fia_out_cache("low free HBM")
                    self._invalidate_prefill_step_state(state)
                    return None
            if fia_v2_kwargs is not None:
                create_workspace = lambda: torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(
                    local_query, key, value, **fia_v2_kwargs
                )
            else:
                create_workspace = lambda: torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                    local_query, key, value, **fia_kwargs
                )
            workspace = cache.workspace(effective_key, create_workspace)
            if workspace is None:
                self._clear_prefill_fia_out_cache("workspace over budget")
                self._invalidate_prefill_step_state(state)
                return None
            lse_shape = (int(local_query.shape[0]), self.num_heads, 1)
            lse = cache.lse_buffer((device, stream_id, lse_shape), lse_shape, device)
            if lse is None:
                self._clear_prefill_fia_out_cache("LSE over budget")
                self._invalidate_prefill_step_state(state)
                return None
            if isinstance(state, _PrefillFiaStepState):
                state.workspace_key = effective_key
                state.workspace = workspace
                state.lse = lse
                state.cache_generation = cache.generation
        try:
            if fia_v2_kwargs is not None:
                torch_npu.npu_fused_infer_attention_score_v2.out(
                    local_query,
                    key,
                    value,
                    **fia_v2_kwargs,
                    workspace=workspace,
                    out=[dest, lse],
                )
            else:
                torch_npu.npu_fused_infer_attention_score.out(
                    local_query,
                    key,
                    value,
                    **fia_kwargs,
                    workspace=workspace,
                    out=[dest, lse],
                )
        except Exception:
            # A stale/too-small max workspace or unsupported .out signature:
            # drop it and let the caller fall back to the plain/v1 FIA call.
            if effective_key is not None:
                _PREFILL_FIA_OUT_CACHE.drop_workspace(effective_key)
            self._invalidate_prefill_step_state(state)
            return None
        self._note_prefill_fia_out_cached()
        return dest, lse

    def _forward_prefill_current_kv(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendAttentionDCPMetadata,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Small causal prefills use the FIA v2 dense .out path (bitwise
        # parity with v1 dense verified on 44.14 for c1/c4/2K SWA and full
        # multi-segment shapes); v1 .out and plain v1 remain automatic
        # fallbacks for large/uncached shapes or any v2 failure.
        prefill = attn_metadata.prefill
        assert prefill is not None and prefill.actual_seq_lengths_q is not None
        query_lens = prefill.actual_seq_lengths_q
        local_query = query[attn_metadata.num_decode_tokens : attn_metadata.num_actual_tokens].contiguous()
        causal = attn_metadata.causal
        indices = None
        if self.pcp_enabled:
            assert prefill.pcp_current_kv_indices is not None and prefill.pcp_actual_seq_lengths_kv is not None
            indices = prefill.pcp_current_kv_indices
            kv_lens = prefill.pcp_actual_seq_lengths_kv
        else:
            kv_lens = query_lens
        if self._fast_merge_enabled():
            state = self._prefill_step_state_lookup(
                attn_metadata,
                local_query,
                key,
                value,
                query_lens,
                kv_lens,
                indices,
                causal,
            )
            entry = state.entry
            if self.pcp_enabled:
                key, value = self._gather_prefill_kv(
                    key,
                    value,
                    indices,
                    entry["use_fast_gather"],
                    slice_bounds=entry.get("kv_slice_bounds"),
                )
            else:
                key = key[attn_metadata.num_decode_tokens : attn_metadata.num_actual_tokens].contiguous()
                value = value[attn_metadata.num_decode_tokens : attn_metadata.num_actual_tokens].contiguous()
            record_attention_compute_start()
            fia_kwargs = entry["fia_kwargs"]
            dest = self._prefill_fia_out_dest(out, local_query, entry=entry, state=state)
            if dest is not None:
                expected_key_shape = entry["expected_key_shape"]
                actual_shape_ok = tuple(key.shape) == expected_key_shape and tuple(value.shape) == expected_key_shape
                ws_key = entry["workspace_key"] if actual_shape_ok else None
                fia_v2_kwargs = entry.get("fia_v2_kwargs")
                if fia_v2_kwargs is not None and actual_shape_ok:
                    result = self._run_prefill_fia_out(
                        local_query,
                        key,
                        value,
                        fia_kwargs,
                        dest,
                        workspace_key=ws_key,
                        state=state,
                        fia_v2_kwargs=fia_v2_kwargs,
                    )
                    if result is not None:
                        return result
                    # v2 failed before any external side effect: disable it for
                    # this step/shape and retry with the proven v1 .out path.
                    self._disable_prefill_fia_v2(
                        self._prefill_fia_v2_shape_key(local_query, key, value, fia_kwargs)
                    )
                    entry["fia_v2_kwargs"] = None
                    self._invalidate_prefill_step_state(state)
                    state = _PrefillFiaStepState(
                        self._prefill_step_key(
                            attn_metadata,
                            local_query,
                            key,
                            value,
                            query_lens,
                            kv_lens,
                            indices,
                            causal,
                        ),
                        entry,
                    )
                    if attn_metadata is not None:
                        try:
                            attn_metadata._dcp_prefill_step_state = state
                        except Exception:
                            pass
                result = self._run_prefill_fia_out(
                    local_query,
                    key,
                    value,
                    fia_kwargs,
                    dest,
                    workspace_key=entry["workspace_key"] if actual_shape_ok else None,
                    state=state,
                )
                if result is not None:
                    return result
            attn_output, attn_lse = torch_npu.npu_fused_infer_attention_score(local_query, key, value, **fia_kwargs)
            return attn_output.view_as(local_query), attn_lse

        # VLLM_ASCEND_DCP_FAST_MERGE=0: keep the original uncached path.
        if self.pcp_enabled:
            key, value = self._gather_prefill_kv(key, value, indices, False)
        else:
            key = key[attn_metadata.num_decode_tokens : attn_metadata.num_actual_tokens].contiguous()
            value = value[attn_metadata.num_decode_tokens : attn_metadata.num_actual_tokens].contiguous()
        record_attention_compute_start()
        fia_kwargs = {
            "num_heads": self.num_heads,
            "num_key_value_heads": self.num_kv_heads,
            "input_layout": "TND",
            "scale": self.scale,
            "antiquant_mode": 0,
            "antiquant_scale": None,
            "softmax_lse_flag": True,
            "actual_seq_lengths": query_lens,
            "actual_seq_lengths_kv": kv_lens,
        }
        window = self._swa_window_kwargs(is_current=True, causal=causal)
        if window:
            fia_kwargs["atten_mask"] = attn_metadata.attn_mask
            fia_kwargs.update(window)
        else:
            fia_kwargs["atten_mask"] = attn_metadata.attn_mask if causal else None
            fia_kwargs["sparse_mode"] = 3 if causal else 0
        attn_output, attn_lse = torch_npu.npu_fused_infer_attention_score(local_query, key, value, **fia_kwargs)
        return attn_output.view_as(local_query), attn_lse

    def _forward_decode_dcp(
        self,
        query: torch.Tensor,
        attn_metadata: AscendAttentionDCPMetadata,
        current_key: torch.Tensor | None = None,
        current_value: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.key_cache is not None and self.value_cache is not None
        (history_query,) = self._dcp_all_gather_fragments(query, dim=1)
        num_heads = history_query.shape[1]
        key = self.key_cache.view(self.key_cache.shape[0], self.key_cache.shape[1], -1)
        value = self.value_cache.view(self.value_cache.shape[0], self.value_cache.shape[1], -1)
        use_split = use_history_current_split_decode(
            attn_metadata,
            is_draft_model=_EXTRA_CTX.is_draft_model,
            is_draft_model_prefill=_EXTRA_CTX.is_draft_model_prefill,
            use_spec_decode=self.vllm_config.speculative_config is not None,
        )
        if use_split and self.sliding_window is not None:
            raise NotImplementedError(
                "IQuest-Q1 sliding-window layers do not support DCP with speculative "
                "multi-token verification yet: the per-query history window is not a "
                "constant FIA pre_tokens. Disable MTP or use a full-attention layer set."
            )
        kind = CPKVScope.HISTORY if use_split else CPKVScope.FULL
        if not use_split:
            context, _ = self._fast_decode_merge_context()
            if context is not None:
                helper, _scatter_size, pcp_group, _capturing = context
                sink_bundle = self._decode_sink_bundle(query)
                ws = self._try_direct_decode_fia_out(
                    history_query,
                    key,
                    value,
                    attn_metadata,
                    kind,
                    num_heads,
                    helper,
                    sink_bundle,
                )
                if ws is not None:
                    self._note_fast_merge_decision(True, f"PCP world_size={pcp_group.world_size}")
                    merged, merged_lse, sink_fused = helper.merge_prepacked(
                        ws, query=query, sink=sink_bundle, out=out
                    )
                    if not sink_fused:
                        if not self._try_fast_sink(query, merged, merged_lse, merged.shape[0]):
                            self._apply_sink_key(query, merged, merged_lse, merged.shape[0])
                    return merged
        history_output, history_lse = self._run_dcp_attention(
            history_query,
            key,
            value,
            attn_metadata,
            kind,
            num_heads,
        )
        if not use_split:
            fast = self._try_fast_decode_merge(query, history_output, history_lse, out=out)
            if fast is not None:
                merged, merged_lse, sink_fused = fast
                if not sink_fused:
                    if not self._try_fast_sink(query, merged, merged_lse, merged.shape[0]):
                        self._apply_sink_key(query, merged, merged_lse, merged.shape[0])
                return merged
            merged, merged_lse = self._merge_dcp_output_and_lse(history_output, history_lse)
            self._apply_sink_key(query, merged, merged_lse, merged.shape[0])
            return merged

        assert current_key is not None and current_value is not None
        current_output, current_lse = self._run_dcp_attention(
            query,
            current_key.contiguous(),
            current_value.contiguous(),
            attn_metadata,
            CPKVScope.CURRENT,
            self.num_heads,
        )
        history_recv = self._pack_dcp_partial(history_output, history_lse)
        combined = fused_dcp_lse_combine(
            history_recv,
            self.head_size,
            scatter_dim=1,
            return_lse=True,
            local_output=current_output.float(),
            local_lse=current_lse.float(),
        )
        merged = combined[..., :-1].to(query.dtype).contiguous()
        merged_lse = combined[..., -1:].contiguous()
        self._apply_sink_key(query, merged, merged_lse, merged.shape[0])
        return merged

    # ------------------------------------------------------------------
    # Mixed decode+prefill overlap
    # ------------------------------------------------------------------
    def _note_overlap_decision(self, eligible: bool, reason: str) -> None:
        if eligible:
            if getattr(self, "_dcp_overlap_used_logged", False):
                return
            self._dcp_overlap_used_logged = True
            if bool(envs.VLLM_ASCEND_DCP_MIXED_COMM_OVERLAP) and not bool(envs.VLLM_ASCEND_DCP_MIXED_OVERLAP):
                logger.warning(
                    "IQuest-Q1 DCP mixed decode+prefill comm-overlap active (%s): decode/prefill FIA "
                    "on main stream, merge all-gather on comm stream.",
                    reason,
                )
            else:
                logger.warning(
                    "IQuest-Q1 DCP mixed decode+prefill overlap active (%s): decode merge all-gather "
                    "on main stream, prefill on side stream.",
                    reason,
                )
        else:
            if getattr(self, "_dcp_overlap_rejected_logged", False):
                return
            self._dcp_overlap_rejected_logged = True
            logger.warning(
                "IQuest-Q1 DCP mixed decode+prefill overlap unavailable (%s); using serial "
                "decode-then-prefill.",
                reason,
            )

    def _evaluate_overlap_mixed_batch(
        self,
        attn_metadata: AscendAttentionDCPMetadata,
        query: torch.Tensor,
        prefill,
        decode,
        query_lens,
    ) -> tuple[bool, str]:
        overlap_enabled = bool(envs.VLLM_ASCEND_DCP_MIXED_OVERLAP)
        comm_overlap_enabled = bool(envs.VLLM_ASCEND_DCP_MIXED_COMM_OVERLAP)
        if not (overlap_enabled or comm_overlap_enabled):
            return False, "VLLM_ASCEND_DCP_MIXED_OVERLAP=0 and VLLM_ASCEND_DCP_MIXED_COMM_OVERLAP=0"
        if not self._fast_merge_enabled():
            return False, "VLLM_ASCEND_DCP_FAST_MERGE=0"
        if _extra_ctx_capturing():
            return False, "graph capturing"
        if is_torch_compiling():
            return False, "torch.compile"
        if getattr(self, "key_cache", None) is None or getattr(self, "value_cache", None) is None:
            return False, "missing KV cache"
        pcp_group = getattr(self, "pcp_group", None)
        if pcp_group is None or getattr(pcp_group, "world_size", 1) <= 1:
            return False, "no PCP group"
        if getattr(self, "dcp_size", None) != pcp_group.world_size:
            return False, f"dcp_size={getattr(self, 'dcp_size', None)} != pcp world={pcp_group.world_size}"
        try:
            scatter_size, _, pcp_name = self._cached_merge_groups()
        except AttributeError:
            return False, "DCP groups unavailable"
        if scatter_size != 1 or pcp_name is None:
            return False, f"unsupported scatter_size={scatter_size}"
        if prefill is None or decode is None:
            return False, "missing prefill/decode metadata"
        if getattr(attn_metadata, "num_decodes", 0) <= 0 or getattr(attn_metadata, "num_prefills", 0) <= 0:
            return False, "no mixed decode+prefill tokens"
        if getattr(prefill, "chunked_context", None) is not None:
            return False, "chunked prefill history"
        if getattr(prefill, "actual_seq_lengths_q", None) is None:
            return False, "missing prefill actual_seq_lengths_q"
        if query_lens is None:
            return False, "missing decode actual_seq_lengths_q"
        try:
            use_split = use_history_current_split_decode(
                attn_metadata,
                is_draft_model=getattr(_EXTRA_CTX, "is_draft_model", False),
                is_draft_model_prefill=getattr(_EXTRA_CTX, "is_draft_model_prefill", False),
                use_spec_decode=getattr(getattr(self, "vllm_config", None), "speculative_config", None) is not None,
            )
        except Exception:
            return False, "split decode check failed"
        if use_split:
            return False, "split decode / MTP"
        decode_query_end = query_lens[-1]
        if decode_query_end <= 0 or decode_query_end > query.shape[0]:
            return False, f"invalid decode_query_end={decode_query_end}"
        num_heads = getattr(self, "num_heads", 0)
        head_dim = getattr(self, "head_size", 0)
        if query.dtype != torch.bfloat16:
            return False, f"unsupported query dtype={query.dtype}"
        if query.shape[1] != num_heads or query.shape[2] != head_dim:
            return False, f"unsupported query shape={tuple(query.shape)}"
        if not FastDcpDecodeMerge.shape_is_eligible(decode_query_end, num_heads, head_dim):
            return False, f"ineligible fast decode shape tokens={decode_query_end} heads={num_heads} dim={head_dim}"
        if not query[:decode_query_end].is_contiguous():
            return False, "non-contiguous decode query"
        return True, f"PCP world_size={pcp_group.world_size}"

    def _overlap_eligibility_signature(
        self,
        attn_metadata: AscendAttentionDCPMetadata,
        query: torch.Tensor,
        prefill,
        decode,
        query_lens,
    ) -> tuple:
        decode_query_end = None
        prefix_contiguous = None
        if query_lens:
            try:
                candidate_end = int(query_lens[-1])
            except Exception:
                candidate_end = None
            if candidate_end is not None and 0 < candidate_end <= query.shape[0]:
                decode_query_end = candidate_end
                prefix_contiguous = bool(query[:candidate_end].is_contiguous())
        pcp_group = getattr(self, "pcp_group", None)
        try:
            merge_groups = self._cached_merge_groups()
        except Exception:
            merge_groups = None
        return (
            bool(envs.VLLM_ASCEND_DCP_MIXED_OVERLAP),
            bool(envs.VLLM_ASCEND_DCP_MIXED_COMM_OVERLAP),
            self._fast_merge_enabled(),
            _extra_ctx_capturing(),
            is_torch_compiling(),
            getattr(self, "key_cache", None) is not None,
            getattr(self, "value_cache", None) is not None,
            getattr(pcp_group, "world_size", None) if pcp_group is not None else None,
            getattr(pcp_group, "unique_name", None) if pcp_group is not None else None,
            getattr(self, "dcp_size", None),
            merge_groups,
            prefill is None,
            decode is None,
            getattr(attn_metadata, "num_decodes", 0),
            getattr(attn_metadata, "num_prefills", 0),
            getattr(prefill, "chunked_context", None) is not None if prefill is not None else None,
            _lengths_digest(getattr(prefill, "actual_seq_lengths_q", None)) if prefill is not None else None,
            _lengths_digest(query_lens),
            decode_query_end,
            prefix_contiguous,
            tuple(query.shape),
            query.dtype,
            getattr(self, "num_heads", 0),
            getattr(self, "head_size", 0),
            getattr(self, "num_kv_heads", 0),
            getattr(getattr(self, "vllm_config", None), "speculative_config", None) is not None,
            getattr(_EXTRA_CTX, "is_draft_model", False),
            getattr(_EXTRA_CTX, "is_draft_model_prefill", False),
        )

    def _should_overlap_mixed_batch(
        self,
        attn_metadata: AscendAttentionDCPMetadata,
        query: torch.Tensor,
    ) -> bool:
        """Symmetric (pre-collective) eligibility for decode/prefill overlap."""
        prefill = getattr(attn_metadata, "prefill", None)
        decode = getattr(attn_metadata, "decode", None)
        query_lens = getattr(decode, "actual_seq_lengths_q", None) if decode is not None else None
        signature = self._overlap_eligibility_signature(attn_metadata, query, prefill, decode, query_lens)
        cache = getattr(attn_metadata, "_dcp_overlap_eligibility_cache", None)
        if cache is not None and cache[0] == signature:
            eligible, reason = bool(cache[1]), cache[2]
        else:
            eligible, reason = self._evaluate_overlap_mixed_batch(attn_metadata, query, prefill, decode, query_lens)
            try:
                attn_metadata._dcp_overlap_eligibility_cache = (signature, eligible, reason)
            except Exception:
                pass
        self._note_overlap_decision(eligible, reason)
        return eligible

    @staticmethod
    def _record_stream(tensor: torch.Tensor, stream) -> None:
        """Record a tensor on another stream (overridable for CPU tests)."""
        record = getattr(tensor, "record_stream", None)
        if record is not None:
            record(stream)

    def _forward_mixed_overlap(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendAttentionDCPMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        prefill = attn_metadata.prefill
        decode = attn_metadata.decode
        assert prefill is not None and decode is not None and decode.actual_seq_lengths_q is not None
        self._maybe_clear_prefill_fia_out_cache(attn_metadata)
        num_decode_tokens = attn_metadata.num_decode_tokens
        decode_query_end = decode.actual_seq_lengths_q[-1]
        decode_query = query[:decode_query_end].contiguous()
        main_stream = torch.npu.current_stream()
        side_stream = cp_decode_comm_stream()

        sink_key = getattr(self, "_sink_key", None)
        sink_bundle = (decode_query, sink_key, self.scale, self.num_kv_heads) if sink_key is not None else None

        # Record the boundary after the base forward's PCP cache gathers, then
        # let the side stream read the shared inputs concurrently.
        ready_main = main_stream.record_event()
        for tensor in (
            query,
            key,
            value,
            getattr(attn_metadata, "attn_mask", None),
            getattr(prefill, "pcp_current_kv_indices", None),
        ):
            if tensor is not None:
                self._record_stream(tensor, side_stream)

        # Direct prefill output is only safe when the decode and prefill slices
        # of the caller output are disjoint (decode_query_end <= num_decode_tokens).
        prefill_out = None
        if (
            isinstance(output, torch.Tensor)
            and output.ndim == 3
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and decode_query_end <= num_decode_tokens
        ):
            local_tokens = attn_metadata.num_actual_tokens - num_decode_tokens
            if local_tokens > 0 and num_decode_tokens + local_tokens <= output.shape[0]:
                candidate = output[num_decode_tokens : num_decode_tokens + local_tokens]
                if candidate.dtype == torch.bfloat16 and candidate.is_contiguous():
                    prefill_out = candidate
        if prefill_out is not None:
            self._record_stream(output, side_stream)

        # Decode DCP chain (FIA -> pack/async merge all-gather) on the MAIN
        # stream first, so the PCP merge all-gather is enqueued right after the
        # base PCP HCCL gathers; finish_workspace is deferred until the side
        # prefill has been queued so the collective overlaps prefill.
        (history_query,) = self._dcp_all_gather_fragments(decode_query, dim=1)
        num_heads = history_query.shape[1]
        assert self.key_cache is not None and self.value_cache is not None
        k_cache = self.key_cache.view(self.key_cache.shape[0], self.key_cache.shape[1], -1)
        v_cache = self.value_cache.view(self.value_cache.shape[0], self.value_cache.shape[1], -1)
        helper = self._get_fast_decode_merge(1, self.pcp_group)
        ws = None
        history_output = None
        history_lse = None
        prepare_dest = getattr(helper, "prepare_attention_destination", None)
        if callable(prepare_dest):
            ws = self._try_direct_decode_fia_out(
                history_query,
                k_cache,
                v_cache,
                attn_metadata,
                CPKVScope.FULL,
                num_heads,
                helper,
                sink_bundle,
            )
            if ws is not None:
                self._note_fast_merge_decision(True, f"PCP world_size={self.pcp_group.world_size}")
                helper.launch_all_gather_workspace(ws)
        if ws is None:
            history_output, history_lse = self._run_dcp_attention(
                history_query,
                k_cache,
                v_cache,
                attn_metadata,
                CPKVScope.FULL,
                num_heads,
            )
            ws = helper.prepare(history_output, history_lse, sink_bundle)
            if ws is not None:
                helper.launch_all_gather_workspace(ws)

        # Prefill current-KV + sink on the side stream, overlapping the
        # in-flight merge all-gather. Write directly into the disjoint caller
        # output slice when safe; otherwise keep a side-local tensor and copy
        # on main after the side event.
        with torch_npu.npu.stream(side_stream):
            side_stream.wait_event(ready_main)
            current_output, current_lse = self._forward_prefill_current_kv(
                query, key, value, attn_metadata, out=prefill_out
            )
            local_query = query[num_decode_tokens : attn_metadata.num_actual_tokens]
            self._apply_prefill_sink(local_query, current_output, current_lse, attn_metadata)
            side_done = side_stream.record_event()

        # Back on main: complete the decode merge (wait + combine + fused sink)
        # or fall back to the legacy merge when prepare declined, then write
        # the decode slice.
        if ws is not None:
            merged, merged_lse, sink_fused = helper.finish_workspace(ws, sink=sink_bundle, out=None)
        else:
            merged, merged_lse = self._merge_dcp_output_and_lse(history_output, history_lse)
            sink_fused = False
        if not sink_fused:
            if not self._try_fast_sink(decode_query, merged, merged_lse, merged.shape[0]):
                self._apply_sink_key(decode_query, merged, merged_lse, merged.shape[0])
        output[:decode_query_end] = merged

        # The side-created prefill tensors are consumed on main after the event.
        main_stream.wait_event(side_done)
        written_direct = prefill_out is not None and current_output is prefill_out
        if not written_direct:
            self._record_stream(current_output, main_stream)
        self._record_stream(current_lse, main_stream)
        # Same overwrite order as the serial decode-then-prefill branch.
        if not written_direct:
            output[num_decode_tokens : num_decode_tokens + current_output.shape[0]] = current_output
        return output

    def _forward_mixed_comm_overlap(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendAttentionDCPMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Mixed decode+prefill with a single compute stream (main).

        Decode FIA/pack and prefill current-KV attention both run on the main
        stream, avoiding two compute streams competing on the NPU. Only the
        PCP merge all-gather is moved to cp_decode_comm_stream(), event-linked
        after the decode FIA/pack and before the decode combine, so it still
        overlaps the prefill attention.
        """
        prefill = attn_metadata.prefill
        decode = attn_metadata.decode
        assert prefill is not None and decode is not None and decode.actual_seq_lengths_q is not None
        self._maybe_clear_prefill_fia_out_cache(attn_metadata)
        num_decode_tokens = attn_metadata.num_decode_tokens
        decode_query_end = decode.actual_seq_lengths_q[-1]
        decode_query = query[:decode_query_end].contiguous()
        main_stream = torch.npu.current_stream()
        comm_stream = cp_decode_comm_stream()

        sink_key = getattr(self, "_sink_key", None)
        sink_bundle = (decode_query, sink_key, self.scale, self.num_kv_heads) if sink_key is not None else None

        # Direct prefill output is only safe when the decode and prefill slices
        # of the caller output are disjoint (decode_query_end <= num_decode_tokens).
        prefill_out = None
        if (
            isinstance(output, torch.Tensor)
            and output.ndim == 3
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and decode_query_end <= num_decode_tokens
        ):
            local_tokens = attn_metadata.num_actual_tokens - num_decode_tokens
            if local_tokens > 0 and num_decode_tokens + local_tokens <= output.shape[0]:
                candidate = output[num_decode_tokens : num_decode_tokens + local_tokens]
                if candidate.dtype == torch.bfloat16 and candidate.is_contiguous():
                    prefill_out = candidate

        # Decode DCP chain: FIA / pack on the main stream.
        (history_query,) = self._dcp_all_gather_fragments(decode_query, dim=1)
        num_heads = history_query.shape[1]
        assert self.key_cache is not None and self.value_cache is not None
        k_cache = self.key_cache.view(self.key_cache.shape[0], self.key_cache.shape[1], -1)
        v_cache = self.value_cache.view(self.value_cache.shape[0], self.value_cache.shape[1], -1)
        helper = self._get_fast_decode_merge(1, self.pcp_group)
        ws = None
        history_output = None
        history_lse = None
        prepare_dest = getattr(helper, "prepare_attention_destination", None)
        if callable(prepare_dest):
            ws = self._try_direct_decode_fia_out(
                history_query,
                k_cache,
                v_cache,
                attn_metadata,
                CPKVScope.FULL,
                num_heads,
                helper,
                sink_bundle,
            )
            if ws is not None:
                self._note_fast_merge_decision(True, f"PCP world_size={self.pcp_group.world_size}")
        if ws is None:
            history_output, history_lse = self._run_dcp_attention(
                history_query,
                k_cache,
                v_cache,
                attn_metadata,
                CPKVScope.FULL,
                num_heads,
            )
            ws = helper.prepare(history_output, history_lse, sink_bundle)
        if ws is None:
            # No async workspace: fall back to the legacy serial decode-then-prefill order.
            merged, merged_lse = self._merge_dcp_output_and_lse(history_output, history_lse)
            self._apply_sink_key(decode_query, merged, merged_lse, merged.shape[0])
            output[:decode_query_end] = merged
            current_output, current_lse = self._forward_prefill_current_kv(
                query, key, value, attn_metadata, out=prefill_out
            )
            local_query = query[num_decode_tokens : attn_metadata.num_actual_tokens]
            self._apply_prefill_sink(local_query, current_output, current_lse, attn_metadata)
            if current_output is not prefill_out:
                self._record_stream(current_output, main_stream)
            self._record_stream(current_lse, main_stream)
            if current_output is not prefill_out:
                output[num_decode_tokens : num_decode_tokens + current_output.shape[0]] = current_output
            return output

        # Launch only the merge all-gather on the comm stream, after the send
        # buffer written on main is visible to it.
        send_ready = main_stream.record_event()
        with torch_npu.npu.stream(comm_stream):
            comm_stream.wait_event(send_ready)
            for tensor in (getattr(ws, "send", None), getattr(ws, "recv", None)):
                if isinstance(tensor, torch.Tensor):
                    self._record_stream(tensor, comm_stream)
            helper.launch_all_gather_workspace(ws)
            gather_done = comm_stream.record_event()

        # Prefill current-KV + sink on the main compute stream while the merge
        # all-gather is in flight on the comm stream.
        current_output, current_lse = self._forward_prefill_current_kv(
            query, key, value, attn_metadata, out=prefill_out
        )
        local_query = query[num_decode_tokens : attn_metadata.num_actual_tokens]
        self._apply_prefill_sink(local_query, current_output, current_lse, attn_metadata)

        # Back on main: wait for the comm-stream all-gather, then complete the
        # decode merge (combine + fused sink) and write both output slices.
        main_stream.wait_event(gather_done)
        merged, merged_lse, sink_fused = helper.finish_workspace(ws, sink=sink_bundle, out=None)
        if not sink_fused:
            if not self._try_fast_sink(decode_query, merged, merged_lse, merged.shape[0]):
                self._apply_sink_key(decode_query, merged, merged_lse, merged.shape[0])
        output[:decode_query_end] = merged

        written_direct = prefill_out is not None and current_output is prefill_out
        if not written_direct:
            self._record_stream(current_output, main_stream)
        self._record_stream(current_lse, main_stream)
        if not written_direct:
            output[num_decode_tokens : num_decode_tokens + current_output.shape[0]] = current_output
        return output

    def _mixed_fused_eligible(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        attn_metadata: AscendAttentionDCPMetadata,
    ) -> tuple[bool, str]:
        """Symmetric pre-collective eligibility for the mixed fused path."""
        if not bool(envs.VLLM_ASCEND_DCP_MIXED_FUSED):
            return False, "VLLM_ASCEND_DCP_MIXED_FUSED=0"
        if _extra_ctx_capturing():
            return False, "graph capturing"
        if is_torch_compiling():
            return False, "torch.compile"
        if key is None or value is None:
            return False, "missing current key/value"
        if not all(isinstance(t, torch.Tensor) for t in (query, key, value)):
            return False, "non-tensor query/key/value"
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            return False, "expected 3D query/key/value"
        if not (query.is_contiguous() and key.is_contiguous() and value.is_contiguous()):
            return False, "non-contiguous query/key/value"
        if query.device != key.device or key.device != value.device:
            return False, "query/key/value device mismatch"
        if query.dtype != key.dtype or key.dtype != value.dtype:
            return False, f"dtype mismatch q={query.dtype} k={key.dtype} v={value.dtype}"
        if query.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False, f"unsupported dtype {query.dtype}"
        if key.shape[1:] != value.shape[1:]:
            return False, "key/value head shape mismatch"
        if int(query.shape[1]) != int(getattr(self, "num_heads", 0)) or int(key.shape[1]) != int(
            getattr(self, "num_kv_heads", 0)
        ) or int(query.shape[2]) != int(getattr(self, "head_size", 0)):
            return False, "query/key shape does not match impl heads/head_size"
        if not getattr(self, "pcp_enabled", False):
            return False, "PCP disabled"
        pcp_group = getattr(self, "pcp_group", None)
        if pcp_group is None or getattr(pcp_group, "world_size", 1) <= 1:
            return False, "no PCP group"
        try:
            scatter_size, _, pcp_name = self._cached_merge_groups()
        except AttributeError:
            return False, "DCP groups unavailable"
        if scatter_size != 1 or pcp_name is None:
            return False, f"unsupported scatter_size={scatter_size}"
        if getattr(attn_metadata, "num_decodes", 0) <= 0 or getattr(attn_metadata, "num_prefills", 0) <= 0:
            return False, "not a mixed batch"
        prefill = getattr(attn_metadata, "prefill", None)
        decode = getattr(attn_metadata, "decode", None)
        if prefill is None or decode is None:
            return False, "missing prefill/decode metadata"
        if getattr(prefill, "chunked_context", None) is not None:
            return False, "chunked prefill history"
        if getattr(prefill, "actual_seq_lengths_q", None) is None or getattr(decode, "actual_seq_lengths_q", None) is None:
            return False, "missing seq lengths"
        decode_query_end = int(decode.actual_seq_lengths_q[-1])
        num_decode_tokens = int(getattr(attn_metadata, "num_decode_tokens", 0))
        if decode_query_end != num_decode_tokens:
            return False, f"decode padding mismatch ({decode_query_end} != {num_decode_tokens})"
        try:
            use_split = use_history_current_split_decode(
                attn_metadata,
                is_draft_model=getattr(_EXTRA_CTX, "is_draft_model", False),
                is_draft_model_prefill=getattr(_EXTRA_CTX, "is_draft_model_prefill", False),
                use_spec_decode=getattr(getattr(self, "vllm_config", None), "speculative_config", None) is not None,
            )
        except Exception:
            return False, "split decode check failed"
        if use_split:
            return False, "split decode / MTP"
        decode_q_ends = list(decode.actual_seq_lengths_q)
        if len(decode_q_ends) <= 0 or any(int(e) <= int(p) for p, e in zip([0] + decode_q_ends[:-1], decode_q_ends)):
            return False, "invalid decode actual_seq_lengths_q"
        if not bool(getattr(attn_metadata, "causal", True)):
            return False, "non-causal mixed fused unsupported"
        seq_lens_list = getattr(decode, "seq_lens_list", None)
        hist_full_lens = None
        if seq_lens_list is not None and len(seq_lens_list) >= len(decode_q_ends):
            hist_full_lens = []
            prev = 0
            for i, end in enumerate(decode_q_ends):
                q_len = int(end) - prev
                prev = int(end)
                hist_full_lens.append(max(0, int(seq_lens_list[i]) - q_len))
        elif getattr(decode, "cp_history_seq_len", None) is not None:
            dcp_size = max(1, int(getattr(self, "dcp_size", 1)))
            hist_full_lens = [int(x) * dcp_size for x in decode.cp_history_seq_len]
        hist_max = max(hist_full_lens) if hist_full_lens else 0
        if hist_max > _MIXED_FUSED_MAX_HISTORY:
            return False, f"decode history {hist_max} > {_MIXED_FUSED_MAX_HISTORY}"
        mask = getattr(attn_metadata, "attn_mask", None)
        if mask is not None and (not isinstance(mask, torch.Tensor) or not mask.is_contiguous()):
            return False, "invalid/non-contiguous attn_mask"
        sliding = getattr(self, "sliding_window", None)
        if sliding is not None:
            if not isinstance(mask, torch.Tensor):
                return False, "SWA mixed fused requires a contiguous attn_mask"
            if hist_max > int(sliding):
                return False, f"decode history {hist_max} > sliding_window {sliding}"
        sink_key = getattr(self, "_sink_key", None)
        if sink_key is not None:
            if not isinstance(sink_key, torch.Tensor) or not sink_key.is_contiguous():
                return False, "invalid/non-contiguous sink_key"
            if tuple(sink_key.shape) != (int(self.num_kv_heads), int(self.head_size)):
                return False, f"sink_key shape {tuple(sink_key.shape)} mismatch"
            if sink_key.device != query.device:
                return False, "sink_key device mismatch"
        return True, f"PCP world_size={pcp_group.world_size}"

    @staticmethod
    def _mixed_fused_dcp_local_len(full_len: int, rank: int, dcp_size: int, interleave: int) -> int:
        s = max(1, int(interleave))
        d = max(1, int(dcp_size))
        base = (full_len // s // d) * s
        rem = max(0, min(s, full_len - base * d - rank * s))
        return base + rem

    def _mixed_fused_cache_flat(self, cache: torch.Tensor):
        if cache is None or cache.ndim < 3:
            return None
        blocks = int(cache.shape[0])
        block_size = int(cache.shape[1])
        if cache.ndim == 4:
            kv_heads = int(cache.shape[2])
            head_dim = int(cache.shape[3])
            flat = cache.reshape(blocks * block_size, kv_heads, head_dim)
        else:
            kv_heads = int(getattr(self, "num_kv_heads", 0))
            if kv_heads <= 0 or int(cache.shape[2]) % kv_heads != 0:
                return None
            head_dim = int(cache.shape[2]) // kv_heads
            flat = cache.reshape(blocks * block_size, kv_heads, head_dim)
        return flat, block_size

    def _mixed_fused_block_tables_cpu(self, block_tables):
        if isinstance(block_tables, torch.Tensor):
            return block_tables.detach().to("cpu").tolist()
        return [list(row) for row in block_tables]

    def _mixed_fused_step_signature(
        self,
        block_tables,
        local_lens,
        seq_lens_list,
        q_ends,
        key,
        key_cache,
        key_flat,
        block_size,
        dcp_size,
        dcp_rank,
        interleave,
    ):
        if isinstance(block_tables, torch.Tensor):
            bt_sig = (
                "tensor",
                id(block_tables),
                tuple(block_tables.shape),
                str(block_tables.device),
                getattr(block_tables, "_version", None),
            )
        else:
            bt_sig = ("list", id(block_tables), len(block_tables))
        return (
            bt_sig,
            tuple(int(x) for x in local_lens),
            tuple(int(x) for x in seq_lens_list) if seq_lens_list is not None else None,
            tuple(int(x) for x in q_ends),
            str(key.device),
            key.dtype,
            tuple(key_cache.shape),
            key_cache.dtype,
            str(key_cache.device),
            int(block_size),
            int(key_flat.shape[0]),
            int(key_flat.shape[1]),
            int(key_flat.shape[2]),
            int(dcp_size),
            int(dcp_rank),
            int(interleave),
        )

    def _prepare_mixed_fused_history_step(
        self,
        block_tables,
        local_lens,
        seq_lens_list,
        q_ends,
        key,
        key_flat,
        value_flat,
        block_size,
        num_cache_blocks,
        kv_heads,
        head_dim,
        dcp_size,
        dcp_rank,
        interleave,
    ):
        """Build/cache per-step slot indices and interleave gather indices.

        Runs once per attention step (all 88 layers reuse it) so block_tables
        is converted to CPU and arange/as_tensor slot tensors are created only
        once instead of every layer. Pure metadata/device-index preparation;
        returns None (before any collective) on unsupported layout.
        """
        num_decodes = len(q_ends)
        if len(local_lens) < num_decodes:
            return None
        bt_is_tensor = isinstance(block_tables, torch.Tensor)
        if bt_is_tensor:
            if block_tables.ndim != 2 or int(block_tables.shape[0]) < num_decodes:
                return None
            bt_width = int(block_tables.shape[1])
            bt_dev = block_tables if block_tables.device == key_flat.device else block_tables.to(key_flat.device)
        else:
            if len(block_tables) < num_decodes:
                return None
            bt_cpu = self._mixed_fused_block_tables_cpu(block_tables)
            if len(bt_cpu) < num_decodes:
                return None
            bt_width = max((len(row) for row in bt_cpu[:num_decodes]), default=0)
        q_lens = []
        prev = 0
        for end in q_ends:
            end_i = int(end)
            if end_i <= prev:
                return None
            q_lens.append(end_i - prev)
            prev = end_i
        decode_total = int(q_ends[-1])
        if key.shape[0] < decode_total:
            return None
        full_lens = []
        max_local = []
        for i in range(num_decodes):
            q_len = q_lens[i]
            if seq_lens_list is not None and i < len(seq_lens_list):
                full_seq = int(seq_lens_list[i])
            else:
                return None
            hist_full = max(0, full_seq - q_len)
            local_meta = int(local_lens[i])
            local_formula = self._mixed_fused_dcp_local_len(hist_full, dcp_rank, dcp_size, interleave)
            if local_meta != local_formula:
                return None
            full_lens.append(hist_full)
            max_local.append(
                max(self._mixed_fused_dcp_local_len(hist_full, r, dcp_size, interleave) for r in range(dcp_size))
            )
        total_pad = int(sum(max_local))
        if total_pad <= 0:
            return None
        device = key_flat.device
        offsets = []
        slots_list = []
        gather_indices = []
        off = 0
        for i in range(num_decodes):
            offsets.append(off)
            local_len = int(local_lens[i])
            if local_len > 0:
                if bt_is_tensor:
                    # Device-side slot construction: no block_tables->CPU D2H
                    # sync here; out-of-range block ids are rejected by the
                    # index_select guard in _gather_decode_history_dense
                    # before any collective.
                    if bt_width <= 0 or local_len > bt_width * block_size:
                        return None
                    pos = torch.arange(local_len, device=device)
                    block_idx = (pos // block_size).to(torch.long)
                    blocks = bt_dev[i].index_select(0, block_idx)
                    slots = blocks * block_size + (pos % block_size)
                    slots_list.append(slots)
                else:
                    row = bt_cpu[i]
                    num_blocks = len(row)
                    if num_blocks <= 0 or local_len > num_blocks * block_size:
                        return None
                    if min(row) < 0 or max(row) >= num_cache_blocks:
                        return None
                    pos = torch.arange(local_len, device=device)
                    block_idx = (pos // block_size).to(torch.long)
                    if int(block_idx.max().item()) >= num_blocks:
                        return None
                    blocks = torch.as_tensor(row, dtype=torch.long, device=device).index_select(0, block_idx)
                    slots = blocks * block_size + (pos % block_size)
                    if int(slots.min().item()) < 0 or int(slots.max().item()) >= int(value_flat.shape[0]):
                        return None
                    slots_list.append(slots)
            else:
                slots_list.append(None)
            hist_full = full_lens[i]
            if hist_full > 0:
                pos = torch.arange(hist_full, device=device)
                group = pos // interleave
                rank_for_pos = (group % dcp_size).to(torch.long)
                local_idx = (group // dcp_size) * interleave + (pos % interleave)
                gather_indices.append(rank_for_pos * total_pad + off + local_idx)
            else:
                gather_indices.append(None)
            off += max_local[i]
        kv_cum = []
        running = 0
        for i in range(num_decodes):
            running += full_lens[i] + q_lens[i]
            kv_cum.append(running)
        return {
            "q_lens": q_lens,
            "decode_total": decode_total,
            "full_lens": full_lens,
            "max_local": max_local,
            "total_pad": total_pad,
            "offsets": offsets,
            "slots": slots_list,
            "gather_indices": gather_indices,
            "kv_cum": kv_cum,
            "local_lens": [int(x) for x in local_lens[:num_decodes]],
        }

    def _gather_decode_history_dense(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendAttentionDCPMetadata,
    ):
        """Gather full dense decode K/V (history interleaved across DCP + current token).

        Reads paged cache rows for this rank via decode.block_tables, pads each
        request's local shard rows to a rank-symmetric length, exchanges them
        with pcp_group.all_gather, reconstructs the full history in DCP
        interleave order, and appends this step's decode query K/V rows.
        Per-step slot/gather index metadata is cached on attn_metadata so the
        block_tables->CPU conversion and arange/as_tensor allocations run once
        per step (88 layers reuse them). Returns None before any collective
        when metadata/layout is unsupported.
        """
        decode = getattr(attn_metadata, "decode", None)
        prefill = getattr(attn_metadata, "prefill", None)
        if decode is None or prefill is None:
            return None
        block_tables = getattr(decode, "block_tables", None)
        local_lens = getattr(decode, "cp_history_seq_len", None)
        seq_lens_list = getattr(decode, "seq_lens_list", None)
        q_ends = getattr(decode, "actual_seq_lengths_q", None)
        if block_tables is None or local_lens is None or q_ends is None:
            return None
        pcp_group = getattr(self, "pcp_group", None)
        if pcp_group is None or getattr(pcp_group, "world_size", 0) <= 1:
            return None
        if not isinstance(key, torch.Tensor) or not isinstance(value, torch.Tensor):
            return None
        if not key.is_contiguous() or not value.is_contiguous():
            return None
        if key.device != value.device or key.dtype != value.dtype or key.shape[1:] != value.shape[1:]:
            return None
        key_cache = getattr(self, "key_cache", None)
        value_cache = getattr(self, "value_cache", None)
        if not isinstance(key_cache, torch.Tensor) or not isinstance(value_cache, torch.Tensor):
            return None
        if key_cache.shape != value_cache.shape or key_cache.device != value_cache.device:
            return None
        if key_cache.dtype != value_cache.dtype or key_cache.dtype != key.dtype or key_cache.device != key.device:
            return None
        if not key_cache.is_contiguous() or not value_cache.is_contiguous():
            return None
        flat_k = self._mixed_fused_cache_flat(key_cache)
        flat_v = self._mixed_fused_cache_flat(value_cache)
        if flat_k is None or flat_v is None:
            return None
        key_flat, block_size = flat_k
        value_flat, block_size_v = flat_v
        if block_size <= 0 or block_size != block_size_v or key_flat.shape != value_flat.shape:
            return None
        kv_heads_cache, head_dim_cache = int(key_flat.shape[1]), int(key_flat.shape[2])
        if int(getattr(self, "num_kv_heads", 0)) != kv_heads_cache or int(getattr(self, "head_size", 0)) != head_dim_cache:
            return None
        if key.shape[1] != kv_heads_cache or key.shape[2] != head_dim_cache:
            return None
        num_cache_blocks = int(key_cache.shape[0])
        dcp_size = int(getattr(self, "dcp_size", pcp_group.world_size))
        if dcp_size != int(pcp_group.world_size):
            return None
        dcp_rank = int(getattr(self, "dcp_rank", 0))
        if dcp_rank < 0 or dcp_rank >= dcp_size:
            return None
        parallel_config = getattr(getattr(self, "vllm_config", None), "parallel_config", None)
        interleave = int(getattr(parallel_config, "cp_kv_cache_interleave_size", 1) or 1)
        if interleave != 1:
            # Only interleave=1 is wired in the validation/FA path so far.
            return None
        num_decodes = len(q_ends)
        if len(local_lens) < num_decodes:
            return None
        if isinstance(block_tables, torch.Tensor):
            if block_tables.ndim < 1 or int(block_tables.shape[0]) < num_decodes:
                return None
        elif len(block_tables) < num_decodes:
            return None
        sig = self._mixed_fused_step_signature(
            block_tables,
            local_lens[:num_decodes],
            seq_lens_list[:num_decodes] if seq_lens_list is not None else None,
            q_ends,
            key,
            key_cache,
            key_flat,
            block_size,
            dcp_size,
            dcp_rank,
            interleave,
        )
        cached = getattr(attn_metadata, "_dcp_mixed_fused_step_cache", None)
        if cached is not None and cached[0] == sig:
            prepared = cached[1]
        else:
            prepared = self._prepare_mixed_fused_history_step(
                block_tables,
                local_lens[:num_decodes],
                seq_lens_list,
                q_ends,
                key,
                key_flat,
                value_flat,
                block_size,
                num_cache_blocks,
                kv_heads_cache,
                head_dim_cache,
                dcp_size,
                dcp_rank,
                interleave,
            )
            if prepared is None:
                return None
            try:
                attn_metadata._dcp_mixed_fused_step_cache = (sig, prepared)
            except Exception:
                pass

        q_lens = prepared["q_lens"]
        decode_total = prepared["decode_total"]
        full_lens = prepared["full_lens"]
        total_pad = prepared["total_pad"]
        offsets = prepared["offsets"]
        slots_list = prepared["slots"]
        gather_indices = prepared["gather_indices"]
        kv_cum = prepared["kv_cum"]
        kv_heads = int(key_flat.shape[1])
        head_dim = int(key_flat.shape[2])
        pad_k = key_flat.new_zeros((total_pad, kv_heads, head_dim))
        pad_v = value_flat.new_zeros((total_pad, kv_heads, head_dim))
        try:
            for i in range(num_decodes):
                slots = slots_list[i]
                if slots is not None:
                    local_len = int(local_lens[i])
                    off = offsets[i]
                    pad_k[off : off + local_len] = key_flat.index_select(0, slots)
                    pad_v[off : off + local_len] = value_flat.index_select(0, slots)
        except (IndexError, RuntimeError):
            # Invalid/out-of-range block ids (e.g. malformed metadata): reject
            # before any collective so all ranks fall back consistently.
            return None
        # Single PCP all_gather carries both K and V history shards
        # ([2, total_pad, kv_heads, head_dim]): one extra collective per layer
        # instead of two. Rank-major layout: [rank0 K, rank0 V, rank1 K, ...].
        pad_kv = torch.stack((pad_k, pad_v), dim=0)
        gathered_kv = pcp_group.all_gather(pad_kv, dim=0)
        gathered_kv = gathered_kv.reshape(dcp_size, 2, total_pad, kv_heads, head_dim)
        flat_gathered_k = gathered_kv[:, 0].reshape(dcp_size * total_pad, kv_heads, head_dim)
        flat_gathered_v = gathered_kv[:, 1].reshape(dcp_size * total_pad, kv_heads, head_dim)
        all_k = []
        all_v = []
        cur_prev = 0
        for i in range(num_decodes):
            gather_idx = gather_indices[i]
            if gather_idx is not None:
                all_k.append(flat_gathered_k.index_select(0, gather_idx))
                all_v.append(flat_gathered_v.index_select(0, gather_idx))
            q_len = q_lens[i]
            if q_len > 0:
                all_k.append(key[cur_prev : cur_prev + q_len])
                all_v.append(value[cur_prev : cur_prev + q_len])
            cur_prev += q_len
        if not all_k or cur_prev != decode_total:
            return None
        dense_key = torch.cat(all_k, dim=0)
        dense_value = torch.cat(all_v, dim=0)
        return dense_key, dense_value, kv_cum

    def _build_mixed_fused_mask(
        self,
        attn_metadata: AscendAttentionDCPMetadata,
        query_lens: list[int],
        kv_lens: list[int],
        device=None,
    ) -> torch.Tensor | None:
        """CPU-verifiable combined TND causal mask for mixed fused attention.

        Returns a packed block-diagonal bool mask [Tq, Tk] (True = allowed) for
        decode+prefill sequences: decode query rows attend their full history
        prefix (offset kv_len - q_len), prefill rows causal over current K/V;
        SWA layers additionally restrict to the sliding_window window.
        Returns None for invalid/non-causal lens (caller falls back to the
        existing metadata mask / NPU FIA validation).
        """
        if not bool(getattr(attn_metadata, "causal", True)):
            return None
        if not query_lens or not kv_lens or len(query_lens) != len(kv_lens):
            return None
        sliding = getattr(self, "sliding_window", None)
        window = int(sliding) if sliding is not None else None
        blocks = []
        q_prev = kv_prev = 0
        for q_end, kv_end in zip(query_lens, kv_lens):
            ql = int(q_end) - q_prev
            kvl = int(kv_end) - kv_prev
            if ql <= 0 or kvl <= 0 or kvl < ql:
                return None
            qi = torch.arange(ql, device=device)
            ki = torch.arange(kvl, device=device)
            q_abs = qi + (kvl - ql)
            allowed = ki.unsqueeze(0) <= q_abs.unsqueeze(1)
            if window is not None:
                allowed = allowed & (ki.unsqueeze(0) > q_abs.unsqueeze(1) - window)
            blocks.append(allowed)
            q_prev, kv_prev = int(q_end), int(kv_end)
        tq, tk = int(query_lens[-1]), int(kv_lens[-1])
        mask = torch.zeros((tq, tk), dtype=torch.bool, device=device)
        q_off = kv_off = 0
        for block in blocks:
            ql, kvl = block.shape
            mask[q_off : q_off + ql, kv_off : kv_off + kvl] = block
            q_off += ql
            kv_off += kvl
        return mask

    def _run_mixed_fused_dense_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        query_lens: list[int],
        kv_lens: list[int],
        attn_metadata: AscendAttentionDCPMetadata,
    ):
        """Run the single dense FIA call for combined decode+prefill tokens."""
        causal = bool(getattr(attn_metadata, "causal", True))
        # Match the working dense prefill FIA contract: sparse_mode=3/4 use
        # the square attn_metadata.attn_mask (FIA rejects custom [Tq,Tk]
        # masks for sparse_mode=3) and right-align each sequence's queries to
        # its kv_lens (decode q=1 attends full history, prefill is causal).
        mask = getattr(attn_metadata, "attn_mask", None)
        window = self._swa_window_kwargs(is_current=True, causal=causal)
        fia_kwargs = {
            "num_heads": self.num_heads,
            "num_key_value_heads": self.num_kv_heads,
            "input_layout": "TND",
            "scale": self.scale,
            "antiquant_mode": 0,
            "antiquant_scale": None,
            "softmax_lse_flag": True,
            "actual_seq_lengths": query_lens,
            "actual_seq_lengths_kv": kv_lens,
        }
        if window:
            fia_kwargs["atten_mask"] = mask
            fia_kwargs.update(window)
        else:
            fia_kwargs["atten_mask"] = mask if causal else None
            fia_kwargs["sparse_mode"] = 3 if causal else 0
        out, lse = torch_npu.npu_fused_infer_attention_score(query, key, value, **fia_kwargs)
        return out.view_as(query), lse

    def _forward_mixed_fused(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendAttentionDCPMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor | None:
        """CPU-verifiable skeleton for c4 mixed decode+prefill fused attention.

        Combines decode queries + prefill queries into ONE dense FIA call and
        applies one sink pass. Paged decode-history rows are gathered via
        _gather_decode_history_dense with DCP interleave across the PCP pair;
        unsupported layouts/metadata return None before any collective and
        fall back to the existing path. Eligibility is symmetric and env
        VLLM_ASCEND_DCP_MIXED_FUSED defaults to 0.
        """
        eligible, reason = self._mixed_fused_eligible(query, key, value, attn_metadata)
        if not eligible:
            return None
        decode = attn_metadata.decode
        prefill = attn_metadata.prefill
        assert decode is not None and prefill is not None
        decode_lens_cum = list(decode.actual_seq_lengths_q)
        decode_total = int(decode_lens_cum[-1])
        num_decode_tokens = int(attn_metadata.num_decode_tokens)
        if not isinstance(output, torch.Tensor) or not output.is_contiguous():
            return None
        if output.ndim != 3 or output.dtype != query.dtype or output.device != query.device:
            return None
        if tuple(output.shape[1:]) != tuple(query.shape[1:]):
            return None
        prefill_q_ends = list(prefill.actual_seq_lengths_q)
        if not prefill_q_ends or any(int(e) <= int(p) for p, e in zip([0] + prefill_q_ends[:-1], prefill_q_ends)):
            return None
        prefill_expected = int(attn_metadata.num_actual_tokens) - num_decode_tokens
        if int(prefill_q_ends[-1]) != prefill_expected or int(attn_metadata.num_actual_tokens) > int(output.shape[0]):
            return None
        if int(query.shape[0]) < int(attn_metadata.num_actual_tokens):
            return None
        prefill_query = query[num_decode_tokens : attn_metadata.num_actual_tokens].contiguous()
        decode_query = query[:decode_total].contiguous()
        gathered = self._gather_decode_history_dense(key, value, attn_metadata)
        if gathered is None:
            return None
        decode_key, decode_value, decode_kv_cum = gathered
        if self.pcp_enabled:
            assert prefill.pcp_current_kv_indices is not None and prefill.pcp_actual_seq_lengths_kv is not None
            prefill_key, prefill_value = self._gather_prefill_kv(key, value, prefill.pcp_current_kv_indices)
            prefill_kv_cum = list(prefill.pcp_actual_seq_lengths_kv)
        else:
            prefill_key = key[num_decode_tokens : attn_metadata.num_actual_tokens].contiguous()
            prefill_value = value[num_decode_tokens : attn_metadata.num_actual_tokens].contiguous()
            prefill_kv_cum = list(prefill.actual_seq_lengths_q)
        prefill_kv_total = int(decode_kv_cum[-1])
        fused_query = torch.cat((decode_query, prefill_query), dim=0)
        fused_key = torch.cat((decode_key, prefill_key), dim=0)
        fused_value = torch.cat((decode_value, prefill_value), dim=0)
        fused_q_lens = decode_lens_cum + [decode_total + int(x) for x in prefill.actual_seq_lengths_q]
        fused_kv_lens = list(decode_kv_cum) + [prefill_kv_total + int(x) for x in prefill_kv_cum]
        fused_out, fused_lse = self._run_mixed_fused_dense_attention(
            fused_query, fused_key, fused_value, fused_q_lens, fused_kv_lens, attn_metadata
        )
        if fused_out is None:
            return None
        self._apply_prefill_sink(fused_query, fused_out, fused_lse, attn_metadata)
        output[:decode_total] = fused_out[:decode_total]
        prefill_count = int(fused_out.shape[0]) - decode_total
        output[num_decode_tokens : num_decode_tokens + prefill_count] = fused_out[decode_total:]
        return output

    def forward_impl(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        assert isinstance(attn_metadata, AscendAttentionDCPMetadata)
        num_decode_tokens = attn_metadata.num_decode_tokens
        if (
            attn_metadata.num_decodes > 0
            and attn_metadata.num_prefills > 0
            and bool(envs.VLLM_ASCEND_DCP_MIXED_FUSED)
        ):
            fused_result = self._forward_mixed_fused(query, key, value, attn_metadata, output)
            if fused_result is not None:
                return fused_result
        if (
            attn_metadata.num_decodes > 0
            and attn_metadata.num_prefills > 0
            and self._should_overlap_mixed_batch(attn_metadata, query)
        ):
            if bool(envs.VLLM_ASCEND_DCP_MIXED_COMM_OVERLAP):
                return self._forward_mixed_comm_overlap(query, key, value, attn_metadata, output)
            return self._forward_mixed_overlap(query, key, value, attn_metadata, output)
        if attn_metadata.num_decodes > 0:
            assert attn_metadata.decode is not None and attn_metadata.decode.actual_seq_lengths_q is not None
            # Preserve upstream graph-padding queries; prefill keeps its real-token offset.
            decode_query_end = attn_metadata.decode.actual_seq_lengths_q[-1]
            decode_out = output[:decode_query_end]
            merged = self._forward_decode_dcp(
                query[:decode_query_end].contiguous(),
                attn_metadata,
                key[:decode_query_end] if key is not None else None,
                value[:decode_query_end] if value is not None else None,
                out=decode_out,
            )
            if merged is not decode_out:
                output[:decode_query_end] = merged
        if attn_metadata.num_prefills == 0:
            return output

        self._maybe_clear_prefill_fia_out_cache(attn_metadata)
        prefill = attn_metadata.prefill
        assert prefill is not None
        chunked_context = prefill.chunked_context
        if chunked_context is not None and self.sliding_window is not None:
            raise NotImplementedError(
                "IQuest-Q1 sliding-window layers do not support DCP with a sharded "
                "prefill history yet: the per-query history window is not a constant "
                "FIA pre_tokens. Run with --no-enable-chunked-prefill (a single prefill "
                "chunk) or use a full-attention layer set."
            )
        if chunked_context is not None:
            main_stream = torch.npu.current_stream()
            # PCP query gather includes padding; current attention uses actual local tokens.
            query_end = attn_metadata.num_actual_tokens
            if self.pcp_enabled:
                assert attn_metadata.pcp_local_num_input_tokens is not None
                query_end = attn_metadata.pcp_local_num_input_tokens
            history_query = query[num_decode_tokens:query_end].contiguous()
            comm_stream = cp_chunkedprefill_comm_stream()
            comm_stream.wait_stream(main_stream)
            with torch_npu.npu.stream(comm_stream):
                history_query = self._prefill_query_all_gather(attn_metadata, history_query)

        local_query = query[num_decode_tokens : attn_metadata.num_actual_tokens]
        if chunked_context is not None:
            current_output, current_lse = self._forward_prefill_current_kv(query, key, value, attn_metadata)
            main_stream.wait_stream(comm_stream)
            history_output, history_lse = self._compute_prefill_context(history_query, kv_cache, attn_metadata)
            history_recv = self._pack_dcp_partial(history_output, history_lse)
            main_stream.wait_stream(comm_stream)
            if self.pcp_enabled:
                assert chunked_context.pcp_local_query_indices is not None
                history_recv = torch.index_select(history_recv, 2, chunked_context.pcp_local_query_indices)
            combined = fused_dcp_lse_combine(
                history_recv,
                self.head_size,
                scatter_dim=1,
                return_lse=True,
                local_output=current_output.float(),
                local_lse=current_lse.float(),
            )
            current_output = combined[..., :-1].to(query.dtype).contiguous()
            current_lse = combined[..., -1:].contiguous()
            self._apply_prefill_sink(local_query, current_output, current_lse, attn_metadata)
            output[num_decode_tokens : num_decode_tokens + current_output.shape[0]] = current_output
            return output
        local_tokens = attn_metadata.num_actual_tokens - num_decode_tokens
        prefill_out = None
        if local_tokens > 0 and num_decode_tokens + local_tokens <= output.shape[0] and output.ndim == 3:
            candidate = output[num_decode_tokens : num_decode_tokens + local_tokens]
            if candidate.dtype == torch.bfloat16 and candidate.is_contiguous():
                prefill_out = candidate
        current_output, current_lse = self._forward_prefill_current_kv(
            query, key, value, attn_metadata, out=prefill_out
        )
        self._apply_prefill_sink(local_query, current_output, current_lse, attn_metadata)
        if current_output is not prefill_out:
            output[num_decode_tokens : num_decode_tokens + current_output.shape[0]] = current_output
        return output
