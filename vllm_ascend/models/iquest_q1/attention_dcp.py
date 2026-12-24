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
from vllm_ascend.attention.attention_v1 import AscendMetadata
from vllm_ascend.attention.context_parallel.attention_cp import (
    AscendAttentionDCPImpl,
    AscendAttentionDCPMetadata,
    DCPFIAParamProvider,
)
from vllm_ascend.attention.context_parallel.common_cp import (
    CPKVScope,
    use_history_current_split_decode,
)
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
# Bounds for the shared eager-prefill FIA .out workspace/LSE cache. The FIA
# max workspace is ~34 MB for SWA and ~204 MB for full attention on 950DT;
# one cached buffer per sparse mode/stream keeps the peak bounded while all
# layers of a step share it on the serialized prefill stream.
_MAX_PREFILL_FIA_OUT_WORKSPACE_BYTES = 384 * 1024 * 1024
_MAX_PREFILL_FIA_OUT_LSE_BYTES = 64 * 1024 * 1024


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


_PREFILL_FIA_OUT_CACHE = _PrefillFiaOutCache()


def _extra_ctx_capturing() -> bool:
    """Read the capture flag without requiring an active forward context."""
    try:
        return bool(getattr(_EXTRA_CTX, "capturing", False))
    except Exception:
        return False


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

    # ------------------------------------------------------------------
    # Standalone-DCP topology checks
    # ------------------------------------------------------------------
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
            logger.info("IQuest-Q1 DCP decode fast merge enabled (%s).", reason)
        else:
            logger.info(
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

    def _try_fast_decode_merge(
        self,
        query: torch.Tensor,
        attn_output: torch.Tensor,
        softmax_lse: torch.Tensor,
        out=None,
    ):
        """Try the eager fast merge; return (output, lse, sink_fused) or None."""
        if not self._fast_merge_enabled():
            self._note_fast_merge_decision(False, "VLLM_ASCEND_DCP_FAST_MERGE=0")
            return None
        capturing = _extra_ctx_capturing()
        if capturing:
            self._note_fast_merge_decision(False, "graph capturing")
            return None
        if is_torch_compiling():
            self._note_fast_merge_decision(False, "torch.compile")
            return None
        pcp_group = getattr(self, "pcp_group", None)
        if pcp_group is None or getattr(pcp_group, "world_size", 1) <= 1:
            self._note_fast_merge_decision(False, "no PCP group")
            return None
        if getattr(self, "dcp_size", None) is None:
            self._note_fast_merge_decision(False, "missing DCP topology")
            return None
        try:
            scatter_size, _, pcp_name = self._cached_merge_groups()
        except AttributeError:
            self._note_fast_merge_decision(False, "DCP groups unavailable")
            return None
        if scatter_size != 1 or pcp_name is None:
            self._note_fast_merge_decision(False, f"unsupported scatter_size={scatter_size}")
            return None

        helper = self._get_fast_decode_merge(scatter_size, pcp_group)
        sink_key = getattr(self, "_sink_key", None)
        sink = (query, sink_key, self.scale, self.num_kv_heads) if sink_key is not None else None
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
        launcher = getattr(self, "_dcp_fast_sink", None)
        if launcher is None:
            launcher = FastSinkApply()
            self._dcp_fast_sink = launcher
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

    def _apply_prefill_sink(self, query: torch.Tensor, attn_output: torch.Tensor, lse: torch.Tensor) -> None:
        num_tokens = attn_output.shape[0]
        if not (self._fast_merge_enabled() and self._try_fast_sink(query, attn_output, lse, num_tokens)):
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

    def _gather_prefill_kv(self, key: torch.Tensor, value: torch.Tensor, indices: torch.Tensor):
        if self._fast_merge_enabled():
            gather = self._get_prefill_kv_gather()
            gathered = gather.run(key, value, indices) if gather is not None else None
            if gathered is not None:
                return gathered
        return torch.index_select(key, 0, indices), torch.index_select(value, 0, indices)

    def _prefill_fia_out_enabled(self) -> bool:
        cached = getattr(self, "_dcp_prefill_fia_out_enabled", None)
        if cached is None:
            cached = bool(is_950())
            try:
                self._dcp_prefill_fia_out_enabled = cached
            except Exception:
                pass
        return cached

    def _prefill_fia_out_dest(self, out, local_query: torch.Tensor):
        if out is None or not self._fast_merge_enabled():
            return None
        if _extra_ctx_capturing() or is_torch_compiling():
            return None
        if not self._prefill_fia_out_enabled():
            return None
        if not isinstance(out, torch.Tensor):
            return None
        if out.dtype != torch.bfloat16 or local_query.dtype != torch.bfloat16:
            return None
        if out.device != local_query.device or out.shape != local_query.shape:
            return None
        if not out.is_contiguous() or not local_query.is_contiguous():
            return None
        return out

    def _run_prefill_fia_out(
        self,
        local_query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        fia_kwargs: dict,
        dest: torch.Tensor,
    ):
        if not local_query.is_contiguous() or not key.is_contiguous() or not value.is_contiguous():
            return None
        device = local_query.device
        stream_id = _current_raw_stream(device)
        mask = fia_kwargs.get("atten_mask")
        mask_sig = (tuple(mask.shape), mask.dtype) if isinstance(mask, torch.Tensor) else None
        workspace_key = (
            device,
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
        )
        workspace = _PREFILL_FIA_OUT_CACHE.workspace(
            workspace_key,
            lambda: torch_npu._npu_fused_infer_attention_score_get_max_workspace(local_query, key, value, **fia_kwargs),
        )
        if workspace is None:
            return None
        lse_shape = (local_query.shape[0], self.num_heads, 1)
        lse = _PREFILL_FIA_OUT_CACHE.lse_buffer((device, stream_id, lse_shape), lse_shape, device)
        if lse is None:
            return None
        try:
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
            # drop it and let the caller fall back to the plain FIA call.
            _PREFILL_FIA_OUT_CACHE.drop_workspace(workspace_key)
            return None
        return dest, lse

    def _forward_prefill_current_kv(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendAttentionDCPMetadata,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prefill = attn_metadata.prefill
        assert prefill is not None and prefill.actual_seq_lengths_q is not None
        query_lens = prefill.actual_seq_lengths_q
        local_query = query[attn_metadata.num_decode_tokens : attn_metadata.num_actual_tokens].contiguous()
        causal = attn_metadata.causal
        if self.pcp_enabled:
            assert prefill.pcp_current_kv_indices is not None and prefill.pcp_actual_seq_lengths_kv is not None
            key, value = self._gather_prefill_kv(key, value, prefill.pcp_current_kv_indices)
            kv_lens = prefill.pcp_actual_seq_lengths_kv
        else:
            key = key[attn_metadata.num_decode_tokens : attn_metadata.num_actual_tokens].contiguous()
            value = value[attn_metadata.num_decode_tokens : attn_metadata.num_actual_tokens].contiguous()
            kv_lens = query_lens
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
            # sparse_mode=4 still requires a non-empty mask operand.
            fia_kwargs["atten_mask"] = attn_metadata.attn_mask
            fia_kwargs.update(window)
        else:
            fia_kwargs["atten_mask"] = attn_metadata.attn_mask if causal else None
            fia_kwargs["sparse_mode"] = 3 if causal else 0
        dest = self._prefill_fia_out_dest(out, local_query)
        if dest is not None:
            result = self._run_prefill_fia_out(local_query, key, value, fia_kwargs, dest)
            if result is not None:
                return result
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
    def _should_overlap_mixed_batch(
        self,
        attn_metadata: AscendAttentionDCPMetadata,
        query: torch.Tensor,
    ) -> bool:
        """Symmetric (pre-collective) eligibility for decode/prefill overlap."""
        if not self._fast_merge_enabled():
            return False
        if _extra_ctx_capturing() or is_torch_compiling():
            return False
        if getattr(self, "key_cache", None) is None or getattr(self, "value_cache", None) is None:
            return False
        pcp_group = getattr(self, "pcp_group", None)
        if pcp_group is None or getattr(pcp_group, "world_size", 1) <= 1:
            return False
        if getattr(self, "dcp_size", None) != pcp_group.world_size:
            return False
        try:
            scatter_size, _, pcp_name = self._cached_merge_groups()
        except AttributeError:
            return False
        if scatter_size != 1 or pcp_name is None:
            return False
        prefill = getattr(attn_metadata, "prefill", None)
        decode = getattr(attn_metadata, "decode", None)
        if prefill is None or decode is None:
            return False
        if getattr(attn_metadata, "num_decodes", 0) <= 0 or getattr(attn_metadata, "num_prefills", 0) <= 0:
            return False
        if getattr(prefill, "chunked_context", None) is not None:
            return False
        if getattr(prefill, "actual_seq_lengths_q", None) is None:
            return False
        query_lens = getattr(decode, "actual_seq_lengths_q", None)
        if query_lens is None:
            return False
        try:
            use_split = use_history_current_split_decode(
                attn_metadata,
                is_draft_model=getattr(_EXTRA_CTX, "is_draft_model", False),
                is_draft_model_prefill=getattr(_EXTRA_CTX, "is_draft_model_prefill", False),
                use_spec_decode=getattr(getattr(self, "vllm_config", None), "speculative_config", None) is not None,
            )
        except Exception:
            return False
        if use_split:
            return False
        decode_query_end = query_lens[-1]
        if decode_query_end <= 0 or decode_query_end > query.shape[0]:
            return False
        num_heads = getattr(self, "num_heads", 0)
        head_dim = getattr(self, "head_size", 0)
        if query.dtype != torch.bfloat16:
            return False
        if query.shape[1] != num_heads or query.shape[2] != head_dim:
            return False
        if not FastDcpDecodeMerge.shape_is_eligible(decode_query_end, num_heads, head_dim):
            return False
        if not query[:decode_query_end].is_contiguous():
            return False
        return True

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
        num_decode_tokens = attn_metadata.num_decode_tokens
        decode_query_end = decode.actual_seq_lengths_q[-1]
        decode_query = query[:decode_query_end].contiguous()
        main_stream = torch.npu.current_stream()
        side_stream = cp_decode_comm_stream()

        sink_key = getattr(self, "_sink_key", None)
        sink_bundle = (decode_query, sink_key, self.scale, self.num_kv_heads) if sink_key is not None else None

        # Record the boundary after the base forward's cache writes, then let
        # the side stream read the shared inputs concurrently with prefill.
        ready_main = main_stream.record_event()
        for tensor in (
            query,
            key,
            value,
            getattr(attn_metadata, "attn_mask", None),
            getattr(decode, "block_tables", None),
        ):
            if tensor is not None:
                self._record_stream(tensor, side_stream)

        # Prefill current-KV chain stays on the main stream.
        current_output, current_lse = self._forward_prefill_current_kv(query, key, value, attn_metadata)
        local_query = query[num_decode_tokens : attn_metadata.num_actual_tokens]
        self._apply_prefill_sink(local_query, current_output, current_lse)

        # Decode DCP chain (FIA -> pack -> all-gather -> combine -> sink) on
        # the side stream, overlapping the prefill kernels above.
        with torch_npu.npu.stream(side_stream):
            side_stream.wait_event(ready_main)
            (history_query,) = self._dcp_all_gather_fragments(decode_query, dim=1)
            num_heads = history_query.shape[1]
            assert self.key_cache is not None and self.value_cache is not None
            k_cache = self.key_cache.view(self.key_cache.shape[0], self.key_cache.shape[1], -1)
            v_cache = self.value_cache.view(self.value_cache.shape[0], self.value_cache.shape[1], -1)
            history_output, history_lse = self._run_dcp_attention(
                history_query,
                k_cache,
                v_cache,
                attn_metadata,
                CPKVScope.FULL,
                num_heads,
            )
            helper = self._get_fast_decode_merge(1, self.pcp_group)
            ws = helper.prepare(history_output, history_lse, sink_bundle)
            if ws is not None:
                helper.launch_all_gather_workspace(ws)
                merged, merged_lse, sink_fused = helper.finish_workspace(ws, sink=sink_bundle, out=None)
            else:
                merged, merged_lse = self._merge_dcp_output_and_lse(history_output, history_lse)
                sink_fused = False
            if not sink_fused:
                if not self._try_fast_sink(decode_query, merged, merged_lse, merged.shape[0]):
                    self._apply_sink_key(decode_query, merged, merged_lse, merged.shape[0])
            decode_done = side_stream.record_event()

        self._record_stream(merged, main_stream)
        self._record_stream(merged_lse, main_stream)
        main_stream.wait_event(decode_done)
        # Same overwrite order as the serial decode-then-prefill branch.
        output[:decode_query_end] = merged
        output[num_decode_tokens : num_decode_tokens + current_output.shape[0]] = current_output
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
            and self._should_overlap_mixed_batch(attn_metadata, query)
        ):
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
            self._apply_prefill_sink(local_query, current_output, current_lse)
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
        self._apply_prefill_sink(local_query, current_output, current_lse)
        if current_output is not prefill_out:
            output[num_decode_tokens : num_decode_tokens + current_output.shape[0]] = current_output
        return output
