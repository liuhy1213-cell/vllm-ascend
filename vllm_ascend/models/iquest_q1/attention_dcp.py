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
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    record_attention_compute_start,
)
from vllm_ascend.models.iquest_q1.attention import IQuestQ1AscendAttentionImpl
from vllm_ascend.ops.triton.dcp.dcp_a2a import fused_dcp_lse_combine
from vllm_ascend.ops.triton.dcp.dcp_decode_fast import (
    FastDcpDecodeMerge,
    FastSinkApply,
    is_torch_compiling,
)
from vllm_ascend.utils import cp_chunkedprefill_comm_stream

logger = logging.getLogger(__name__)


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

    def _merge_dcp_output_and_lse(
        self,
        attn_output: torch.Tensor,
        softmax_lse: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Merge rank shards and return (output, merged LSE).

        ``dcp_a2a_fused(return_lse=True)`` requires FP32 operands and packs the
        merged LSE into the last feature slot; the sink needs that global LSE.
        """
        scatter_size, group_name, pcp_name = self._dcp_merge_groups()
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
        scatter_size, group_name, pcp_name = self._dcp_merge_groups()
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

    def _try_fast_decode_merge(self, attn_output: torch.Tensor, softmax_lse: torch.Tensor):
        """Try the eager fast merge; return (output, lse) or None for legacy."""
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
            scatter_size, _, pcp_name = self._dcp_merge_groups()
        except AttributeError:
            self._note_fast_merge_decision(False, "DCP groups unavailable")
            return None
        if scatter_size != 1 or pcp_name is None:
            self._note_fast_merge_decision(False, f"unsupported scatter_size={scatter_size}")
            return None

        helper = self._get_fast_decode_merge(scatter_size, pcp_group)
        merged = helper.merge(
            attn_output,
            softmax_lse,
            scatter_size=scatter_size,
            capturing=capturing,
            compiling=False,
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

    # ------------------------------------------------------------------
    # Attention stages
    # ------------------------------------------------------------------
    def _run_dcp_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendAttentionDCPMetadata,
        attention_kind: CPKVScope,
        num_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        provider = DCPFIAParamProvider(self._graph_metadata_layer_name(), self.dcp_rank, attention_kind)
        params = provider.resolve({provider.metadata_layer_name: attn_metadata})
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
        if not _EXTRA_CTX.capturing:
            return torch_npu.npu_fused_infer_attention_score(query, key, value, **kwargs)

        # Match attention_v1: keep addresses stable and update only runtime
        # lengths/block tables through UpdatableGraph parameter providers.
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

    def _forward_prefill_current_kv(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendAttentionDCPMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prefill = attn_metadata.prefill
        assert prefill is not None and prefill.actual_seq_lengths_q is not None
        query_lens = prefill.actual_seq_lengths_q
        local_query = query[attn_metadata.num_decode_tokens : attn_metadata.num_actual_tokens].contiguous()
        causal = attn_metadata.causal
        if self.pcp_enabled:
            assert prefill.pcp_current_kv_indices is not None and prefill.pcp_actual_seq_lengths_kv is not None
            key = torch.index_select(key, 0, prefill.pcp_current_kv_indices)
            value = torch.index_select(value, 0, prefill.pcp_current_kv_indices)
            kv_lens = prefill.pcp_actual_seq_lengths_kv
        else:
            key = key[attn_metadata.num_decode_tokens : attn_metadata.num_actual_tokens].contiguous()
            value = value[attn_metadata.num_decode_tokens : attn_metadata.num_actual_tokens].contiguous()
            kv_lens = query_lens
        record_attention_compute_start()
        window = self._swa_window_kwargs(is_current=True, causal=causal)
        if window:
            attn_output, attn_lse = torch_npu.npu_fused_infer_attention_score(
                local_query,
                key,
                value,
                num_heads=self.num_heads,
                num_key_value_heads=self.num_kv_heads,
                input_layout="TND",
                # sparse_mode=4 still requires a non-empty mask operand.
                atten_mask=attn_metadata.attn_mask,
                scale=self.scale,
                antiquant_mode=0,
                antiquant_scale=None,
                softmax_lse_flag=True,
                actual_seq_lengths=query_lens,
                actual_seq_lengths_kv=kv_lens,
                **window,
            )
        else:
            attn_output, attn_lse = torch_npu.npu_fused_infer_attention_score(
                local_query,
                key,
                value,
                num_heads=self.num_heads,
                num_key_value_heads=self.num_kv_heads,
                input_layout="TND",
                atten_mask=attn_metadata.attn_mask if causal else None,
                sparse_mode=3 if causal else 0,
                scale=self.scale,
                antiquant_mode=0,
                antiquant_scale=None,
                softmax_lse_flag=True,
                actual_seq_lengths=query_lens,
                actual_seq_lengths_kv=kv_lens,
            )
        return attn_output.view_as(local_query), attn_lse

    def _forward_decode_dcp(
        self,
        query: torch.Tensor,
        attn_metadata: AscendAttentionDCPMetadata,
        current_key: torch.Tensor | None = None,
        current_value: torch.Tensor | None = None,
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
            fast = self._try_fast_decode_merge(history_output, history_lse)
            if fast is not None:
                merged, merged_lse = fast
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
        if attn_metadata.num_decodes > 0:
            assert attn_metadata.decode is not None and attn_metadata.decode.actual_seq_lengths_q is not None
            # Preserve upstream graph-padding queries; prefill keeps its real-token offset.
            decode_query_end = attn_metadata.decode.actual_seq_lengths_q[-1]
            output[:decode_query_end] = self._forward_decode_dcp(
                query[:decode_query_end].contiguous(),
                attn_metadata,
                key[:decode_query_end] if key is not None else None,
                value[:decode_query_end] if value is not None else None,
            )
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
        main_stream = torch.npu.current_stream()
        if chunked_context is not None:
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

        current_output, current_lse = self._forward_prefill_current_kv(query, key, value, attn_metadata)
        local_query = query[num_decode_tokens : attn_metadata.num_actual_tokens]
        if chunked_context is not None:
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
        self._apply_sink_key(local_query, current_output, current_lse, current_output.shape[0])
        output[num_decode_tokens : num_decode_tokens + current_output.shape[0]] = current_output
        return output
