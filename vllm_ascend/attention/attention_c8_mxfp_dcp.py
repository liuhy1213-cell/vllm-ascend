# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""C8-MXFP8 (QFA) attention with decode context parallelism (DCP).

DCP shards the MXFP8 paged KV cache along the sequence dimension. QFA reads
the paged cache through ``layout_kv=PA_NZ``; with DCP each rank therefore
sees only its sequence shard, so the output/LSE of every shard must be
merged before the learned sink (and the static V channel scale) is applied.

Scopes handled here:

* single-token decode: one PA_NZ QFA call over the shard, then the DCP A2A
  merge with ``return_lse=True`` and the sink.
* prefill / speculative verify: history comes from the shard via PA_NZ
  (dense, no causal mask); the replicated current chunk comes from the raw
  quantized K/V via ``layout_kv=TND`` (the shard does not contain tokens the
  rank does not own). The two partials are combined with
  ``fused_dcp_lse_combine(return_lse=True)`` and the sink.

Query heads are gathered across the DCP group (standalone DCP) before
quantization so every rank can score its shard for the full local head set;
``dcp_a2a_fused`` scatters the merged result back to this rank's heads.

Limitations:
* Standalone DCP only (``prefill_context_parallel_size == 1``).
* ``cp_kv_cache_interleave_size`` must be 1: the shard lengths are derived
  on device from the runner's persistent length buffers, and the SWA shard
  window ``sliding_window // dcp_size - 1`` is exact only for token interleave.
* SWA layers reject split verification / sharded prefill history (a per-query
  window is not a constant ``win_left``), mirroring the bf16 DCP path.
* The TND-KV QFA call is new in this backend and needs on-device validation.
"""

import torch
import torch_npu

from vllm_ascend.attention.attention_c8_mxfp import (
    AscendC8MXFPAttentionBackendImpl,
    AscendC8MXFPMetadataBuilder,
    QFA_LAYOUT_PA_NZ,
    QFA_LAYOUT_TND,
    QFA_MASK_MODE_CAUSAL,
    QFA_MASK_MODE_NO_MASK,
    QFA_MASK_MODE_SLIDING_WINDOW,
    QFA_QUANT_MODE_MXFP8,
)
from vllm_ascend.attention.context_parallel.attention_cp import AscendAttentionDCPMetadataBuilder
from vllm_ascend.attention.context_parallel.common_cp import DCPImplMixin
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    record_attention_compute_start,
)
from vllm_ascend.ops.triton.dcp.dcp_a2a import fused_dcp_lse_combine
from vllm_ascend.ops.triton.sink import qfa_sink_apply_triton


class AscendC8MXFPDCPMetadataBuilder(AscendAttentionDCPMetadataBuilder):
    """DCP GQA metadata with QFA's block size / graph support."""

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        return AscendC8MXFPMetadataBuilder.get_cudagraph_support(vllm_config, kv_cache_spec)


class AscendC8MXFPAttentionDCPImpl(DCPImplMixin, AscendC8MXFPAttentionBackendImpl):
    """DCP specialization of the C8-MXFP8/QFA attention."""

    # DCP needs the impl to produce softmax LSE during decode.
    can_return_lse_for_decode: bool = True

    # ------------------------------------------------------------------
    # DCP collectives
    # ------------------------------------------------------------------
    def _dcp_merge_groups(self) -> tuple[int, str, str | None]:
        pcp_group = getattr(self, "pcp_group", None)
        if pcp_group is not None and pcp_group.world_size > 1:
            tp_size = self.tp_group.world_size if self.dcp_size > pcp_group.world_size else 1
            return tp_size, self.tp_group.unique_name, pcp_group.unique_name
        return self.dcp_size, (self.dcp_group.unique_name if self.dcp_size > 1 else ""), None

    def _merge_dcp_output_and_lse(self, attn_output, softmax_lse):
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

    def _pack_dcp_partial(self, attn_output, softmax_lse):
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

    def _gather_query_heads(self, query: torch.Tensor) -> torch.Tensor:
        (gathered,) = self._dcp_all_gather_fragments(query, dim=1)
        return gathered.contiguous()

    # ------------------------------------------------------------------
    # Device-side DCP lengths (interleave == 1 is enforced at weight load)
    # ------------------------------------------------------------------
    def _local_dcp_len(self, lens: torch.Tensor) -> torch.Tensor:
        # Rank r owns original positions x with x % dcp == r, so its shard
        # length is ceil((L - r) / dcp), clamped at 0.
        return ((lens - self.dcp_rank + self.dcp_size - 1) // self.dcp_size).clamp(min=0)

    def _dcp_step_lengths(self, attn_metadata, num_tokens: int):
        cache = self._qfa_step_cache(attn_metadata)
        lengths = cache.get("dcp_lengths")
        if lengths is None:
            qsl = attn_metadata.query_start_loc_gpu.clamp(min=0, max=num_tokens).cummax(dim=0).values
            seq_lens = attn_metadata.seq_lens_gpu
            q_lens = torch.diff(qsl)
            full = self._local_dcp_len(seq_lens)
            history = self._local_dcp_len((seq_lens - q_lens).clamp(min=0))
            lengths = (qsl, q_lens, full, history)
            cache["dcp_lengths"] = lengths
        return lengths

    def _step_cached(self, attn_metadata, key, build):
        """Cache a per-step derived tensor so every layer reuses one address.

        QFA plans are keyed on the length tensors' pointers; rebuilding the
        tensors per layer would force one metadata op per layer per step.
        """
        cache = self._qfa_step_cache(attn_metadata)
        value = cache.get(key)
        if value is None:
            value = build()
            cache[key] = value
        return value

    @staticmethod
    def _mask_zero_shards(attn_output, softmax_lse, cu_seqlens_q, local_lens):
        """Clear this rank's contribution for requests with an empty shard.

        QFA cannot express a zero-length KV shard; such requests are fed one
        padding slot and the partial output/LSE is cleared afterwards so the
        LSE merge treats them as -inf.
        """
        rows = torch.arange(attn_output.shape[0], device=attn_output.device, dtype=cu_seqlens_q.dtype)
        req_index = torch.searchsorted(cu_seqlens_q[1:], rows, right=True)
        keep = (local_lens[req_index] > 0).reshape(-1, 1, 1)
        attn_output = attn_output * keep
        softmax_lse = torch.where(keep, softmax_lse, torch.full_like(softmax_lse, float("-inf")))
        return attn_output, softmax_lse

    @staticmethod
    def _lse_to_tth(softmax_lse: torch.Tensor) -> torch.Tensor:
        """QFA LSE (head-major [H, T] or [H, T, 1]) -> DCP merge layout [T, H, 1]."""
        lse = softmax_lse.reshape(softmax_lse.shape[0], softmax_lse.shape[1], -1)[..., :1]
        return lse.transpose(0, 1).contiguous()

    # ------------------------------------------------------------------
    # QFA
    # ------------------------------------------------------------------
    def _qfa_metadata(
        self,
        attn_metadata,
        *,
        cu_seqlens_q,
        seqused_kv,
        cu_seqlens_kv,
        max_seqlen_q,
        mask_mode,
        win_left,
        win_right,
        layout_kv,
        layout_q_descale,
        num_heads,
    ):
        cache = self._qfa_step_cache(attn_metadata)
        # The plan is derived from this call's length tensors; key on their
        # stable pointers so segments/layers with different layouts do not
        # share a stale plan, while graph replay keeps hitting the same key.
        key = (
            "dcp",
            layout_kv,
            num_heads,
            self.num_kv_heads,
            self.head_size,
            max_seqlen_q,
            mask_mode,
            win_left,
            win_right,
            layout_q_descale,
            cu_seqlens_q.data_ptr(),
            None if seqused_kv is None else seqused_kv.data_ptr(),
            None if cu_seqlens_kv is None else cu_seqlens_kv.data_ptr(),
        )
        metadata = cache.get(key)
        if metadata is None:
            from cann_ops_transformer.ops import quant_flash_attn_metadata

            metadata = quant_flash_attn_metadata(
                num_heads,
                self.num_kv_heads,
                self.head_size,
                QFA_QUANT_MODE_MXFP8,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                seqused_q=None,
                seqused_kv=seqused_kv,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=-1,
                mask_mode=mask_mode,
                win_left=win_left,
                win_right=win_right,
                layout_q=QFA_LAYOUT_TND,
                layout_q_descale=layout_q_descale,
                layout_kv=layout_kv,
                layout_out=QFA_LAYOUT_TND,
            )
            cache[key] = metadata
        return metadata

    def _qfa_attention(
        self,
        quant_query: torch.Tensor,
        query_scale: torch.Tensor,
        attn_metadata,
        *,
        layout_kv: str,
        kv_cache=None,
        key_tnd=None,
        value_tnd=None,
        key_scale_tnd=None,
        block_table=None,
        cu_seqlens_q,
        seqused_kv=None,
        cu_seqlens_kv=None,
        max_seqlen_q: int,
        mask_mode: int,
        win_left: int,
        win_right: int,
        num_heads: int,
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one QFA call and return (output [T,H,D], LSE head-major)."""
        from cann_ops_transformer.ops import quant_flash_attn

        scaled_query_scale, layout_q_descale = self._qfa_query_scale_for_layout(query_scale, max_seqlen_q)
        if layout_kv == QFA_LAYOUT_PA_NZ:
            key, value, key_scale, value_scale = kv_cache
            key_scale = key_scale.view(torch.float8_e8m0fnu)
            value_scale = value_scale.view(torch.float8_e8m0fnu)
        else:
            key, value = key_tnd, value_tnd
            key_scale, value_scale = key_scale_tnd, None
            # The TND-KV variant shares the prefill template; force the TND
            # q-scale layout instead of the decode-only N2TGD permute.
            scaled_query_scale, layout_q_descale = query_scale, QFA_LAYOUT_TND
        metadata = self._qfa_metadata(
            attn_metadata,
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=seqused_kv,
            cu_seqlens_kv=cu_seqlens_kv,
            max_seqlen_q=max_seqlen_q,
            mask_mode=mask_mode,
            win_left=win_left,
            win_right=win_right,
            layout_kv=layout_kv,
            layout_q_descale=layout_q_descale,
            num_heads=num_heads,
        )
        result = quant_flash_attn(
            quant_query,
            key,
            value,
            scaled_query_scale.view(torch.float8_e8m0fnu),
            key_scale,
            value_scale,
            QFA_QUANT_MODE_MXFP8,
            block_table=block_table,
            p_scale=getattr(self, "qfa_p_scale", None),
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            seqused_q=None,
            seqused_kv=seqused_kv,
            sinks=None,
            attn_mask=(
                None if mask_mode == QFA_MASK_MODE_NO_MASK else self._qfa_int8_mask(attn_metadata)
            ),
            metadata=metadata,
            softmax_scale=self.scale,
            mask_mode=mask_mode,
            win_left=win_left,
            win_right=win_right,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=-1,
            layout_q=QFA_LAYOUT_TND,
            layout_q_descale=layout_q_descale,
            layout_kv=layout_kv,
            layout_out=QFA_LAYOUT_TND,
            return_softmax_lse=True,
        )
        output = result[0] if isinstance(result, tuple) else result
        output = output.view(num_tokens, num_heads, self.head_size)
        return output, result[1]

    # ------------------------------------------------------------------
    # Sink
    # ------------------------------------------------------------------
    def _apply_sink(self, layer, sink_query, attn_output, softmax_lse, output, num_tokens: int) -> None:
        sink_key = self._qfa_sink_key(layer)
        v_output_scale = getattr(self, "qfa_v_output_scale", None)
        if sink_key is None and v_output_scale is None:
            output[:num_tokens] = attn_output
            return
        # The sink kernel consumes head-major [H, T].
        softmax_lse = softmax_lse.reshape(self.num_heads, num_tokens)
        qfa_sink_apply_triton(
            sink_query,
            None,
            attn_output.contiguous(),
            softmax_lse if sink_key is not None else None,
            sink_key,
            self.scale,
            num_tokens,
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            output,
            v_output_scale=v_output_scale,
        )

    # ------------------------------------------------------------------
    # Window helpers
    # ------------------------------------------------------------------
    def _require_tnd_v_scale(self) -> None:
        """The TND current-KV call has no paged V-scale cache to consume."""
        if getattr(self, "qfa_v_output_scale", None) is None:
            raise NotImplementedError(
                "C8-MXFP8/QFA DCP prefill/spec-verify needs qfa_v_output_scale "
                "(full_mx_recipe or SWA layers). Layers that consume the paged V "
                "scale cannot use the replicated TND current path."
            )

    def _shard_mask_mode(self, max_seqlen_q: int) -> tuple[int, int, int]:
        if self.sliding_window is not None:
            return QFA_MASK_MODE_SLIDING_WINDOW, self.sliding_window // self.dcp_size - 1, 0
        if max_seqlen_q == 1:
            return QFA_MASK_MODE_NO_MASK, -1, -1
        return QFA_MASK_MODE_CAUSAL, -1, -1

    def _current_mask_mode(self) -> tuple[int, int, int]:
        if self.sliding_window is not None:
            return QFA_MASK_MODE_SLIDING_WINDOW, self.sliding_window - 1, 0
        return QFA_MASK_MODE_CAUSAL, -1, -1

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        layer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for AscendC8MXFPAttentionDCPImpl"
            )
        if attn_metadata is None:
            return output.fill_(0)
        if self.pcp_enabled:
            raise NotImplementedError(
                "C8-MXFP8/QFA + DCP supports standalone DCP (PCP=1) only; use "
                "--kv-cache-dtype auto for the PCP+DCP topology."
            )
        if len(kv_cache) < 4:
            raise RuntimeError(
                "C8_MXFP attention requires a (k, v, k_scale, v_scale) KV cache tuple, "
                f"got length {len(kv_cache) if kv_cache is not None else 0}."
            )
        if not attn_metadata.causal:
            raise NotImplementedError("C8_MXFP DCP does not support non-causal attention yet.")
        if self.kv_sharing_target_layer_name is not None:
            raise NotImplementedError(
                "C8-MXFP8/QFA + DCP does not support KV-sharing consumer layers yet."
            )

        num_actual_tokens = attn_metadata.num_actual_tokens
        if self.enable_kv_center and key is not None and num_actual_tokens:
            key = (
                key[:num_actual_tokens].reshape(num_actual_tokens, self.num_kv_heads, self.head_size)
                - layer._c8_k_center
            )
        elif key is not None:
            key = key[:num_actual_tokens]

        if self.c8_qk_rotation == "hadamard":
            assert self.qk_hadamard is not None
            if num_actual_tokens:
                query = (
                    (
                        query[:num_actual_tokens]
                        .reshape(num_actual_tokens, self.num_heads, self.head_size)
                        .float()
                        @ self.qk_hadamard
                    )
                    * 0.08838834764831845
                ).to(query.dtype)
                if key is not None:
                    key = (
                        (
                            key.reshape(num_actual_tokens, self.num_kv_heads, self.head_size).float()
                            @ self.qk_hadamard
                        )
                        * 0.08838834764831845
                    ).to(key.dtype)
                if value is not None:
                    value = value[:num_actual_tokens]
            else:
                query = query[:0].reshape(0, self.num_heads, self.head_size)
                if key is not None:
                    key = key[:0].reshape(0, self.num_kv_heads, self.head_size)
                if value is not None:
                    value = value[:0]
        else:
            query = query[:num_actual_tokens]
            if value is not None:
                value = value[:num_actual_tokens]

        sink_query = query
        record_attention_compute_start()
        if num_actual_tokens == 0:
            return output

        cache_key = key
        cache_value = value
        key_mxfp8 = value_mxfp8 = key_scale = None
        if key is not None and value is not None:
            key_mxfp8, key_scale = torch_npu.npu_dynamic_mx_quant(
                cache_key,
                dst_type=torch.float8_e4m3fn,
                scale_alg=self.mx_scale_alg,
            )
            value_shape = cache_value.shape
            value_mxfp8 = torch_npu.npu_quantize(
                cache_value.view(value_shape[0], -1),
                layer.v_cache_scale_float_reciprocal,
                None,
                torch.float8_e4m3fn,
                -1,
                False,
            )
            value_mxfp8 = value_mxfp8.view((value_shape[0], *value_shape[1:]))
            self.reshape_and_cache(key_mxfp8, value_mxfp8, key_scale, kv_cache, attn_metadata)

        num_decodes = attn_metadata.num_decodes
        num_prefills = attn_metadata.num_prefills
        decode_end = 0
        if num_decodes > 0:
            assert attn_metadata.decode is not None and attn_metadata.decode.actual_seq_lengths_q is not None
            decode_end = attn_metadata.decode.actual_seq_lengths_q[-1]
        prefill_meta = attn_metadata.prefill
        has_history = prefill_meta is not None and prefill_meta.chunked_context is not None

        if num_decodes > 0:
            # Decode always merges across shards: gather this DCP group's head
            # union before quantizing so every rank can score its shard.
            query_dec = self._gather_query_heads(sink_query[:decode_end])
            query_dec_fp8, query_dec_scale = torch_npu.npu_dynamic_mx_quant(
                query_dec,
                dst_type=torch.float8_e4m3fn,
                scale_alg=self.mx_scale_alg,
            )
            self._dcp_decode(
                layer,
                sink_query[:decode_end],
                query_dec_fp8,
                query_dec_scale,
                key_mxfp8[:decode_end] if key_mxfp8 is not None else None,
                value_mxfp8[:decode_end] if value_mxfp8 is not None else None,
                key_scale[:decode_end] if key_scale is not None else None,
                kv_cache,
                attn_metadata,
                output[:decode_end],
                query_dec.shape[1],
            )
        if num_prefills > 0:
            prefill_start = decode_end
            prefill_end = num_actual_tokens
            query_pre = sink_query[prefill_start:prefill_end]
            if has_history:
                # Sharded history needs the head union; a fresh chunk is
                # fully replicated and stays on this rank's heads.
                query_pre = self._gather_query_heads(query_pre)
            query_pre_fp8, query_pre_scale = torch_npu.npu_dynamic_mx_quant(
                query_pre,
                dst_type=torch.float8_e4m3fn,
                scale_alg=self.mx_scale_alg,
            )
            self._dcp_prefill(
                layer,
                sink_query[prefill_start:prefill_end],
                query_pre_fp8,
                query_pre_scale,
                key_mxfp8[prefill_start:prefill_end] if key_mxfp8 is not None else None,
                value_mxfp8[prefill_start:prefill_end] if value_mxfp8 is not None else None,
                key_scale[prefill_start:prefill_end] if key_scale is not None else None,
                kv_cache,
                attn_metadata,
                output[prefill_start:prefill_end],
                query_pre.shape[1],
                has_history,
            )
        return output

    # ------------------------------------------------------------------
    # Decode
    # ------------------------------------------------------------------
    def _dcp_decode(
        self,
        layer,
        sink_query,
        quant_query,
        query_scale,
        cur_key_mxfp8,
        cur_value_mxfp8,
        cur_key_scale,
        kv_cache,
        attn_metadata,
        output,
        num_heads_attn: int,
    ) -> None:
        decode = attn_metadata.decode
        assert decode is not None and decode.actual_seq_lengths_q is not None
        num_tokens = quant_query.shape[0]
        if num_tokens == 0:
            return
        num_decodes = len(decode.actual_seq_lengths_q)
        qsl, _, full_lens, history_lens = self._dcp_step_lengths(attn_metadata, attn_metadata.num_actual_tokens)
        cu_seqlens_q = qsl[: num_decodes + 1]
        q_lens_ends = decode.actual_seq_lengths_q
        max_seqlen_q = max(q_lens_ends[i] - (q_lens_ends[i - 1] if i else 0) for i in range(num_decodes))
        split = max_seqlen_q > 1
        if split:
            if self.sliding_window is not None:
                raise NotImplementedError(
                    "C8-MXFP8/QFA sliding-window layers do not support DCP with speculative "
                    "multi-token verification yet."
                )
            if cur_key_mxfp8 is None:
                raise NotImplementedError(
                    "C8-MXFP8/QFA DCP split decode requires the current K/V."
                )
            self._require_tnd_v_scale()

        if split:
            # History only; the current rows run over the replicated TND K/V.
            mask_mode, win_left, win_right = QFA_MASK_MODE_NO_MASK, -1, -1
            lens_source = history_lens
        else:
            mask_mode, win_left, win_right = self._shard_mask_mode(max_seqlen_q)
            lens_source = full_lens
        shard_lens = self._step_cached(
            attn_metadata,
            ("dcp_decode_lens", split, num_decodes),
            lambda: lens_source[:num_decodes],
        )
        shard_lens_qfa = self._step_cached(
            attn_metadata,
            ("dcp_decode_lens_clamped", split, num_decodes),
            lambda: shard_lens.clamp(min=1),
        )
        shard_out, shard_lse = self._qfa_attention(
            quant_query,
            query_scale,
            attn_metadata,
            layout_kv=QFA_LAYOUT_PA_NZ,
            kv_cache=kv_cache,
            block_table=decode.block_tables[:num_decodes],
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=shard_lens_qfa,
            max_seqlen_q=max_seqlen_q,
            mask_mode=mask_mode,
            win_left=win_left,
            win_right=win_right,
            num_heads=num_heads_attn,
            num_tokens=num_tokens,
        )
        shard_lse_tth = self._lse_to_tth(shard_lse)
        shard_out, shard_lse_tth = self._mask_zero_shards(shard_out, shard_lse_tth, cu_seqlens_q, shard_lens)

        if not split:
            merged, merged_lse = self._merge_dcp_output_and_lse(shard_out, shard_lse_tth)
            self._apply_sink(layer, sink_query, merged, merged_lse.transpose(0, 1), output, num_tokens)
            return

        mask_mode, win_left, win_right = self._current_mask_mode()
        current_out, current_lse = self._qfa_attention(
            quant_query,
            query_scale,
            attn_metadata,
            layout_kv=QFA_LAYOUT_TND,
            key_tnd=cur_key_mxfp8,
            value_tnd=cur_value_mxfp8,
            key_scale_tnd=cur_key_scale,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            mask_mode=mask_mode,
            win_left=win_left,
            win_right=win_right,
            num_heads=num_heads_attn,
            num_tokens=num_tokens,
        )
        history_recv = self._pack_dcp_partial(shard_out, shard_lse_tth)
        combined = fused_dcp_lse_combine(
            history_recv,
            self.head_size,
            scatter_dim=1,
            return_lse=True,
            local_output=current_out.float(),
            local_lse=self._lse_to_tth(current_lse).float(),
        )
        merged = combined[..., :-1].to(sink_query.dtype).contiguous()
        merged_lse = combined[..., -1:].contiguous()
        self._apply_sink(layer, sink_query, merged, merged_lse.transpose(0, 1), output, num_tokens)

    # ------------------------------------------------------------------
    # Prefill
    # ------------------------------------------------------------------
    def _dcp_prefill(
        self,
        layer,
        sink_query,
        quant_query,
        query_scale,
        cur_key_mxfp8,
        cur_value_mxfp8,
        cur_key_scale,
        kv_cache,
        attn_metadata,
        output,
        num_heads_attn: int,
        has_history: bool,
    ) -> None:
        prefill = attn_metadata.prefill
        assert prefill is not None and prefill.actual_seq_lengths_q is not None
        num_tokens = quant_query.shape[0]
        if num_tokens == 0:
            return
        num_prefills = len(prefill.actual_seq_lengths_q)
        q_ends = prefill.actual_seq_lengths_q
        max_seqlen_q = max(q_ends[i] - (q_ends[i - 1] if i else 0) for i in range(num_prefills))
        qsl, _, _, history_lens = self._dcp_step_lengths(attn_metadata, attn_metadata.num_actual_tokens)
        num_decodes = attn_metadata.num_decodes
        cu_seqlens_q = self._step_cached(
            attn_metadata,
            ("dcp_prefill_qsl", num_decodes, num_prefills),
            lambda: (qsl[num_decodes : num_decodes + num_prefills + 1] - qsl[num_decodes]).contiguous(),
        )

        if has_history and self.sliding_window is not None:
            raise NotImplementedError(
                "C8-MXFP8/QFA sliding-window layers do not support DCP with a sharded "
                "prefill history yet."
            )
        if cur_key_mxfp8 is None:
            raise NotImplementedError(
                "C8-MXFP8/QFA DCP prefill requires the current-chunk K/V; it is "
                "unavailable for KV-sharing consumer layers."
            )
        self._require_tnd_v_scale()

        mask_mode, win_left, win_right = self._current_mask_mode()
        current_out, current_lse = self._qfa_attention(
            quant_query,
            query_scale,
            attn_metadata,
            layout_kv=QFA_LAYOUT_TND,
            key_tnd=cur_key_mxfp8,
            value_tnd=cur_value_mxfp8,
            key_scale_tnd=cur_key_scale,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            mask_mode=mask_mode,
            win_left=win_left,
            win_right=win_right,
            num_heads=num_heads_attn,
            num_tokens=num_tokens,
        )
        if not has_history:
            self._apply_sink(layer, sink_query, current_out, current_lse, output, num_tokens)
            return

        history_lens_prefill = self._step_cached(
            attn_metadata,
            ("dcp_prefill_history_lens", num_decodes, num_prefills),
            lambda: history_lens[num_decodes : num_decodes + num_prefills],
        )
        history_lens_prefill_qfa = self._step_cached(
            attn_metadata,
            ("dcp_prefill_history_lens_clamped", num_decodes, num_prefills),
            lambda: history_lens_prefill.clamp(min=1),
        )
        history_out, history_lse = self._qfa_attention(
            quant_query,
            query_scale,
            attn_metadata,
            layout_kv=QFA_LAYOUT_PA_NZ,
            kv_cache=kv_cache,
            block_table=prefill.block_tables[:num_prefills],
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=history_lens_prefill_qfa,
            max_seqlen_q=max_seqlen_q,
            mask_mode=QFA_MASK_MODE_NO_MASK,
            win_left=-1,
            win_right=-1,
            num_heads=num_heads_attn,
            num_tokens=num_tokens,
        )
        history_lse_tth = self._lse_to_tth(history_lse)
        history_out, history_lse_tth = self._mask_zero_shards(
            history_out, history_lse_tth, cu_seqlens_q, history_lens_prefill
        )
        history_recv = self._pack_dcp_partial(history_out, history_lse_tth)
        combined = fused_dcp_lse_combine(
            history_recv,
            self.head_size,
            scatter_dim=1,
            return_lse=True,
            local_output=current_out.float(),
            local_lse=self._lse_to_tth(current_lse).float(),
        )
        merged = combined[..., :-1].to(sink_query.dtype).contiguous()
        merged_lse = combined[..., -1:].contiguous()
        self._apply_sink(layer, sink_query, merged, merged_lse.transpose(0, 1), output, num_tokens)
