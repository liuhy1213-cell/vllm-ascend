# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for the IQuest-Q1 sink attention DCP specialization.

DCP merges partial output/LSE across KV shards before the learned-sink
correction, so the impl must (a) advertise the LSE-for-decode contract,
(b) select the DCP metadata builder, and (c) divide the sliding window by the
DCP size on sharded reads.
"""

from types import SimpleNamespace

import pytest

from vllm_ascend.attention.context_parallel.attention_cp import AscendAttentionDCPImpl
from vllm_ascend.models.iquest_q1 import attention as iquest_attention
from vllm_ascend.models.iquest_q1.attention import IQuestQ1AscendAttentionImpl
from vllm_ascend.models.iquest_q1.attention_dcp import IQuestQ1AscendAttentionDCPImpl


def _dcp_impl(sliding_window=4096, dcp_size=2):
    impl = IQuestQ1AscendAttentionDCPImpl.__new__(IQuestQ1AscendAttentionDCPImpl)
    impl.sliding_window = sliding_window
    impl.dcp_size = dcp_size
    return impl


def _with_interleave(impl, interleave):
    impl.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=interleave)
    )
    return impl


def test_backend_selects_dcp_impl_and_builder(monkeypatch):
    monkeypatch.setattr(iquest_attention, "enable_dcp", lambda: True)
    impl_cls = iquest_attention.IQuestQ1AscendAttentionBackend.get_impl_cls()
    builder_cls = iquest_attention.IQuestQ1AscendAttentionBackend.get_builder_cls()
    assert impl_cls is IQuestQ1AscendAttentionDCPImpl
    assert builder_cls.__name__ == "AscendAttentionDCPMetadataBuilder"

    monkeypatch.setattr(iquest_attention, "enable_dcp", lambda: False)
    assert iquest_attention.IQuestQ1AscendAttentionBackend.get_impl_cls() is IQuestQ1AscendAttentionImpl
    assert (
        iquest_attention.IQuestQ1AscendAttentionBackend.get_builder_cls()
        is iquest_attention.AscendAttentionMetadataBuilder
    )


def test_dcp_impl_is_a_dcp_backend_with_sink_and_lse():
    assert issubclass(IQuestQ1AscendAttentionDCPImpl, AscendAttentionDCPImpl)
    assert IQuestQ1AscendAttentionDCPImpl.supports_dcp is True
    assert IQuestQ1AscendAttentionDCPImpl.can_return_lse_for_decode is True
    # The sink correction is inherited from the bf16 sink impl.
    assert IQuestQ1AscendAttentionDCPImpl._apply_sink_key is IQuestQ1AscendAttentionImpl._apply_sink_key


def test_standalone_dcp_requires_tp_multiple_of_kv_heads():
    impl = _dcp_impl(dcp_size=2)
    impl.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, tensor_parallel_size=8),
        model_config=SimpleNamespace(get_total_num_kv_heads=lambda: 8),
    )
    with pytest.raises(ValueError, match="tensor_parallel_size // num_kv_heads"):
        impl._validate_gqa_dcp()


def test_standalone_dcp_accepts_tp16_for_eight_kv_heads():
    impl = _dcp_impl(dcp_size=2)
    impl.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, tensor_parallel_size=16),
        model_config=SimpleNamespace(get_total_num_kv_heads=lambda: 8),
    )
    impl._validate_gqa_dcp()


def test_pcp_stacked_dcp_skips_standalone_tp_rule():
    impl = _dcp_impl(dcp_size=2)
    impl.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=2, tensor_parallel_size=8),
        model_config=SimpleNamespace(get_total_num_kv_heads=lambda: 8),
    )
    impl._validate_gqa_dcp()


def test_swa_window_divides_by_dcp_on_shards():
    impl = _dcp_impl(sliding_window=4096, dcp_size=2)
    current = impl._swa_window_kwargs(is_current=True, causal=True)
    assert current == {"sparse_mode": 4, "pre_tokens": 4095, "next_tokens": 0}

    shard = impl._swa_window_kwargs(is_current=False, causal=True)
    assert shard["pre_tokens"] == 4096 // 2 - 1
    assert shard["sparse_mode"] == 4

    # Non-causal and full-attention layers keep the v1 path.
    assert impl._swa_window_kwargs(is_current=False, causal=False) == {}
    impl.sliding_window = None
    assert impl._swa_window_kwargs(is_current=False, causal=True) == {}


def test_swa_dcp_requires_token_interleave():
    impl = _with_interleave(_dcp_impl(), interleave=512)
    with pytest.raises(ValueError, match="interleave_size=1"):
        impl._validate_swa_dcp()


def test_swa_dcp_requires_divisible_window():
    impl = _with_interleave(_dcp_impl(sliding_window=4097, dcp_size=2), interleave=1)
    with pytest.raises(ValueError, match="divisible"):
        impl._validate_swa_dcp()


def test_swa_dcp_accepts_exact_window():
    impl = _with_interleave(_dcp_impl(sliding_window=4096, dcp_size=2), interleave=1)
    impl._validate_swa_dcp()
    # Full-attention layers are exempt from the window checks.
    impl = _with_interleave(_dcp_impl(sliding_window=None, dcp_size=2), interleave=512)
    impl._validate_swa_dcp()


def test_swa_dcp_rejects_split_verify(monkeypatch):
    """Multi-token verification needs a per-query window; a constant pre_tokens
    cannot express it, so the sink+DCP path must reject it explicitly."""
    from vllm_ascend.models.iquest_q1 import attention_dcp as mod

    import torch

    impl = _dcp_impl(sliding_window=4096, dcp_size=2)
    impl.key_cache = torch.zeros(2, 128, 8, 64)
    impl.value_cache = torch.zeros(2, 128, 8, 64)
    impl._dcp_all_gather_fragments = lambda query, dim: (query,)
    impl.vllm_config = SimpleNamespace(speculative_config=None)
    monkeypatch.setattr(mod, "use_history_current_split_decode", lambda *a, **k: True)
    monkeypatch.setattr(mod, "_EXTRA_CTX", SimpleNamespace(is_draft_model=False, is_draft_model_prefill=False))

    metadata = SimpleNamespace(decode=SimpleNamespace())
    with pytest.raises(NotImplementedError, match="speculative"):
        impl._forward_decode_dcp(torch.zeros(2, 8, 64), metadata)


def test_swa_dcp_rejects_sharded_prefill_history():
    """A continuing chunked prefill reads a DCP-sharded history whose per-query
    window is not a constant, so the path must reject it explicitly."""
    from vllm_ascend.attention.context_parallel.attention_cp import AscendAttentionDCPMetadata
    from vllm_ascend.models.iquest_q1.attention_dcp import IQuestQ1AscendAttentionDCPImpl

    impl = _dcp_impl(sliding_window=4096, dcp_size=2)
    metadata = AscendAttentionDCPMetadata(
        num_decodes=0,
        num_prefills=1,
        num_decode_tokens=0,
        num_actual_tokens=4,
        prefill=SimpleNamespace(actual_seq_lengths_q=[4], chunked_context=object()),
    )
    with pytest.raises(NotImplementedError, match="sharded"):
        IQuestQ1AscendAttentionDCPImpl.forward_impl(impl, object(), object(), object(), (), metadata, object())
