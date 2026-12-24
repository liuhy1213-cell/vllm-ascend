# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for the IQuest-Q1 sink attention DCP specialization.

DCP merges partial output/LSE across KV shards before the learned-sink
correction, so the impl must (a) advertise the LSE-for-decode contract,
(b) select the DCP metadata builder, and (c) divide the sliding window by the
DCP size on sharded reads.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.context_parallel.attention_cp import AscendAttentionDCPImpl
from vllm_ascend.models.iquest_q1 import attention as iquest_attention
from vllm_ascend.models.iquest_q1 import attention_dcp as dcp_attention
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


# ---------------------------------------------------------------------------
# Eager fast decode merge selection / fallback
# ---------------------------------------------------------------------------


def _fast_dcp_impl(dcp_size=2, pcp_world=2, tp_world=4, enabled=True):
    impl = _dcp_impl(sliding_window=None, dcp_size=dcp_size)
    impl.pcp_group = SimpleNamespace(
        world_size=pcp_world,
        unique_name="pcp",
        device_group=object(),
    )
    impl.tp_group = SimpleNamespace(world_size=tp_world, unique_name="tp")
    impl.dcp_group = SimpleNamespace(world_size=dcp_size, unique_name="dcp")
    if enabled is not None:
        impl._dcp_fast_merge_enabled = enabled
    return impl


def _fast_inputs(num_tokens=1, num_heads=12, head_dim=128, dtype=torch.bfloat16):
    attn_output = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype)
    softmax_lse = torch.randn(num_tokens, num_heads, 1, dtype=torch.float32)
    return attn_output, softmax_lse


class _FakeFastDecodeMerge:
    instances = []
    result = "fast-result"

    def __init__(self, pcp_group, dcp_size, device_group, enabled=True):
        self.pcp_group = pcp_group
        self.dcp_size = dcp_size
        self.device_group = device_group
        self.enabled = enabled
        self.merge_calls = []
        _FakeFastDecodeMerge.instances.append(self)

    def merge(self, attn_output, softmax_lse, **kwargs):
        self.merge_calls.append((attn_output, softmax_lse, kwargs))
        return _FakeFastDecodeMerge.result


def test_fast_decode_merge_selects_helper_for_supported_topology(monkeypatch):
    _FakeFastDecodeMerge.instances = []
    _FakeFastDecodeMerge.result = ("merged", "merged_lse")
    monkeypatch.setattr(dcp_attention, "FastDcpDecodeMerge", _FakeFastDecodeMerge)
    monkeypatch.setattr(dcp_attention, "is_torch_compiling", lambda: False)
    monkeypatch.setattr(
        dcp_attention,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=False, is_draft_model=False, is_draft_model_prefill=False),
    )
    impl = _fast_dcp_impl()
    attn_output, softmax_lse = _fast_inputs()

    assert impl._try_fast_decode_merge(attn_output, softmax_lse) == ("merged", "merged_lse")
    assert len(_FakeFastDecodeMerge.instances) == 1
    helper = _FakeFastDecodeMerge.instances[0]
    assert helper.pcp_group is impl.pcp_group
    assert helper.dcp_size == 1
    assert helper.device_group is impl.pcp_group.device_group
    assert helper.enabled is True
    assert helper.merge_calls == [
        (
            attn_output,
            softmax_lse,
            {"scatter_size": 1, "capturing": False, "compiling": False},
        )
    ]


def test_fast_decode_merge_disabled_by_env_uses_legacy(monkeypatch):
    monkeypatch.setattr(dcp_attention.envs, "VLLM_ASCEND_DCP_FAST_MERGE", False)

    def _fail(*args, **kwargs):
        raise AssertionError("fast helper must not be constructed when disabled")

    monkeypatch.setattr(dcp_attention, "FastDcpDecodeMerge", _fail)
    impl = _fast_dcp_impl(enabled=None)
    attn_output, softmax_lse = _fast_inputs()
    assert impl._try_fast_decode_merge(attn_output, softmax_lse) is None


def test_fast_decode_merge_rejects_graph_capture_and_compile(monkeypatch):
    monkeypatch.setattr(
        dcp_attention,
        "FastDcpDecodeMerge",
        Mock(side_effect=AssertionError("fast helper must not be constructed")),
    )
    attn_output, softmax_lse = _fast_inputs()

    monkeypatch.setattr(dcp_attention, "is_torch_compiling", lambda: False)
    monkeypatch.setattr(
        dcp_attention,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=True, is_draft_model=False, is_draft_model_prefill=False),
    )
    impl = _fast_dcp_impl()
    assert impl._try_fast_decode_merge(attn_output, softmax_lse) is None

    monkeypatch.setattr(
        dcp_attention,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=False, is_draft_model=False, is_draft_model_prefill=False),
    )
    monkeypatch.setattr(dcp_attention, "is_torch_compiling", lambda: True)
    assert impl._try_fast_decode_merge(attn_output, softmax_lse) is None


def test_fast_decode_merge_rejects_non_one_scatter_size(monkeypatch):
    monkeypatch.setattr(dcp_attention, "FastDcpDecodeMerge", Mock(side_effect=AssertionError("not constructed")))
    monkeypatch.setattr(dcp_attention, "is_torch_compiling", lambda: False)
    monkeypatch.setattr(
        dcp_attention,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=False, is_draft_model=False, is_draft_model_prefill=False),
    )
    # DCP spans more ranks than PCP, so the legacy path needs a TP All2All
    # (scatter_size > 1) and the PCP-only fast path is ineligible.
    impl = _fast_dcp_impl(dcp_size=4, pcp_world=2, tp_world=4)
    attn_output, softmax_lse = _fast_inputs()
    assert impl._try_fast_decode_merge(attn_output, softmax_lse) is None


def test_fast_decode_merge_is_new_safe_and_rejects_unsupported_shape(monkeypatch):
    # A legacy UT-style __new__ instance has no group attributes and must not
    # raise when it reaches the fast selection helper.
    bare = _dcp_impl()
    attn_output, softmax_lse = _fast_inputs()
    assert bare._try_fast_decode_merge(attn_output, softmax_lse) is None
    assert bare._try_fast_sink(attn_output, attn_output, softmax_lse, 1) is False

    from vllm_ascend.ops.triton.dcp import dcp_decode_fast as fast_mod

    monkeypatch.setattr(fast_mod, "is_950", lambda: True)
    monkeypatch.setattr(fast_mod, "_is_npu_device", lambda device: True)
    monkeypatch.setattr(fast_mod, "is_graph_capturing", lambda: False)
    monkeypatch.setattr(fast_mod, "is_torch_compiling", lambda: False)
    gather = Mock()
    monkeypatch.setattr(fast_mod.dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(dcp_attention, "is_torch_compiling", lambda: False)
    monkeypatch.setattr(
        dcp_attention,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=False, is_draft_model=False, is_draft_model_prefill=False),
    )
    impl = _fast_dcp_impl()
    assert impl._try_fast_decode_merge(attn_output.float(), softmax_lse) is None
    gather.assert_not_called()


def test_forward_decode_dcp_fast_merge_uses_fast_sink(monkeypatch):
    impl = _fast_dcp_impl()
    impl.key_cache = torch.zeros(2, 128, 8, 64)
    impl.value_cache = torch.zeros(2, 128, 8, 64)
    impl.vllm_config = SimpleNamespace(speculative_config=None)
    query = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    history_output, history_lse = _fast_inputs()
    merged = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    merged_lse = torch.randn(1, 12, 1, dtype=torch.float32)
    impl._dcp_all_gather_fragments = lambda query, dim: (query,)
    impl._run_dcp_attention = lambda *args, **kwargs: (history_output, history_lse)
    impl._try_fast_decode_merge = lambda out, lse: (merged, merged_lse)
    sink_calls = []
    impl._try_fast_sink = lambda q, out, lse, tokens: sink_calls.append((q, out, lse, tokens)) or True
    impl._apply_sink_key = Mock(side_effect=AssertionError("legacy sink must not run"))

    monkeypatch.setattr(dcp_attention, "use_history_current_split_decode", lambda *a, **k: False)
    monkeypatch.setattr(
        dcp_attention,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=False, is_draft_model=False, is_draft_model_prefill=False),
    )
    metadata = SimpleNamespace(decode=SimpleNamespace())
    result = impl._forward_decode_dcp(query, metadata)
    assert result is merged
    assert sink_calls == [(query, merged, merged_lse, 1)]
    impl._apply_sink_key.assert_not_called()


def test_forward_decode_dcp_fast_merge_falls_back_to_legacy_sink_and_merge(monkeypatch):
    impl = _fast_dcp_impl()
    impl.key_cache = torch.zeros(2, 128, 8, 64)
    impl.value_cache = torch.zeros(2, 128, 8, 64)
    impl.vllm_config = SimpleNamespace(speculative_config=None)
    query = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    history_output, history_lse = _fast_inputs()
    merged = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    merged_lse = torch.randn(1, 12, 1, dtype=torch.float32)
    legacy_merged = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    legacy_lse = torch.randn(1, 12, 1, dtype=torch.float32)
    impl._dcp_all_gather_fragments = lambda query, dim: (query,)
    impl._run_dcp_attention = lambda *args, **kwargs: (history_output, history_lse)
    impl._apply_sink_key = Mock()

    monkeypatch.setattr(dcp_attention, "use_history_current_split_decode", lambda *a, **k: False)
    monkeypatch.setattr(
        dcp_attention,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=False, is_draft_model=False, is_draft_model_prefill=False),
    )
    metadata = SimpleNamespace(decode=SimpleNamespace())

    # Fast merge succeeded, but the fast sink declined the layout.
    impl._try_fast_decode_merge = lambda out, lse: (merged, merged_lse)
    impl._try_fast_sink = lambda *args: False
    result = impl._forward_decode_dcp(query, metadata)
    assert result is merged
    impl._apply_sink_key.assert_called_once_with(query, merged, merged_lse, 1)

    # Fast merge itself is unavailable: both legacy merge and sink run.
    impl._apply_sink_key.reset_mock()
    impl._try_fast_decode_merge = lambda out, lse: None
    impl._try_fast_sink = Mock(side_effect=AssertionError("fast sink must not run without fast merge"))
    impl._merge_dcp_output_and_lse = lambda out, lse: (legacy_merged, legacy_lse)
    result = impl._forward_decode_dcp(query, metadata)
    assert result is legacy_merged
    impl._apply_sink_key.assert_called_once_with(query, legacy_merged, legacy_lse, 1)


def test_try_fast_sink_delegates_to_launcher(monkeypatch):
    calls = {}

    class _FakeLauncher:
        def apply(self, *args):
            calls["args"] = args
            return True

    monkeypatch.setattr(dcp_attention, "FastSinkApply", _FakeLauncher)
    impl = _dcp_impl()
    impl._sink_key = torch.randn(2, 8)
    impl.scale = 0.125
    impl.num_heads = 4
    impl.num_kv_heads = 2
    impl.head_size = 8
    query = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    attn_output = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    lse = torch.randn(1, 4, 1, dtype=torch.float32)

    assert impl._try_fast_sink(query, attn_output, lse, 1) is True
    assert calls["args"] == (
        query,
        attn_output,
        lse,
        impl._sink_key,
        0.125,
        1,
        4,
        2,
        8,
    )
