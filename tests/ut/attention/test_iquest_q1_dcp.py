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

import numpy as np
import pytest
import torch

from vllm_ascend.attention.context_parallel.attention_cp import AscendAttentionDCPImpl, AscendAttentionDCPMetadata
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
    _FakeFastDecodeMerge.result = ("merged", "merged_lse", True)
    monkeypatch.setattr(dcp_attention, "FastDcpDecodeMerge", _FakeFastDecodeMerge)
    monkeypatch.setattr(dcp_attention, "is_torch_compiling", lambda: False)
    monkeypatch.setattr(
        dcp_attention,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=False, is_draft_model=False, is_draft_model_prefill=False),
    )
    impl = _fast_dcp_impl()
    impl._sink_key = torch.randn(2, 128)
    impl.scale = 0.125
    impl.num_kv_heads = 2
    attn_output, softmax_lse = _fast_inputs()
    query = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    out = torch.empty(1, 12, 128, dtype=torch.bfloat16)

    assert impl._try_fast_decode_merge(query, attn_output, softmax_lse, out=out) == (
        "merged",
        "merged_lse",
        True,
    )
    assert len(_FakeFastDecodeMerge.instances) == 1
    helper = _FakeFastDecodeMerge.instances[0]
    assert helper.pcp_group is impl.pcp_group
    assert helper.dcp_size == 1
    assert helper.device_group is impl.pcp_group.device_group
    assert helper.enabled is True
    assert len(helper.merge_calls) == 1
    merge_out, merge_lse, kwargs = helper.merge_calls[0]
    assert merge_out is attn_output and merge_lse is softmax_lse
    assert kwargs["scatter_size"] == 1
    assert kwargs["capturing"] is False
    assert kwargs["compiling"] is False
    assert kwargs["out"] is out
    sink = kwargs["sink"]
    assert sink[0] is query
    assert sink[1] is impl._sink_key
    assert sink[2] == 0.125
    assert sink[3] == 2


def test_fast_decode_merge_passes_no_sink_bundle_without_sink_key(monkeypatch):
    _FakeFastDecodeMerge.instances = []
    _FakeFastDecodeMerge.result = ("merged", "merged_lse", False)
    monkeypatch.setattr(dcp_attention, "FastDcpDecodeMerge", _FakeFastDecodeMerge)
    monkeypatch.setattr(dcp_attention, "is_torch_compiling", lambda: False)
    monkeypatch.setattr(
        dcp_attention,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=False, is_draft_model=False, is_draft_model_prefill=False),
    )
    impl = _fast_dcp_impl()
    attn_output, softmax_lse = _fast_inputs()
    query = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    assert impl._try_fast_decode_merge(query, attn_output, softmax_lse) is not None
    helper = _FakeFastDecodeMerge.instances[0]
    assert helper.merge_calls[0][2]["sink"] is None
    assert helper.merge_calls[0][2]["out"] is None


def test_fast_decode_merge_disabled_by_env_uses_legacy(monkeypatch):
    monkeypatch.setattr(dcp_attention.envs, "VLLM_ASCEND_DCP_FAST_MERGE", False)

    def _fail(*args, **kwargs):
        raise AssertionError("fast helper must not be constructed when disabled")

    monkeypatch.setattr(dcp_attention, "FastDcpDecodeMerge", _fail)
    impl = _fast_dcp_impl(enabled=None)
    attn_output, softmax_lse = _fast_inputs()
    query = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    assert impl._try_fast_decode_merge(query, attn_output, softmax_lse) is None


def test_fast_decode_merge_rejects_graph_capture_and_compile(monkeypatch):
    monkeypatch.setattr(
        dcp_attention,
        "FastDcpDecodeMerge",
        Mock(side_effect=AssertionError("fast helper must not be constructed")),
    )
    attn_output, softmax_lse = _fast_inputs()
    query = torch.randn(1, 12, 128, dtype=torch.bfloat16)

    monkeypatch.setattr(dcp_attention, "is_torch_compiling", lambda: False)
    monkeypatch.setattr(
        dcp_attention,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=True, is_draft_model=False, is_draft_model_prefill=False),
    )
    impl = _fast_dcp_impl()
    assert impl._try_fast_decode_merge(query, attn_output, softmax_lse) is None

    monkeypatch.setattr(
        dcp_attention,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=False, is_draft_model=False, is_draft_model_prefill=False),
    )
    monkeypatch.setattr(dcp_attention, "is_torch_compiling", lambda: True)
    assert impl._try_fast_decode_merge(query, attn_output, softmax_lse) is None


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
    query = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    assert impl._try_fast_decode_merge(query, attn_output, softmax_lse) is None


def test_fast_decode_merge_caches_merge_groups(monkeypatch):
    impl = _fast_dcp_impl()
    calls = []
    impl._dcp_merge_groups = lambda: calls.append(1) or (1, "tp", "pcp")
    assert impl._cached_merge_groups() == (1, "tp", "pcp")
    assert impl._cached_merge_groups() == (1, "tp", "pcp")
    assert len(calls) == 1


def test_fast_decode_merge_is_new_safe_and_rejects_unsupported_shape(monkeypatch):
    # A legacy UT-style __new__ instance has no group attributes and must not
    # raise when it reaches the fast selection helper.
    bare = _dcp_impl()
    attn_output, softmax_lse = _fast_inputs()
    query = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    assert bare._try_fast_decode_merge(query, attn_output, softmax_lse) is None
    assert bare._try_fast_sink(query, attn_output, softmax_lse, 1) is False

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
    assert impl._try_fast_decode_merge(query, attn_output.float(), softmax_lse) is None
    gather.assert_not_called()


# ---------------------------------------------------------------------------
# _forward_decode_dcp sink handling
# ---------------------------------------------------------------------------


def _decode_setup(monkeypatch):
    impl = _fast_dcp_impl()
    impl.key_cache = torch.zeros(2, 128, 8, 64)
    impl.value_cache = torch.zeros(2, 128, 8, 64)
    impl.vllm_config = SimpleNamespace(speculative_config=None)
    query = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    history_output, history_lse = _fast_inputs()
    merged = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    merged_lse = torch.randn(1, 12, 1, dtype=torch.float32)
    impl._dcp_all_gather_fragments = lambda q, dim: (q,)
    impl._run_dcp_attention = lambda *args, **kwargs: (history_output, history_lse)
    monkeypatch.setattr(dcp_attention, "use_history_current_split_decode", lambda *a, **k: False)
    monkeypatch.setattr(
        dcp_attention,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=False, is_draft_model=False, is_draft_model_prefill=False),
    )
    metadata = SimpleNamespace(decode=SimpleNamespace())
    return impl, query, history_output, history_lse, merged, merged_lse, metadata


def test_forward_decode_dcp_skips_sink_when_fused(monkeypatch):
    impl, query, history_output, history_lse, merged, merged_lse, metadata = _decode_setup(monkeypatch)
    out = torch.empty_like(query)
    impl._try_fast_decode_merge = lambda q, out_arg, lse, out=None: (merged, merged_lse, True)
    impl._try_fast_sink = Mock(side_effect=AssertionError("fast sink must not run when fused"))
    impl._apply_sink_key = Mock(side_effect=AssertionError("legacy sink must not run when fused"))
    result = impl._forward_decode_dcp(query, metadata, out=out)
    assert result is merged
    impl._try_fast_sink.assert_not_called()
    impl._apply_sink_key.assert_not_called()


def test_forward_decode_dcp_fast_merge_non_fused_uses_fast_sink(monkeypatch):
    impl, query, history_output, history_lse, merged, merged_lse, metadata = _decode_setup(monkeypatch)
    impl._try_fast_decode_merge = lambda q, out_arg, lse, out=None: (merged, merged_lse, False)
    sink_calls = []
    impl._try_fast_sink = lambda q, out, lse, tokens: sink_calls.append((q, out, lse, tokens)) or True
    impl._apply_sink_key = Mock(side_effect=AssertionError("legacy sink must not run"))
    result = impl._forward_decode_dcp(query, metadata)
    assert result is merged
    assert sink_calls == [(query, merged, merged_lse, 1)]
    impl._apply_sink_key.assert_not_called()


def test_forward_decode_dcp_fast_merge_falls_back_to_legacy_sink_and_merge(monkeypatch):
    impl, query, history_output, history_lse, merged, merged_lse, metadata = _decode_setup(monkeypatch)
    legacy_merged = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    legacy_lse = torch.randn(1, 12, 1, dtype=torch.float32)
    impl._apply_sink_key = Mock()

    # Fast merge succeeded without fused sink, but the fast sink declined the layout.
    impl._try_fast_decode_merge = lambda q, out_arg, lse, out=None: (merged, merged_lse, False)
    impl._try_fast_sink = lambda *args: False
    result = impl._forward_decode_dcp(query, metadata)
    assert result is merged
    impl._apply_sink_key.assert_called_once_with(query, merged, merged_lse, 1)

    # Fast merge itself is unavailable: both legacy merge and sink run.
    impl._apply_sink_key.reset_mock()
    impl._try_fast_decode_merge = lambda q, out_arg, lse, out=None: None
    impl._try_fast_sink = Mock(side_effect=AssertionError("fast sink must not run without fast merge"))
    impl._merge_dcp_output_and_lse = lambda out, lse: (legacy_merged, legacy_lse)
    result = impl._forward_decode_dcp(query, metadata)
    assert result is legacy_merged
    impl._apply_sink_key.assert_called_once_with(query, legacy_merged, legacy_lse, 1)


def test_forward_decode_dcp_forwards_out_to_fast_merge(monkeypatch):
    impl, query, history_output, history_lse, merged, merged_lse, metadata = _decode_setup(monkeypatch)
    out = torch.empty_like(query)
    seen = {}
    impl._try_fast_decode_merge = lambda q, out_arg, lse, out=None: seen.update(q=q, out=out) or (
        merged,
        merged_lse,
        True,
    )
    assert impl._forward_decode_dcp(query, metadata, out=out) is merged
    assert seen["q"] is query and seen["out"] is out


def test_forward_impl_writes_direct_out_without_copy_or_copies_workspace(monkeypatch):
    impl, query, history_output, history_lse, merged, merged_lse, _ = _decode_setup(monkeypatch)
    output = torch.zeros(1, 12, 128, dtype=torch.bfloat16)
    metadata = AscendAttentionDCPMetadata(
        num_decodes=1,
        num_prefills=0,
        num_decode_tokens=1,
        num_actual_tokens=1,
        decode=SimpleNamespace(actual_seq_lengths_q=[1]),
    )
    # Case 1: fast merge wrote directly into output[:1].
    def fake_decode_direct(query_slice, attn_metadata, key=None, value=None, out=None):
        out.copy_(merged)
        return out

    impl._forward_decode_dcp = fake_decode_direct
    result = IQuestQ1AscendAttentionDCPImpl.forward_impl(impl, query, None, None, (), metadata, output)
    assert result is output
    assert torch.equal(output, merged)

    # Case 2: fast merge returned a separate workspace tensor; must be copied.
    other = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    output2 = torch.zeros(1, 12, 128, dtype=torch.bfloat16)
    impl._forward_decode_dcp = lambda q, m, key=None, value=None, out=None: other
    result2 = IQuestQ1AscendAttentionDCPImpl.forward_impl(impl, query, None, None, (), metadata, output2)
    assert result2 is output2
    assert torch.equal(output2, other)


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


# ---------------------------------------------------------------------------
# Eager FIA kwargs metadata cache
# ---------------------------------------------------------------------------


def _fia_metadata(**decode_overrides):
    decode = SimpleNamespace(
        actual_seq_lengths_q=[1],
        block_tables=torch.zeros(1, 4, dtype=torch.int32),
        seq_lens_list=[6],
        cp_history_seq_len=[5],
        num_computed_tokens_of_dcp=np.array([[5, 5]], dtype=np.int32),
    )
    for key, value in decode_overrides.items():
        setattr(decode, key, value)
    return SimpleNamespace(
        decode=decode,
        causal=True,
        attn_mask=torch.zeros(1, 1, dtype=torch.bool),
    )


def _fia_impl():
    impl = _dcp_impl(sliding_window=None, dcp_size=2)
    impl.dcp_rank = 0
    impl.num_kv_heads = 2
    impl.scale = 0.125
    impl.key_cache = torch.zeros(2, 128, 8, 64)
    return impl


def test_eager_fia_kwargs_cache_reuses_dict_for_same_signature(monkeypatch):
    impl = _fia_impl()
    calls = []
    original = impl._compose_dcp_fia_kwargs
    impl._compose_dcp_fia_kwargs = lambda *a, **k: calls.append(1) or original(*a, **k)
    metadata = _fia_metadata()
    kind = dcp_attention.CPKVScope.FULL

    kwargs1 = impl._eager_dcp_fia_kwargs(metadata, kind, 12)
    kwargs2 = impl._eager_dcp_fia_kwargs(metadata, kind, 12)
    assert kwargs1 is kwargs2
    assert len(calls) == 1
    assert kwargs1["actual_seq_lengths"] == [1]
    assert kwargs1["actual_seq_lengths_kv"] == [5]
    assert kwargs1["block_table"] is metadata.decode.block_tables
    assert kwargs1["block_size"] == 128
    assert kwargs1["inner_precise"] == 1
    assert kwargs1["softmax_lse_flag"] is True

    # Length/content changes bypass the cache.
    metadata.decode.actual_seq_lengths_q = [1, 1]
    kwargs3 = impl._eager_dcp_fia_kwargs(metadata, kind, 12)
    assert kwargs3 is not kwargs1
    assert len(calls) == 2

    metadata.decode.seq_lens_list = [7]
    metadata.decode.num_computed_tokens_of_dcp = np.array([[7, 7], [7, 7]], dtype=np.int32)
    kwargs4 = impl._eager_dcp_fia_kwargs(metadata, kind, 12)
    assert kwargs4 is not kwargs3
    assert len(calls) == 3

    # New block table / mask object / causal flag invalidate as well.
    metadata.decode.block_tables = torch.zeros(1, 4, dtype=torch.int32)
    kwargs5 = impl._eager_dcp_fia_kwargs(metadata, kind, 12)
    assert kwargs5 is not kwargs4
    metadata.attn_mask = torch.zeros(1, 1, dtype=torch.bool)
    kwargs6 = impl._eager_dcp_fia_kwargs(metadata, kind, 12)
    assert kwargs6 is not kwargs5
    metadata.causal = False
    kwargs7 = impl._eager_dcp_fia_kwargs(metadata, kind, 12)
    assert kwargs7 is not kwargs6
    assert len(calls) == 6


def test_eager_fia_kwargs_window_and_current_kinds():
    impl = _fia_impl()
    impl.sliding_window = 4096
    metadata = _fia_metadata()
    window = impl._eager_dcp_fia_kwargs(metadata, dcp_attention.CPKVScope.FULL, 12)
    assert window["sparse_mode"] == 4
    assert window["pre_tokens"] == 4096 // 2 - 1
    assert window["next_tokens"] == 0
    assert window["atten_mask"] is metadata.attn_mask

    current = impl._eager_dcp_fia_kwargs(metadata, dcp_attention.CPKVScope.CURRENT, 12)
    assert current["sparse_mode"] == 4
    assert current["pre_tokens"] == 4095
    assert current["block_table"] is None
    assert current["actual_seq_lengths_kv"] == [1]
    assert "block_size" not in current


def test_run_dcp_attention_capturing_still_uses_provider(monkeypatch):
    impl = _fia_impl()
    impl._graph_metadata_layer_name = lambda: None
    impl._use_max_workspace_for_fia_graph = False
    metadata = _fia_metadata()
    provider_calls = []

    class _FakeProvider:
        def __init__(self, layer_name, dcp_rank, attention_kind):
            self.metadata_layer_name = layer_name
            self.layer_name = (layer_name, attention_kind)
            self.resolve_calls = []

        def resolve(self, attn_metadata):
            self.resolve_calls.append(attn_metadata)
            provider_calls.append(self)
            return {
                "actual_seq_lengths": [1],
                "actual_seq_lengths_kv": [5],
                "block_table": metadata.decode.block_tables,
            }

    registered = []

    class _FakeTorchNpu:
        @staticmethod
        def _npu_fused_infer_attention_score_get_max_workspace(query, key, value, **kwargs):
            return torch.empty(8, dtype=torch.uint8)

        class _Out:
            pass

        npu_fused_infer_attention_score = SimpleNamespace(out=_Out())

    monkeypatch.setattr(dcp_attention, "DCPFIAParamProvider", _FakeProvider)
    monkeypatch.setattr(dcp_attention, "get_capture_resource", lambda key, fn, use_max: fn())
    monkeypatch.setattr(
        dcp_attention,
        "register_task",
        lambda fn, kwargs, provider: registered.append((kwargs, provider)),
    )
    monkeypatch.setattr(dcp_attention, "torch_npu", _FakeTorchNpu)
    monkeypatch.setattr(dcp_attention, "_EXTRA_CTX", SimpleNamespace(capturing=True))
    impl._eager_dcp_fia_kwargs = Mock(side_effect=AssertionError("eager cache must not run while capturing"))

    query = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    key = torch.randn(2, 128, 8, 64, dtype=torch.bfloat16)
    value = torch.randn(2, 128, 8, 64, dtype=torch.bfloat16)
    output, lse = impl._run_dcp_attention(query, key, value, metadata, dcp_attention.CPKVScope.FULL, 12)
    assert output.shape == (1, 12, 128) and lse.shape == (1, 12, 1)
    assert len(provider_calls) == 1
    assert provider_calls[0].resolve_calls[0] == {None: metadata}
    assert len(registered) == 1
    assert registered[0][0]["query"] is query
    assert registered[0][1] is provider_calls[0]


# ---------------------------------------------------------------------------
# Prefill current-KV gather and cached sink
# ---------------------------------------------------------------------------


class _FakePrefillGather:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def run(self, key, value, indices):
        self.calls.append((key, value, indices))
        return self.result


def _prefill_context(monkeypatch):
    monkeypatch.setattr(dcp_attention, "record_attention_compute_start", lambda: fia_calls.append("record"))
    fia_calls = []
    fia_kwargs = []
    out = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    lse = torch.randn(4, 12, 1, dtype=torch.float32)

    def fake_fia(query, key, value, **kwargs):
        fia_calls.append("fia")
        fia_kwargs.append({"query": query, "key": key, "value": value, **kwargs})
        return out, lse

    monkeypatch.setattr(
        dcp_attention,
        "torch_npu",
        SimpleNamespace(npu_fused_infer_attention_score=fake_fia),
    )
    impl = _dcp_impl(sliding_window=None, dcp_size=2)
    impl.pcp_enabled = True
    impl.num_heads = 12
    impl.num_kv_heads = 2
    impl.head_size = 128
    impl.scale = 0.125
    impl._dcp_fast_merge_enabled = True
    prefill = SimpleNamespace(
        actual_seq_lengths_q=[4],
        pcp_current_kv_indices=torch.tensor([0, 2, 1, 3], dtype=torch.int64),
        pcp_actual_seq_lengths_kv=[4],
        chunked_context=None,
        block_tables=None,
    )
    metadata = SimpleNamespace(
        prefill=prefill,
        num_decode_tokens=0,
        num_actual_tokens=4,
        causal=True,
        attn_mask=None,
    )
    query = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    key = torch.randn(6, 2, 128, dtype=torch.bfloat16)
    value = torch.randn(6, 2, 128, dtype=torch.bfloat16)
    return impl, metadata, query, key, value, prefill, fia_kwargs, fia_calls


def test_forward_prefill_current_kv_uses_cached_gather(monkeypatch):
    impl, metadata, query, key, value, prefill, fia_kwargs, fia_calls = _prefill_context(monkeypatch)
    monkeypatch.setattr(dcp_attention, "_PREFILL_KV_GATHER_ENABLED", True)
    monkeypatch.setattr(dcp_attention.PrefillKVGather, "is_eligible", staticmethod(lambda *args: True))
    k_out = torch.randn(4, 2, 128, dtype=torch.bfloat16)
    v_out = torch.randn(4, 2, 128, dtype=torch.bfloat16)
    gather = _FakePrefillGather((k_out, v_out))
    impl._get_prefill_kv_gather = lambda: gather

    out, lse = impl._forward_prefill_current_kv(query, key, value, metadata)
    assert gather.calls == [(key, value, prefill.pcp_current_kv_indices)]
    assert fia_calls == ["record", "fia"]
    assert fia_kwargs[0]["key"] is k_out and fia_kwargs[0]["value"] is v_out
    assert fia_kwargs[0]["actual_seq_lengths"] == [4]
    assert fia_kwargs[0]["actual_seq_lengths_kv"] == [4]
    assert out.shape == (4, 12, 128) and lse.shape == (4, 12, 1)


def test_forward_prefill_current_kv_falls_back_to_index_select(monkeypatch):
    impl, metadata, query, key, value, prefill, fia_kwargs, fia_calls = _prefill_context(monkeypatch)
    monkeypatch.setattr(dcp_attention, "_PREFILL_KV_GATHER_ENABLED", True)
    monkeypatch.setattr(dcp_attention.PrefillKVGather, "is_eligible", staticmethod(lambda *args: True))
    gather = _FakePrefillGather(None)
    impl._get_prefill_kv_gather = lambda: gather
    out, lse = impl._forward_prefill_current_kv(query, key, value, metadata)
    assert len(gather.calls) == 1
    expected_k = torch.index_select(key, 0, prefill.pcp_current_kv_indices)
    expected_v = torch.index_select(value, 0, prefill.pcp_current_kv_indices)
    assert torch.equal(fia_kwargs[0]["key"], expected_k)
    assert torch.equal(fia_kwargs[0]["value"], expected_v)
    assert fia_calls == ["record", "fia"]
    assert out.shape == (4, 12, 128)


def test_forward_prefill_current_kv_skips_gather_when_fast_disabled(monkeypatch):
    impl, metadata, query, key, value, prefill, fia_kwargs, fia_calls = _prefill_context(monkeypatch)
    impl._dcp_fast_merge_enabled = False
    gather = _FakePrefillGather((torch.zeros(4, 2, 128, dtype=torch.bfloat16),) * 2)
    impl._get_prefill_kv_gather = Mock(side_effect=AssertionError("gather must not be created"))
    impl._forward_prefill_current_kv(query, key, value, metadata)
    impl._get_prefill_kv_gather.assert_not_called()
    assert torch.equal(fia_kwargs[0]["key"], torch.index_select(key, 0, prefill.pcp_current_kv_indices))
    # The legacy path bypasses the per-step prefill metadata cache entirely.
    assert getattr(metadata, "_dcp_prefill_fia_cache", None) is None


def test_apply_prefill_sink_prefers_cached_launcher(monkeypatch):
    impl = _dcp_impl()
    impl._dcp_fast_merge_enabled = True
    query = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    out = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    lse = torch.randn(4, 12, 1, dtype=torch.float32)
    impl._try_fast_sink = lambda q, o, l, n: True
    impl._apply_sink_key = Mock(side_effect=AssertionError("legacy sink must not run"))
    impl._apply_prefill_sink(query, out, lse)
    impl._apply_sink_key.assert_not_called()

    # Launcher declines: legacy sink handles the layout.
    impl._try_fast_sink = lambda q, o, l, n: False
    impl._apply_sink_key = Mock()
    impl._apply_prefill_sink(query, out, lse)
    impl._apply_sink_key.assert_called_once_with(query, out, lse, 4)

    # Fast merge disabled: fast sink is not attempted.
    impl._dcp_fast_merge_enabled = False
    impl._apply_sink_key.reset_mock()
    impl._try_fast_sink = Mock(side_effect=AssertionError("fast sink must not run when disabled"))
    impl._apply_prefill_sink(query, out, lse)
    impl._apply_sink_key.assert_called_once_with(query, out, lse, 4)


# ---------------------------------------------------------------------------
# Mixed decode+prefill overlap eligibility / ordering
# ---------------------------------------------------------------------------


def _mixed_metadata(*, decode_q=(1,), chunked_context=None, causal=True, num_decodes=1, num_prefills=1):
    prefill = SimpleNamespace(
        actual_seq_lengths_q=[4],
        pcp_current_kv_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        pcp_actual_seq_lengths_kv=[4],
        chunked_context=chunked_context,
        block_tables=None,
    )
    decode = SimpleNamespace(actual_seq_lengths_q=list(decode_q), block_tables=None)
    return AscendAttentionDCPMetadata(
        num_decodes=num_decodes,
        num_prefills=num_prefills,
        num_decode_tokens=int(decode_q[-1]),
        num_actual_tokens=5,
        prefill=prefill,
        decode=decode,
        causal=causal,
        attn_mask=None,
    )


def _overlap_impl():
    impl = _dcp_impl(sliding_window=None, dcp_size=2)
    impl.pcp_group = SimpleNamespace(world_size=2, unique_name="pcp", device_group=object())
    impl.tp_group = SimpleNamespace(world_size=4, unique_name="tp")
    impl.dcp_group = SimpleNamespace(world_size=2, unique_name="dcp")
    impl._dcp_fast_merge_enabled = True
    impl._dcp_merge_groups_result = (1, "tp", "pcp")
    impl.key_cache = torch.zeros(2, 128, 8, 64)
    impl.value_cache = torch.zeros(2, 128, 8, 64)
    impl.num_heads = 12
    impl.num_kv_heads = 2
    impl.head_size = 128
    impl.scale = 0.125
    impl.sliding_window = None
    impl.vllm_config = SimpleNamespace(speculative_config=None)
    return impl


def _patch_overlap_env(monkeypatch, *, capturing=False, compiling=False):
    monkeypatch.setattr(dcp_attention, "is_torch_compiling", lambda: compiling)
    monkeypatch.setattr(
        dcp_attention,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=capturing, is_draft_model=False, is_draft_model_prefill=False),
    )


def test_overlap_eligibility_baseline_and_rejections(monkeypatch):
    _patch_overlap_env(monkeypatch)
    impl = _overlap_impl()
    query = torch.randn(5, 12, 128, dtype=torch.bfloat16)
    metadata = _mixed_metadata()
    assert impl._should_overlap_mixed_batch(metadata, query) is True

    # Env switch off.
    impl._dcp_fast_merge_enabled = False
    assert impl._should_overlap_mixed_batch(metadata, query) is False
    impl._dcp_fast_merge_enabled = True

    # Capturing and compile.
    _patch_overlap_env(monkeypatch, capturing=True)
    assert impl._should_overlap_mixed_batch(metadata, query) is False
    _patch_overlap_env(monkeypatch, compiling=True)
    assert impl._should_overlap_mixed_batch(metadata, query) is False
    _patch_overlap_env(monkeypatch)

    # Chunked prefill history.
    assert impl._should_overlap_mixed_batch(_mixed_metadata(chunked_context=object()), query) is False

    # Split decode / MTP policy (multi-token query per request).
    assert impl._should_overlap_mixed_batch(_mixed_metadata(decode_q=(2,)), query) is False

    # Speculative config triggers the split policy.
    impl.vllm_config = SimpleNamespace(speculative_config=object())
    assert impl._should_overlap_mixed_batch(metadata, query) is False
    impl.vllm_config = SimpleNamespace(speculative_config=None)

    # Topology: dcp_size must equal PCP world size; scatter must stay 1.
    impl.dcp_size = 1
    assert impl._should_overlap_mixed_batch(metadata, query) is False
    impl.dcp_size = 2
    impl._dcp_merge_groups_result = (2, "tp", "pcp")
    assert impl._should_overlap_mixed_batch(metadata, query) is False
    impl._dcp_merge_groups_result = (1, "tp", None)
    assert impl._should_overlap_mixed_batch(metadata, query) is False
    impl._dcp_merge_groups_result = (1, "tp", "pcp")

    # Missing metadata parts.
    assert impl._should_overlap_mixed_batch(_mixed_metadata(num_prefills=0), query) is False
    assert impl._should_overlap_mixed_batch(_mixed_metadata(num_decodes=0), query) is False

    # Shape / dtype gates.
    assert impl._should_overlap_mixed_batch(metadata, query.float()) is False
    assert impl._should_overlap_mixed_batch(metadata, torch.randn(5, 10, 128, dtype=torch.bfloat16)) is False
    assert impl._should_overlap_mixed_batch(metadata, torch.randn(5, 12, 64, dtype=torch.bfloat16)) is False
    assert impl._should_overlap_mixed_batch(metadata, torch.randn(5, 12, 256, dtype=torch.bfloat16)[..., ::2]) is False
    long_query = torch.randn(20, 12, 128, dtype=torch.bfloat16)
    assert impl._should_overlap_mixed_batch(_mixed_metadata(decode_q=tuple(range(1, 18))), long_query) is False


def test_overlap_rejected_when_key_cache_missing(monkeypatch):
    _patch_overlap_env(monkeypatch)
    impl = _overlap_impl()
    impl.key_cache = None
    query = torch.randn(5, 12, 128, dtype=torch.bfloat16)
    assert impl._should_overlap_mixed_batch(_mixed_metadata(), query) is False


def test_forward_impl_serial_when_overlap_ineligible(monkeypatch):
    _patch_overlap_env(monkeypatch)
    impl = _overlap_impl()
    impl._dcp_fast_merge_enabled = False
    query = torch.randn(5, 12, 128, dtype=torch.bfloat16)
    metadata = _mixed_metadata()
    calls = []
    impl._forward_decode_dcp = lambda *a, **k: calls.append("decode") or torch.zeros(1, 12, 128, dtype=torch.bfloat16)
    def _fail_overlap(*a, **k):
        raise AssertionError("overlap must not run when ineligible")
    impl._forward_mixed_overlap = _fail_overlap
    impl._forward_prefill_current_kv = lambda *a, **k: calls.append("prefill") or (
        torch.zeros(4, 12, 128, dtype=torch.bfloat16),
        torch.zeros(4, 12, 1, dtype=torch.float32),
    )
    impl._apply_prefill_sink = lambda *a, **k: calls.append("sink")
    output = torch.zeros(5, 12, 128, dtype=torch.bfloat16)
    key = torch.zeros(5, 2, 128, dtype=torch.bfloat16)
    value = torch.zeros(5, 2, 128, dtype=torch.bfloat16)
    impl.forward_impl(query, key, value, (), metadata, output)
    assert calls == ["decode", "prefill", "sink"]


def test_forward_mixed_overlap_ordering_and_streams(monkeypatch):
    _patch_overlap_env(monkeypatch)
    impl = _overlap_impl()
    impl._sink_key = torch.randn(2, 128, dtype=torch.float32)
    log = []
    current = {"stream": "main"}
    prefill_streams = []
    decode_streams = []
    record_stream_calls = []

    class _FakeEvent:
        def __init__(self, name):
            self.name = name

    class _FakeStream:
        def __init__(self, name):
            self.name = name

        def record_event(self):
            ev = _FakeEvent(f"{self.name}_event_{len(log)}")
            log.append((f"{self.name}.record_event", ev.name))
            return ev

        def wait_event(self, event):
            log.append((f"{self.name}.wait_event", event.name))

    main_stream = _FakeStream("main")
    side_stream = _FakeStream("side")
    event_holder = {}

    class _SideStreamCtx:
        def __enter__(self):
            event_holder["entered"] = True
            current["stream"] = "side"
            log.append(("enter_side_stream",))
            return side_stream

        def __exit__(self, *args):
            current["stream"] = "main"
            log.append(("exit_side_stream",))
            return False

    def fake_stream(stream):
        assert stream is side_stream
        return _SideStreamCtx()

    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: main_stream), raising=False)
    monkeypatch.setattr(dcp_attention, "torch_npu", SimpleNamespace(npu=SimpleNamespace(stream=fake_stream)))
    monkeypatch.setattr(dcp_attention, "cp_decode_comm_stream", lambda: side_stream)

    impl._record_stream = lambda tensor, stream: record_stream_calls.append((tensor, stream.name))
    impl._dcp_all_gather_fragments = lambda q, dim: (q,)
    impl._maybe_clear_prefill_fia_out_cache = lambda metadata: log.append(("maybe_clear_cache",))

    current_out = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    current_lse = torch.randn(4, 12, 1, dtype=torch.float32)

    def fake_prefill(query, key, value, metadata, out=None):
        assert out is None
        prefill_streams.append(current["stream"])
        log.append(("prefill_fia", current["stream"]))
        return current_out, current_lse

    impl._forward_prefill_current_kv = fake_prefill

    def fake_prefill_sink(query, out, lse, attn_metadata=None):
        log.append(("prefill_sink", current["stream"]))
        assert out is current_out

    impl._apply_prefill_sink = fake_prefill_sink
    merged = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    merged_lse = torch.randn(1, 12, 1, dtype=torch.float32)

    def fake_run_dcp(query, key, value, metadata, kind, num_heads):
        decode_streams.append(current["stream"])
        log.append(("decode_fia", current["stream"], kind.value))
        return merged, merged_lse

    impl._run_dcp_attention = fake_run_dcp
    impl._try_fast_sink = Mock(side_effect=AssertionError("sink is fused in this case"))

    class _FakeOverlapHelper:
        def __init__(self):
            self.prepare_calls = []
            self.launch_calls = []
            self.finish_calls = []

        def prepare(self, attn_output, softmax_lse, sink):
            log.append(("prepare", current["stream"], sink is not None))
            self.prepare_calls.append((attn_output, softmax_lse, sink))
            return "ws"

        def launch_all_gather_workspace(self, ws):
            log.append(("launch_all_gather", current["stream"], ws))
            self.launch_calls.append(ws)
            return "work"

        def finish_workspace(self, ws, sink=None, out=None):
            log.append(("finish_workspace", current["stream"], out))
            self.finish_calls.append((ws, sink, out))
            return merged, merged_lse, True

    helper = _FakeOverlapHelper()
    impl._get_fast_decode_merge = lambda scatter_size, pcp_group: helper

    class _FakeOutput:
        def __init__(self):
            self.writes = []

        def __setitem__(self, key, value):
            self.writes.append((key.start, key.stop, value))
            log.append(("output_write", key.start, key.stop))

    output = _FakeOutput()
    metadata = _mixed_metadata()
    metadata.attn_mask = torch.zeros(1, 1, dtype=torch.bool)
    query = torch.randn(5, 12, 128, dtype=torch.bfloat16)
    key = torch.randn(5, 2, 128, dtype=torch.bfloat16)
    value = torch.randn(5, 2, 128, dtype=torch.bfloat16)

    result = impl.forward_impl(query, key, value, (), metadata, output)
    assert result is output

    names = [entry[0] for entry in log]
    assert names[0] == "maybe_clear_cache"
    assert names.index("main.record_event") < names.index("decode_fia")
    assert names.index("decode_fia") < names.index("prepare") < names.index("launch_all_gather")
    assert names.index("launch_all_gather") < names.index("enter_side_stream")
    assert names.index("enter_side_stream") < names.index("side.wait_event")
    assert names.index("side.wait_event") < names.index("prefill_fia")
    assert names.index("prefill_fia") < names.index("prefill_sink") < names.index("side.record_event")
    assert names.index("side.record_event") < names.index("exit_side_stream")
    assert names.index("exit_side_stream") < names.index("finish_workspace")
    decode_write = next(i for i, entry in enumerate(log) if entry == ("output_write", None, 1))
    prefill_write = next(i for i, entry in enumerate(log) if entry == ("output_write", 1, 5))
    main_wait = names.index("main.wait_event")
    assert names.index("finish_workspace") < decode_write < main_wait < prefill_write

    # Event dependency: side waits the main boundary event recorded before the
    # decode chain, and main waits the side completion event before writes.
    main_record = [e for e in log if e[0] == "main.record_event"]
    side_wait = [e for e in log if e[0] == "side.wait_event"]
    assert side_wait[0][1] == main_record[0][1]
    side_record = [e for e in log if e[0] == "side.record_event"]
    main_wait_events = [e for e in log if e[0] == "main.wait_event"]
    assert main_wait_events[0][1] == side_record[0][1]

    # Work placement: decode chain (FIA/pack/all-gather/combine) on main,
    # prefill current-KV + sink on the side stream; finish is deferred until
    # after the side stream has been queued.
    assert prefill_streams == ["side"]
    assert decode_streams == ["main"]
    assert names.count("launch_all_gather") == 1
    assert helper.finish_calls[0][2] is None

    # Output writes follow serial decode-then-prefill order and slices.
    writes = [e for e in log if e[0] == "output_write"]
    assert [(w[1], w[2]) for w in writes] == [(None, 1), (1, 5)]
    assert output.writes[0][2] is merged and output.writes[1][2] is current_out

    # Side-stream inputs (including pcp gather indices) and side-created
    # prefill outputs consumed on main are recorded.
    recorded_side = {id(t) for t, s in record_stream_calls if s == "side"}
    recorded_main = {id(t) for t, s in record_stream_calls if s == "main"}
    for tensor in (query, key, value, metadata.attn_mask, metadata.prefill.pcp_current_kv_indices):
        assert id(tensor) in recorded_side
    assert id(current_out) in recorded_main and id(current_lse) in recorded_main

    # The sink bundle carries the decode query, sink key, scale and kv heads.
    _, _, sink_bundle = helper.prepare_calls[0]
    assert sink_bundle is not None
    assert sink_bundle[1] is impl._sink_key
    assert sink_bundle[2] == impl.scale
    assert sink_bundle[3] == impl.num_kv_heads


def test_forward_mixed_overlap_non_fused_sink_and_legacy_merge_fallback(monkeypatch):
    _patch_overlap_env(monkeypatch)
    impl = _overlap_impl()
    log = []
    current = {"stream": "main"}

    class _FakeStream:
        def __init__(self, name):
            self.name = name

        def record_event(self):
            return object()

        def wait_event(self, event):
            pass

    main_stream = _FakeStream("main")
    side_stream = _FakeStream("side")

    class _Ctx:
        def __enter__(self):
            current["stream"] = "side"
            return side_stream

        def __exit__(self, *args):
            current["stream"] = "main"
            return False

    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: main_stream), raising=False)
    monkeypatch.setattr(
        dcp_attention,
        "torch_npu",
        SimpleNamespace(npu=SimpleNamespace(stream=lambda s: _Ctx())),
    )
    monkeypatch.setattr(dcp_attention, "cp_decode_comm_stream", lambda: side_stream)
    impl._record_stream = lambda tensor, stream: None
    impl._dcp_all_gather_fragments = lambda q, dim: (q,)
    impl._maybe_clear_prefill_fia_out_cache = lambda metadata: None
    impl._forward_prefill_current_kv = lambda *a, **k: (
        log.append(("prefill", current["stream"]))
        or (
            torch.zeros(4, 12, 128, dtype=torch.bfloat16),
            torch.zeros(4, 12, 1, dtype=torch.float32),
        )
    )
    impl._apply_prefill_sink = lambda *a, **k: log.append(("prefill_sink", current["stream"]))
    decode_out = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    decode_lse = torch.randn(1, 12, 1, dtype=torch.float32)
    impl._run_dcp_attention = lambda *a, **k: (decode_out, decode_lse)

    # Case 1: helper declines (ws=None) -> prefill still runs on the side
    # stream, legacy merge + sink fallback run on main (no asymmetric second
    # collective was started: launch_all_gather is never called).
    legacy_merged = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    legacy_lse = torch.randn(1, 12, 1, dtype=torch.float32)

    class _DeclineHelper:
        def prepare(self, *args):
            log.append("prepare_none")
            return None

        def launch_all_gather_workspace(self, ws):
            raise AssertionError("declined prepare must not start a collective")

    impl._get_fast_decode_merge = lambda scatter_size, pcp_group: _DeclineHelper()
    impl._merge_dcp_output_and_lse = lambda out, lse: log.append("legacy_merge") or (legacy_merged, legacy_lse)
    impl._try_fast_sink = lambda q, out, lse, n: log.append(("fast_sink", current["stream"])) or False
    impl._apply_sink_key = lambda q, out, lse, n: log.append(("legacy_sink", current["stream"]))

    query = torch.randn(5, 12, 128, dtype=torch.bfloat16)
    key = torch.randn(5, 2, 128, dtype=torch.bfloat16)
    value = torch.randn(5, 2, 128, dtype=torch.bfloat16)
    output = torch.zeros(5, 12, 128, dtype=torch.bfloat16)
    impl.forward_impl(query, key, value, (), _mixed_metadata(), output)
    assert log == [
        "prepare_none",
        ("prefill", "side"),
        ("prefill_sink", "side"),
        "legacy_merge",
        ("fast_sink", "main"),
        ("legacy_sink", "main"),
    ]
    assert torch.equal(output[:1], legacy_merged)

    # Case 2: helper fuses without sink; decoded output is copied to the slice.
    log.clear()
    fused_out = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    fused_lse = torch.randn(1, 12, 1, dtype=torch.float32)

    class _FuseHelper:
        def prepare(self, *args):
            return "ws"

        def launch_all_gather_workspace(self, ws):
            return "work"

        def finish_workspace(self, ws, sink=None, out=None):
            return fused_out, fused_lse, True

    impl._get_fast_decode_merge = lambda scatter_size, pcp_group: _FuseHelper()
    impl._try_fast_sink = Mock(side_effect=AssertionError("fused sink must skip separate sink"))
    impl._apply_sink_key = Mock(side_effect=AssertionError("fused sink must skip legacy sink"))
    output2 = torch.zeros(5, 12, 128, dtype=torch.bfloat16)
    impl.forward_impl(query, key, value, (), _mixed_metadata(), output2)
    assert log == [("prefill", "side"), ("prefill_sink", "side")]
    assert torch.equal(output2[:1], fused_out)


# ---------------------------------------------------------------------------
# Eager prefill FIA .out direct output and cache bounds
# ---------------------------------------------------------------------------


class _FakeFiaOp:
    def __init__(self, out_fn, call_fn=None):
        self.out = out_fn
        self._call_fn = call_fn
        self.calls = []

    def __call__(self, query, key, value, **kwargs):
        self.calls.append((query, key, value, kwargs))
        return self._call_fn(query, key, value, **kwargs)


def _prefill_fia_out_setup(monkeypatch, *, raise_in_out=False):
    impl, metadata, query, key, value, prefill, _, _ = _prefill_context(monkeypatch)
    impl._get_prefill_kv_gather = lambda: _FakePrefillGather(
        (
            torch.randn(4, 2, 128, dtype=torch.bfloat16),
            torch.randn(4, 2, 128, dtype=torch.bfloat16),
        )
    )
    cache = dcp_attention._PrefillFiaOutCache()
    monkeypatch.setattr(dcp_attention, "_PREFILL_FIA_OUT_CACHE", cache)
    monkeypatch.setattr(dcp_attention, "is_950", lambda: True)
    monkeypatch.setattr(dcp_attention, "_current_raw_stream", lambda device: 5151)
    expected_out = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    expected_lse = torch.randn(4, 12, 1, dtype=torch.float32)
    create_calls = []
    out_calls = []

    def max_ws(q, k, v, **kwargs):
        create_calls.append((q, k, v, kwargs))
        return torch.empty(64, dtype=torch.uint8)

    def fia_out(q, k, v, **kwargs):
        out_calls.append((q, k, v, kwargs))
        if raise_in_out:
            raise RuntimeError("workspace rejected")
        kwargs["out"][0].copy_(expected_out)
        kwargs["out"][1].copy_(expected_lse)
        return tuple(kwargs["out"])

    def non_out(q, k, v, **kwargs):
        return expected_out.clone(), expected_lse.clone()

    fia_op = _FakeFiaOp(fia_out, call_fn=non_out)
    monkeypatch.setattr(
        dcp_attention,
        "torch_npu",
        SimpleNamespace(
            npu_fused_infer_attention_score=fia_op,
            _npu_fused_infer_attention_score_get_max_workspace=max_ws,
        ),
    )
    return impl, metadata, query, key, value, fia_op, cache, expected_out, expected_lse, create_calls, out_calls


def test_forward_prefill_current_kv_fia_out_writes_direct_and_reuses_buffers(monkeypatch):
    (
        impl,
        metadata,
        query,
        key,
        value,
        fia_op,
        cache,
        expected_out,
        expected_lse,
        create_calls,
        out_calls,
    ) = _prefill_fia_out_setup(monkeypatch)
    dest = torch.empty(4, 12, 128, dtype=torch.bfloat16)
    out, lse = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest)
    assert out is dest
    assert torch.equal(out, expected_out)
    assert torch.equal(lse, expected_lse)
    assert len(out_calls) == 1 and len(fia_op.calls) == 0
    assert len(create_calls) == 1
    call_q, call_k, call_v, kwargs = out_calls[0]
    assert call_q is not dest or call_q.shape == dest.shape
    assert kwargs["out"][0] is dest
    assert kwargs["out"][1] is lse
    assert kwargs["workspace"].numel() == 64
    assert "actual_seq_lengths" in kwargs and "actual_seq_lengths_kv" in kwargs
    assert len(cache._workspaces) == 1 and len(cache._lse) == 1

    # Second layer reuses both the max workspace and the LSE buffer.
    dest2 = torch.empty(4, 12, 128, dtype=torch.bfloat16)
    out2, lse2 = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest2)
    assert out2 is dest2
    assert lse2 is lse
    assert len(create_calls) == 1
    assert len(out_calls) == 2
    assert torch.equal(out2, expected_out) and torch.equal(lse2, expected_lse)


def test_forward_prefill_current_kv_fia_out_failure_falls_back(monkeypatch):
    (
        impl,
        metadata,
        query,
        key,
        value,
        fia_op,
        cache,
        expected_out,
        expected_lse,
        create_calls,
        out_calls,
    ) = _prefill_fia_out_setup(monkeypatch, raise_in_out=True)
    dest = torch.empty(4, 12, 128, dtype=torch.bfloat16)
    dest_before = dest.clone()
    out, lse = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest)
    assert out is not dest
    assert len(out_calls) == 1
    assert len(fia_op.calls) == 1
    assert torch.equal(out, expected_out) and torch.equal(lse, expected_lse)
    assert torch.equal(dest, dest_before)
    # A failing workspace is dropped from the cache so it can be retried/resized.
    assert len(cache._workspaces) == 0
    # Next call re-creates the workspace and falls back again.
    out2, _ = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest)
    assert out2 is not dest and len(create_calls) == 2


def test_forward_prefill_current_kv_fia_out_ineligible_dest_uses_non_out(monkeypatch):
    (
        impl,
        metadata,
        query,
        key,
        value,
        fia_op,
        cache,
        expected_out,
        expected_lse,
        create_calls,
        out_calls,
    ) = _prefill_fia_out_setup(monkeypatch)
    bad_dests = [
        torch.empty(4, 12, 128, dtype=torch.float32),  # dtype
        torch.empty(4, 12, 256, dtype=torch.bfloat16)[..., ::2],  # non-contiguous
        torch.empty(3, 12, 128, dtype=torch.bfloat16),  # shape
    ]
    for dest in bad_dests:
        out, lse = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest)
        assert out is not dest
        assert torch.equal(out, expected_out)
    assert out_calls == []
    assert create_calls == []
    assert len(fia_op.calls) == len(bad_dests)

    # Non-A5 (cached flag) and fast-merge-disabled also skip .out.
    out_calls.clear()
    impl._dcp_prefill_fia_out_enabled = False
    dest = torch.empty(4, 12, 128, dtype=torch.bfloat16)
    impl._forward_prefill_current_kv(query, key, value, metadata, out=dest)
    assert out_calls == []
    impl._dcp_prefill_fia_out_enabled = True
    impl._dcp_fast_merge_enabled = False
    impl._forward_prefill_current_kv(query, key, value, metadata, out=dest)
    assert out_calls == []


def test_prefill_fia_out_cache_workspace_and_lse_bounds(monkeypatch):
    monkeypatch.setattr(dcp_attention, "_MAX_PREFILL_FIA_OUT_WORKSPACE_BYTES", 100)
    cache = dcp_attention._PrefillFiaOutCache()
    assert cache.workspace(("a",), lambda: torch.empty(101, dtype=torch.uint8)) is None
    ws_a = cache.workspace(("a",), lambda: torch.empty(60, dtype=torch.uint8))
    assert ws_a is not None and cache._workspace_bytes == 60
    # Subsequent calls return the same tensor without calling create.
    create = Mock(side_effect=AssertionError("must not recreate"))
    assert cache.workspace(("a",), create) is ws_a
    assert cache.workspace(("b",), lambda: torch.empty(60, dtype=torch.uint8)) is None
    cache.drop_workspace(("a",))
    assert cache._workspace_bytes == 0
    ws_b = cache.workspace(("b",), lambda: torch.empty(60, dtype=torch.uint8))
    assert ws_b is not None and cache._workspace_bytes == 60

    monkeypatch.setattr(dcp_attention, "_MAX_PREFILL_FIA_OUT_LSE_BYTES", 100)
    cache = dcp_attention._PrefillFiaOutCache()
    lse_a = cache.lse_buffer(("a",), (1, 12, 1), torch.device("cpu"))  # 48 bytes
    assert lse_a is not None and cache._lse_bytes == 48
    assert cache.lse_buffer(("a",), (1, 12, 1), torch.device("cpu")) is lse_a
    lse_b = cache.lse_buffer(("b",), (1, 12, 1), torch.device("cpu"))
    assert lse_b is not None and cache._lse_bytes == 96
    # A third 48-byte buffer exceeds the cap: the cache is cleared first.
    lse_c = cache.lse_buffer(("c",), (1, 12, 1), torch.device("cpu"))
    assert lse_c is not None
    assert list(cache._lse) == [("c",)]
    assert cache._lse_bytes == 48
    # A single buffer above the cap is refused.
    assert cache.lse_buffer(("big",), (1, 64, 1), torch.device("cpu")) is None


def test_forward_impl_prefill_direct_out_skips_copy_otherwise_copies(monkeypatch):
    _patch_overlap_env(monkeypatch)
    impl = _overlap_impl()
    impl._dcp_fast_merge_enabled = True
    impl.sliding_window = None
    impl._apply_prefill_sink = Mock()
    metadata = AscendAttentionDCPMetadata(
        num_decodes=0,
        num_prefills=1,
        num_decode_tokens=0,
        num_actual_tokens=4,
        prefill=SimpleNamespace(
            actual_seq_lengths_q=[4],
            chunked_context=None,
            pcp_current_kv_indices=None,
            pcp_actual_seq_lengths_kv=None,
            block_tables=None,
        ),
        causal=True,
        attn_mask=None,
    )
    query = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    key = torch.randn(6, 2, 128, dtype=torch.bfloat16)
    value = torch.randn(6, 2, 128, dtype=torch.bfloat16)
    expected = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    lse = torch.randn(4, 12, 1, dtype=torch.float32)
    seen_out = {}

    def fake_prefill(query_arg, key_arg, value_arg, attn_metadata, out=None):
        seen_out["out"] = out
        if out is not None:
            out.copy_(expected)
            return out, lse
        return expected.clone(), lse

    impl._forward_prefill_current_kv = fake_prefill
    output = torch.zeros(4, 12, 128, dtype=torch.bfloat16)
    result = impl.forward_impl(query, key, value, (), metadata, output)
    assert result is output
    assert seen_out["out"] is not None
    assert seen_out["out"].data_ptr() == output.data_ptr()
    assert torch.equal(output, expected)
    impl._apply_prefill_sink.assert_called_once()

    # Fallback tensor (separate from out) is copied into the output slice.
    output2 = torch.zeros(4, 12, 128, dtype=torch.bfloat16)
    impl._forward_prefill_current_kv = lambda q, k, v, m, out=None: (expected.clone(), lse)
    impl._apply_prefill_sink = Mock()
    result2 = impl.forward_impl(query, key, value, (), metadata, output2)
    assert result2 is output2 and torch.equal(output2, expected)


def test_run_dcp_attention_fast_disabled_uses_provider(monkeypatch):
    impl = _fia_impl()
    impl._dcp_fast_merge_enabled = False
    impl._graph_metadata_layer_name = lambda: None
    metadata = _fia_metadata()
    resolved = []

    class _FakeProvider:
        def __init__(self, layer_name, dcp_rank, attention_kind):
            self.metadata_layer_name = layer_name
            self.layer_name = (layer_name, attention_kind)

        def resolve(self, attn_metadata):
            resolved.append(attn_metadata)
            return {
                "actual_seq_lengths": [1],
                "actual_seq_lengths_kv": [5],
                "block_table": metadata.decode.block_tables,
            }

    class _FakeOp:
        def __call__(self, query, key, value, **kwargs):
            return torch.zeros_like(query), torch.zeros((query.shape[0], 12, 1), dtype=torch.float32)

    monkeypatch.setattr(dcp_attention, "DCPFIAParamProvider", _FakeProvider)
    monkeypatch.setattr(dcp_attention, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score=_FakeOp()))
    monkeypatch.setattr(dcp_attention, "_EXTRA_CTX", SimpleNamespace(capturing=False))
    impl._eager_dcp_fia_kwargs = Mock(side_effect=AssertionError("eager cache disabled with env=0"))

    query = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    key = torch.randn(2, 128, 8, 64, dtype=torch.bfloat16)
    value = torch.randn(2, 128, 8, 64, dtype=torch.bfloat16)
    output, lse = impl._run_dcp_attention(query, key, value, metadata, dcp_attention.CPKVScope.FULL, 12)
    assert output.shape == (1, 12, 128) and lse.shape == (1, 12, 1)
    assert resolved == [{None: metadata}]


# ---------------------------------------------------------------------------
# Round-2: prefill .out token/memory guards, metadata cache and overlap
# ---------------------------------------------------------------------------


def test_prefill_fia_out_cache_clear_and_stats(monkeypatch):
    monkeypatch.setattr(dcp_attention, "_MAX_PREFILL_FIA_OUT_WORKSPACE_BYTES", 100)
    monkeypatch.setattr(dcp_attention, "_MAX_PREFILL_FIA_OUT_LSE_BYTES", 100)
    cache = dcp_attention._PrefillFiaOutCache()
    assert cache.stats() == {
        "workspaces": 0,
        "workspace_bytes": 0,
        "lse": 0,
        "lse_bytes": 0,
        "total_bytes": 0,
    }
    assert cache.clear() == 0
    ws = cache.workspace(("a",), lambda: torch.empty(60, dtype=torch.uint8))
    lse = cache.lse_buffer(("b",), (1, 12, 1), torch.device("cpu"))
    assert ws is not None and lse is not None
    assert cache.has_workspace(("a",)) and not cache.has_workspace(("z",))
    stats = cache.stats()
    assert stats["workspaces"] == 1 and stats["workspace_bytes"] == 60
    assert stats["lse"] == 1 and stats["lse_bytes"] == 48
    assert stats["total_bytes"] == 108 and cache.total_bytes() == 108
    assert cache.clear() == 108
    assert cache.stats()["total_bytes"] == 0 and cache.total_bytes() == 0


def test_prefill_fia_out_token_guard_skips_and_clears_cache(monkeypatch, caplog):
    (
        impl,
        metadata,
        query,
        key,
        value,
        fia_op,
        cache,
        expected_out,
        expected_lse,
        create_calls,
        out_calls,
    ) = _prefill_fia_out_setup(monkeypatch)
    assert dcp_attention._MAX_PREFILL_FIA_OUT_TOKENS == 4096
    dest = torch.empty(4, 12, 128, dtype=torch.bfloat16)
    out, _ = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest)
    assert out is dest
    assert cache.stats()["workspaces"] == 1 and cache.total_bytes() > 0

    # Lower the guard so the 4-row local query counts as a large prefill.
    monkeypatch.setattr(dcp_attention, "_MAX_PREFILL_FIA_OUT_TOKENS", 2)
    with caplog.at_level("INFO", logger=dcp_attention.logger.name):
        dest2 = torch.empty(4, 12, 128, dtype=torch.bfloat16)
        out2, lse2 = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest2)
    assert out2 is not dest2
    assert torch.equal(out2, expected_out) and torch.equal(lse2, expected_lse)
    assert len(out_calls) == 1
    assert len(fia_op.calls) == 1
    assert cache.total_bytes() == 0 and cache.stats()["workspaces"] == 0
    messages = [record.getMessage() for record in caplog.records]
    assert any("prefill FIA .out skipped" in message for message in messages)
    assert any("cleared prefill FIA .out cache" in message for message in messages)

    # A rebuilt per-step entry with the lower guard marks the step as too large
    # and skips .out before any workspace creation.
    metadata._dcp_prefill_fia_cache.clear()
    out3, lse3 = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest)
    assert out3 is not dest
    assert torch.equal(out3, expected_out) and torch.equal(lse3, expected_lse)
    assert cache.total_bytes() == 0
    assert len(create_calls) == 1 and len(out_calls) == 1
    assert len(fia_op.calls) == 2


def test_prefill_fia_out_low_free_memory_skips_and_clears(monkeypatch, caplog):
    (
        impl,
        metadata,
        query,
        key,
        value,
        fia_op,
        cache,
        expected_out,
        expected_lse,
        create_calls,
        out_calls,
    ) = _prefill_fia_out_setup(monkeypatch)
    assert dcp_attention._PREFILL_FIA_OUT_MIN_FREE_BYTES == 4 * 1024 * 1024 * 1024
    dest = torch.empty(4, 12, 128, dtype=torch.bfloat16)
    out, _ = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest)
    assert out is dest and len(out_calls) == 1

    # Drop the cached workspace so the next call probes free HBM on a miss.
    workspace_key = next(iter(cache._workspaces))
    cache.drop_workspace(workspace_key)
    probes = []
    monkeypatch.setattr(
        dcp_attention,
        "_npu_free_memory_bytes",
        lambda device=None: probes.append(device) or 1024,
    )
    with caplog.at_level("INFO", logger=dcp_attention.logger.name):
        dest2 = torch.empty(4, 12, 128, dtype=torch.bfloat16)
        out2, lse2 = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest2)
    assert out2 is not dest2
    assert torch.equal(out2, expected_out) and torch.equal(lse2, expected_lse)
    assert len(probes) == 1
    assert cache.total_bytes() == 0
    assert len(create_calls) == 1  # no new workspace created under low free HBM
    assert len(out_calls) == 1
    assert len(fia_op.calls) == 1
    messages = [record.getMessage() for record in caplog.records]
    assert any("prefill FIA .out skipped" in message for message in messages)
    assert any("cleared prefill FIA .out cache" in message for message in messages)


def test_prefill_fia_out_free_memory_probe_only_on_cache_miss(monkeypatch):
    (
        impl,
        metadata,
        query,
        key,
        value,
        fia_op,
        cache,
        expected_out,
        expected_lse,
        create_calls,
        out_calls,
    ) = _prefill_fia_out_setup(monkeypatch)
    probes = []
    monkeypatch.setattr(
        dcp_attention,
        "_npu_free_memory_bytes",
        lambda device=None: probes.append(device) or dcp_attention._PREFILL_FIA_OUT_MIN_FREE_BYTES,
    )
    dest = torch.empty(4, 12, 128, dtype=torch.bfloat16)
    dest2 = torch.empty(4, 12, 128, dtype=torch.bfloat16)
    out, _ = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest)
    out2, lse2 = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest2)
    assert out is dest and out2 is dest2 and lse2 is not None
    assert len(probes) == 1


def test_forward_impl_large_prefill_step_clears_prefill_fia_out_cache(monkeypatch):
    _patch_overlap_env(monkeypatch)
    impl = _overlap_impl()
    impl.sliding_window = None
    cache = dcp_attention._PrefillFiaOutCache()
    monkeypatch.setattr(dcp_attention, "_PREFILL_FIA_OUT_CACHE", cache)
    assert cache.workspace(("a",), lambda: torch.empty(64, dtype=torch.uint8)) is not None
    assert cache.total_bytes() == 64
    # 4 local prefill rows > limit 2 simulates a large (32K/needle) step.
    monkeypatch.setattr(dcp_attention, "_MAX_PREFILL_FIA_OUT_TOKENS", 2)
    metadata = AscendAttentionDCPMetadata(
        num_decodes=0,
        num_prefills=1,
        num_decode_tokens=0,
        num_actual_tokens=4,
        prefill=SimpleNamespace(
            actual_seq_lengths_q=[4],
            chunked_context=None,
            pcp_current_kv_indices=None,
            pcp_actual_seq_lengths_kv=None,
            block_tables=None,
        ),
        causal=True,
        attn_mask=None,
    )
    impl._forward_prefill_current_kv = lambda q, k, v, m, out=None: (
        torch.zeros(4, 12, 128, dtype=torch.bfloat16),
        torch.zeros(4, 12, 1, dtype=torch.float32),
    )
    impl._apply_prefill_sink = lambda *a, **k: None
    query = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    key = torch.randn(6, 2, 128, dtype=torch.bfloat16)
    value = torch.randn(6, 2, 128, dtype=torch.bfloat16)
    output = torch.zeros(4, 12, 128, dtype=torch.bfloat16)
    impl.forward_impl(query, key, value, (), metadata, output)
    assert cache.total_bytes() == 0


def test_maybe_clear_prefill_fia_out_cache_uses_local_prefill_tokens(monkeypatch):
    impl = _overlap_impl()
    cache = dcp_attention._PrefillFiaOutCache()
    monkeypatch.setattr(dcp_attention, "_PREFILL_FIA_OUT_CACHE", cache)
    monkeypatch.setattr(dcp_attention, "_MAX_PREFILL_FIA_OUT_TOKENS", 4096)
    assert cache.workspace(("a",), lambda: torch.empty(64, dtype=torch.uint8)) is not None
    # Exactly 4096 local prefill tokens keep the cache.
    small = SimpleNamespace(num_actual_tokens=4097, num_decode_tokens=1)
    impl._maybe_clear_prefill_fia_out_cache(small)
    assert cache.total_bytes() == 64
    # 4097 local prefill tokens clear it before the step.
    large = SimpleNamespace(num_actual_tokens=4098, num_decode_tokens=1)
    impl._maybe_clear_prefill_fia_out_cache(large)
    assert cache.total_bytes() == 0


def test_prefill_fia_workspace_key_covers_token_and_length_dims(monkeypatch):
    (
        impl,
        metadata,
        query,
        key,
        value,
        fia_op,
        cache,
        expected_out,
        expected_lse,
        create_calls,
        out_calls,
    ) = _prefill_fia_out_setup(monkeypatch)
    local_query = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    k = torch.randn(6, 2, 128, dtype=torch.bfloat16)
    v = torch.randn(6, 2, 128, dtype=torch.bfloat16)
    fia_kwargs = {
        "num_heads": 12,
        "num_key_value_heads": 2,
        "input_layout": "TND",
        "scale": 0.125,
        "antiquant_mode": 0,
        "antiquant_scale": None,
        "softmax_lse_flag": True,
        "actual_seq_lengths": [4],
        "actual_seq_lengths_kv": [6],
        "atten_mask": None,
        "sparse_mode": 3,
    }
    base_key = impl._prefill_fia_workspace_key(local_query, k, v, fia_kwargs, 5151)
    # Local query row count is part of the key.
    local_q2 = torch.randn(5, 12, 128, dtype=torch.bfloat16)
    assert impl._prefill_fia_workspace_key(local_q2, k, v, fia_kwargs, 5151) != base_key
    # KV row counts are part of the key.
    k2 = torch.randn(7, 2, 128, dtype=torch.bfloat16)
    v2 = torch.randn(7, 2, 128, dtype=torch.bfloat16)
    assert impl._prefill_fia_workspace_key(local_query, k2, v2, fia_kwargs, 5151) != base_key
    # Actual sequence length digests are part of the key.
    assert impl._prefill_fia_workspace_key(
        local_query, k, v, dict(fia_kwargs, actual_seq_lengths_kv=[7]), 5151
    ) != base_key
    assert impl._prefill_fia_workspace_key(
        local_query, k, v, dict(fia_kwargs, actual_seq_lengths=[4, 1]), 5151
    ) != base_key
    # Stream id and mask shape are part of the key.
    assert impl._prefill_fia_workspace_key(local_query, k, v, fia_kwargs, 9090) != base_key
    mask = torch.zeros(8, 8, dtype=torch.int8)
    assert impl._prefill_fia_workspace_key(
        local_query, k, v, dict(fia_kwargs, atten_mask=mask), 5151
    ) != base_key

    # Different KV row counts allocate distinct workspaces instead of reusing.
    dest1 = torch.empty_like(local_query)
    dest2 = torch.empty_like(local_query)
    dest3 = torch.empty_like(local_query)
    assert impl._run_prefill_fia_out(local_query, k, v, fia_kwargs, dest1) is not None
    assert impl._run_prefill_fia_out(local_query, k2, v2, fia_kwargs, dest2) is not None
    assert impl._run_prefill_fia_out(
        local_query, k, v, dict(fia_kwargs, actual_seq_lengths_kv=[7]), dest3
    ) is not None
    assert len(create_calls) == 3
    assert len(cache._workspaces) == 3
    assert len(set(cache._workspaces.keys())) == 3


def _copy_prefill_impl(impl):
    other = _dcp_impl(sliding_window=impl.sliding_window, dcp_size=impl.dcp_size)
    for name in ("pcp_enabled", "num_heads", "num_kv_heads", "head_size", "scale", "_dcp_fast_merge_enabled"):
        setattr(other, name, getattr(impl, name))
    return other


def test_prefill_fia_metadata_cache_reused_across_layers_and_invalidated(monkeypatch):
    impl, metadata, query, key, value, prefill, fia_kwargs, fia_calls = _prefill_context(monkeypatch)
    builds = []
    original_build = impl._build_prefill_fia_entry

    def counting_build(*args, **kwargs):
        builds.append(1)
        return original_build(*args, **kwargs)

    impl._build_prefill_fia_entry = counting_build
    stream = {"id": 777}
    monkeypatch.setattr(dcp_attention, "_current_raw_stream", lambda device: stream["id"])

    impl._forward_prefill_current_kv(query, key, value, metadata)
    impl._forward_prefill_current_kv(query, key, value, metadata)
    assert len(builds) == 1
    assert len(fia_calls) == 4
    cache = metadata._dcp_prefill_fia_cache
    assert len(cache) == 1
    entry = next(iter(cache.values()))
    assert entry["fia_kwargs"]["actual_seq_lengths"] == [4]
    assert entry["fia_kwargs"]["actual_seq_lengths_kv"] == [4]
    assert entry["use_fast_gather"] is False  # index_select measured 2x faster
    assert entry["tokens_exceeded"] is False

    # Another layer impl sharing the metadata object reuses the cached entry.
    impl2 = _copy_prefill_impl(impl)
    builds2 = []
    original_build2 = impl2._build_prefill_fia_entry

    def counting_build2(*args, **kwargs):
        builds2.append(1)
        return original_build2(*args, **kwargs)

    impl2._build_prefill_fia_entry = counting_build2
    impl2._forward_prefill_current_kv(query, key, value, metadata)
    assert builds2 == []

    # Stream change invalidates.
    stream["id"] = 778
    impl._forward_prefill_current_kv(query, key, value, metadata)
    assert len(builds) == 2
    # Mask change invalidates.
    metadata.attn_mask = torch.zeros(1, 1, dtype=torch.bool)
    impl._forward_prefill_current_kv(query, key, value, metadata)
    assert len(builds) == 3
    # Sequence length change invalidates.
    prefill.actual_seq_lengths_q = [5]
    prefill.pcp_actual_seq_lengths_kv = [5]
    impl._forward_prefill_current_kv(query, key, value, metadata)
    assert len(builds) == 4
    assert fia_kwargs[-1]["actual_seq_lengths"] == [5]
    # Sliding-window change invalidates and updates the FIA window kwargs.
    impl.sliding_window = 4096
    impl._forward_prefill_current_kv(query, key, value, metadata)
    assert len(builds) == 5
    assert fia_kwargs[-1]["sparse_mode"] == 4
    assert fia_kwargs[-1]["pre_tokens"] == 4095
    assert fia_kwargs[-1]["atten_mask"] is metadata.attn_mask

    # Fast merge disabled keeps the original uncached path.
    builds_before = len(builds)
    impl._dcp_fast_merge_enabled = False
    impl.sliding_window = None
    impl._forward_prefill_current_kv(query, key, value, metadata)
    assert len(builds) == builds_before
    assert len(fia_calls) == 16


def test_overlap_eligibility_cached_and_logged_once(monkeypatch, caplog):
    _patch_overlap_env(monkeypatch)
    impl = _overlap_impl()
    query = torch.randn(5, 12, 128, dtype=torch.bfloat16)
    metadata = _mixed_metadata()
    evals = []
    original_eval = impl._evaluate_overlap_mixed_batch

    def counting_eval(*args, **kwargs):
        evals.append(1)
        return original_eval(*args, **kwargs)

    impl._evaluate_overlap_mixed_batch = counting_eval
    with caplog.at_level("INFO", logger=dcp_attention.logger.name):
        assert impl._should_overlap_mixed_batch(metadata, query) is True
        assert impl._should_overlap_mixed_batch(metadata, query) is True
        assert len(evals) == 1
        active_logs = [r for r in caplog.records if "overlap active" in r.getMessage()]
        assert len(active_logs) == 1

        # A second layer impl sharing metadata hits the cached decision.
        impl2 = _overlap_impl()
        evals2 = []
        original_eval2 = impl2._evaluate_overlap_mixed_batch

        def counting_eval2(*args, **kwargs):
            evals2.append(1)
            return original_eval2(*args, **kwargs)

        impl2._evaluate_overlap_mixed_batch = counting_eval2
        assert impl2._should_overlap_mixed_batch(metadata, query) is True
        assert evals2 == []

        # A new metadata object recomputes.
        metadata2 = _mixed_metadata()
        assert impl._should_overlap_mixed_batch(metadata2, query) is True
        assert len(evals) == 2

        # Unsupported shape/dtype is rejected and logged once per impl.
        bad_query = query.float()
        assert impl._should_overlap_mixed_batch(metadata, bad_query) is False
        assert impl._should_overlap_mixed_batch(metadata, bad_query) is False
        rejected_logs = [r for r in caplog.records if "overlap unavailable" in r.getMessage()]
        assert len(rejected_logs) == 1
        assert "unsupported query dtype" in rejected_logs[0].getMessage()

        # Fast-decode shape gate uses the same cached path.
        too_long = torch.randn(20, 12, 128, dtype=torch.bfloat16)
        long_metadata = _mixed_metadata(decode_q=tuple(range(1, 18)))
        assert impl._should_overlap_mixed_batch(long_metadata, too_long) is False
        assert impl._should_overlap_mixed_batch(long_metadata, too_long) is False


def test_apply_prefill_sink_uses_cached_eligibility(monkeypatch):
    impl = _overlap_impl()
    impl._sink_key = torch.randn(2, 128, dtype=torch.float32)
    query = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    out = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    lse = torch.randn(4, 12, 1, dtype=torch.float32)
    metadata = SimpleNamespace()
    eligible_calls = []
    monkeypatch.setattr(
        dcp_attention.FastSinkApply,
        "is_eligible",
        staticmethod(lambda *a, **k: eligible_calls.append(1) or False),
    )
    impl._apply_sink_key = Mock()
    impl._try_fast_sink = Mock(side_effect=AssertionError("ineligible sink must not call fast sink"))
    impl._apply_prefill_sink(query, out, lse, metadata)
    impl._apply_prefill_sink(query, out, lse, metadata)
    assert len(eligible_calls) == 1
    assert impl._apply_sink_key.call_count == 2

    # A layout signature change invalidates the cached eligibility.
    lse2 = torch.randn(4, 12, 2, dtype=torch.float32)
    impl._apply_prefill_sink(query, out, lse2, metadata)
    assert len(eligible_calls) == 2

    # Eligible decision is cached and still routes to the fast sink each call.
    metadata2 = SimpleNamespace()
    eligible_calls.clear()
    monkeypatch.setattr(
        dcp_attention.FastSinkApply,
        "is_eligible",
        staticmethod(lambda *a, **k: eligible_calls.append(1) or True),
    )
    fast_calls = []
    impl._try_fast_sink = lambda *a: fast_calls.append(1) or True
    impl._apply_sink_key.reset_mock()
    impl._apply_prefill_sink(query, out, lse, metadata2)
    impl._apply_prefill_sink(query, out, lse, metadata2)
    assert len(eligible_calls) == 1
    assert len(fast_calls) == 2
    impl._apply_sink_key.assert_not_called()
