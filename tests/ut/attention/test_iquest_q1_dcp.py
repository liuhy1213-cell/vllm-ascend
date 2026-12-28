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


def _patch_overlap_env(
    monkeypatch,
    *,
    capturing=False,
    compiling=False,
    overlap=1,
    comm_overlap=0,
    fused=0,
    prefill_cache_fast=0,
    prefill_kv_slice=0,
):
    monkeypatch.setattr(dcp_attention.envs, "VLLM_ASCEND_DCP_MIXED_OVERLAP", overlap)
    monkeypatch.setattr(dcp_attention.envs, "VLLM_ASCEND_DCP_MIXED_COMM_OVERLAP", comm_overlap)
    monkeypatch.setattr(dcp_attention.envs, "VLLM_ASCEND_DCP_MIXED_FUSED", fused)
    monkeypatch.setattr(dcp_attention.envs, "VLLM_ASCEND_DCP_PREFILL_CACHE_FAST", prefill_cache_fast)
    monkeypatch.setattr(dcp_attention.envs, "VLLM_ASCEND_DCP_PREFILL_KV_SLICE", prefill_kv_slice)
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


def test_overlap_rejected_when_env_disabled(monkeypatch):
    _patch_overlap_env(monkeypatch, overlap=0)
    impl = _overlap_impl()
    metadata = _mixed_metadata()
    query = torch.randn(5, 12, 128, dtype=torch.bfloat16)
    assert impl._should_overlap_mixed_batch(metadata, query) is False


def test_overlap_eligibility_comm_overlap_flag(monkeypatch):
    # overlap=0, comm_overlap=1 still selects the mixed fast path.
    _patch_overlap_env(monkeypatch, overlap=0, comm_overlap=1)
    impl = _overlap_impl()
    metadata = _mixed_metadata()
    query = torch.randn(5, 12, 128, dtype=torch.bfloat16)
    assert impl._should_overlap_mixed_batch(metadata, query) is True

    # Both flags off rejects.
    _patch_overlap_env(monkeypatch, overlap=0, comm_overlap=0)
    impl2 = _overlap_impl()
    assert impl2._should_overlap_mixed_batch(metadata, query) is False


def test_forward_mixed_comm_overlap_ordering_and_streams(monkeypatch):
    _patch_overlap_env(monkeypatch, overlap=0, comm_overlap=1)
    impl = _overlap_impl()
    impl._sink_key = torch.randn(2, 128, dtype=torch.float32)
    log = []
    current = {"stream": "main"}
    prefill_streams = []
    decode_streams = []
    launch_streams = []
    finish_streams = []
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
    comm_stream = _FakeStream("comm")
    events = {"send_ready": None, "gather_done": None}

    class _CommStreamCtx:
        def __enter__(self):
            current["stream"] = "comm"
            log.append(("enter_comm_stream",))
            return comm_stream

        def __exit__(self, *args):
            current["stream"] = "main"
            log.append(("exit_comm_stream",))
            return False

    def fake_stream(stream):
        assert stream is comm_stream
        return _CommStreamCtx()

    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: main_stream), raising=False)
    monkeypatch.setattr(dcp_attention, "torch_npu", SimpleNamespace(npu=SimpleNamespace(stream=fake_stream)))
    monkeypatch.setattr(dcp_attention, "cp_decode_comm_stream", lambda: comm_stream)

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
    history_output = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    history_lse = torch.randn(1, 12, 1, dtype=torch.float32)
    merged = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    merged_lse = torch.randn(1, 12, 1, dtype=torch.float32)

    def fake_run_dcp(query, key, value, metadata, kind, num_heads):
        decode_streams.append(current["stream"])
        log.append(("decode_fia", current["stream"], kind.value))
        return history_output, history_lse

    impl._run_dcp_attention = fake_run_dcp
    impl._try_fast_sink = Mock(side_effect=AssertionError("sink is fused in this case"))

    class _FakeCommHelper:
        def __init__(self):
            self.prepare_calls = []
            self.ws = SimpleNamespace(
                send=torch.empty(1, 12, 1, 130, dtype=torch.bfloat16),
                recv=torch.empty(2, 12, 1, 130, dtype=torch.bfloat16),
            )

        def prepare(self, attn_output, softmax_lse, sink):
            log.append(("prepare", current["stream"], sink is not None))
            self.prepare_calls.append((attn_output, softmax_lse, sink))
            return self.ws

        def launch_all_gather_workspace(self, ws):
            launch_streams.append(current["stream"])
            log.append(("launch_all_gather", current["stream"], ws is self.ws))
            return "work"

        def finish_workspace(self, ws, sink=None, out=None):
            finish_streams.append(current["stream"])
            log.append(("finish_workspace", current["stream"], out))
            return merged, merged_lse, True

    helper = _FakeCommHelper()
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
    assert names.index("decode_fia") < names.index("prepare") < names.index("enter_comm_stream")
    assert names.index("enter_comm_stream") < names.index("launch_all_gather")
    assert names.index("launch_all_gather") < names.index("comm.record_event")
    assert names.index("comm.record_event") < names.index("exit_comm_stream")
    assert names.index("exit_comm_stream") < names.index("prefill_fia")
    assert names.index("prefill_fia") < names.index("prefill_sink") < names.index("main.wait_event")
    assert names.index("main.wait_event") < names.index("finish_workspace")
    decode_write = next(i for i, entry in enumerate(log) if entry == ("output_write", None, 1))
    prefill_write = next(i for i, entry in enumerate(log) if entry == ("output_write", 1, 5))
    assert names.index("finish_workspace") < decode_write < prefill_write

    # Single compute stream: decode FIA and prefill attention both on main.
    assert decode_streams == ["main"]
    assert prefill_streams == ["main"]
    # Only the merge all-gather runs on the comm stream; finish/combine on main.
    assert launch_streams == ["comm"]
    assert finish_streams == ["main"]

    # Event chain: send_ready main->comm, gather_done comm->main.
    main_record = [e for e in log if e[0] == "main.record_event"]
    comm_wait = [e for e in log if e[0] == "comm.wait_event"]
    comm_record = [e for e in log if e[0] == "comm.record_event"]
    main_wait = [e for e in log if e[0] == "main.wait_event"]
    assert main_record and comm_wait and comm_record and main_wait
    assert comm_wait[0][1] == main_record[0][1]
    assert main_wait[0][1] == comm_record[0][1]

    # Comm stream records the workspace send/recv buffers; main records prefill outputs.
    recorded_comm = {id(t) for t, s in record_stream_calls if s == "comm"}
    recorded_main = {id(t) for t, s in record_stream_calls if s == "main"}
    assert id(helper.ws.send) in recorded_comm and id(helper.ws.recv) in recorded_comm
    assert id(current_out) in recorded_main and id(current_lse) in recorded_main

    # Sink bundle carries the decode query, sink key, scale and kv heads.
    _, _, sink_bundle = helper.prepare_calls[0]
    assert sink_bundle is not None
    assert sink_bundle[1] is impl._sink_key
    assert sink_bundle[2] == impl.scale
    assert sink_bundle[3] == impl.num_kv_heads


def test_forward_mixed_comm_overlap_legacy_fallback_when_no_workspace(monkeypatch):
    _patch_overlap_env(monkeypatch, overlap=0, comm_overlap=1)
    impl = _overlap_impl()
    impl._sink_key = torch.randn(2, 128, dtype=torch.float32)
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
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: main_stream), raising=False)
    monkeypatch.setattr(dcp_attention, "torch_npu", SimpleNamespace(npu=SimpleNamespace(stream=lambda s: None)))
    monkeypatch.setattr(dcp_attention, "cp_decode_comm_stream", lambda: _FakeStream("comm"))
    impl._record_stream = lambda tensor, stream: None
    impl._dcp_all_gather_fragments = lambda q, dim: (q,)
    impl._maybe_clear_prefill_fia_out_cache = lambda metadata: None
    history_output = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    history_lse = torch.randn(1, 12, 1, dtype=torch.float32)
    merged = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    merged_lse = torch.randn(1, 12, 1, dtype=torch.float32)
    impl._run_dcp_attention = lambda *a, **k: log.append(("decode_fia", current["stream"])) or (
        history_output,
        history_lse,
    )

    class _NullHelper:
        def prepare(self, attn_output, softmax_lse, sink):
            log.append(("prepare", current["stream"]))
            return None

    impl._get_fast_decode_merge = lambda scatter_size, pcp_group: _NullHelper()
    impl._merge_dcp_output_and_lse = lambda out, lse: log.append(("legacy_merge", current["stream"])) or (
        merged,
        merged_lse,
    )
    impl._apply_sink_key = lambda q, out, lse, n: log.append(("decode_sink", current["stream"]))
    current_out = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    current_lse = torch.randn(4, 12, 1, dtype=torch.float32)
    impl._forward_prefill_current_kv = lambda *a, **k: log.append(("prefill_fia", current["stream"])) or (
        current_out,
        current_lse,
    )
    impl._apply_prefill_sink = lambda *a, **k: log.append(("prefill_sink", current["stream"]))

    class _FakeOutput:
        def __setitem__(self, key, value):
            log.append(("output_write", key.start, key.stop))

    output = _FakeOutput()
    metadata = _mixed_metadata()
    metadata.attn_mask = torch.zeros(1, 1, dtype=torch.bool)
    query = torch.randn(5, 12, 128, dtype=torch.bfloat16)
    key = torch.randn(5, 2, 128, dtype=torch.bfloat16)
    value = torch.randn(5, 2, 128, dtype=torch.bfloat16)
    assert impl.forward_impl(query, key, value, (), metadata, output) is output
    events = [e for e in log if e[0] != "output_write"]
    assert [e[0] for e in events] == [
        "decode_fia",
        "prepare",
        "legacy_merge",
        "decode_sink",
        "prefill_fia",
        "prefill_sink",
    ]
    assert all(e[1] == "main" for e in events)
    writes = [e for e in log if e[0] == "output_write"]
    assert [(w[1], w[2]) for w in writes] == [(None, 1), (1, 5)]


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


# ---------------------------------------------------------------------------
# Round-3: decode FIA .out direct write, mixed overlap direct output,
# prefill step state, prepared sink and FIA v2
# ---------------------------------------------------------------------------


class _DirectDecodeHelper:
    def __init__(self, num_tokens=1, num_heads=12, head_dim=128):
        self.ws = SimpleNamespace(
            send_out_view=torch.empty(num_tokens, num_heads, head_dim, dtype=torch.bfloat16),
            send_lse_view=torch.empty(num_tokens, num_heads, 1, dtype=torch.float32),
        )
        self.prepare_dest_calls = []
        self.merge_prepacked_calls = []
        self.prepare_calls = []
        self.merge_calls = []
        self.launch_calls = []
        self.finish_calls = []
        self.merged = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16)
        self.merged_lse = torch.randn(num_tokens, num_heads, 1, dtype=torch.float32)

    def prepare_attention_destination(self, *args, **kwargs):
        self.prepare_dest_calls.append((args, kwargs))
        return self.ws

    def merge_prepacked(self, ws, query=None, sink=None, out=None):
        self.merge_prepacked_calls.append((ws, query, sink, out))
        if out is not None:
            out.copy_(self.merged)
            return out, self.merged_lse, True
        return self.merged, self.merged_lse, True

    def prepare(self, *args, **kwargs):
        self.prepare_calls.append((args, kwargs))
        raise AssertionError("direct path must not fall back to pack while it succeeds")

    def merge(self, *args, **kwargs):
        self.merge_calls.append((args, kwargs))
        raise AssertionError("direct path must not call pack merge")

    def launch_all_gather_workspace(self, ws):
        self.launch_calls.append(ws)
        return "work"

    def finish_workspace(self, ws, sink=None, out=None):
        self.finish_calls.append((ws, sink, out))
        return self.merged, self.merged_lse, True


def _direct_decode_setup(monkeypatch, *, helper=None, out_raises=False):
    _patch_overlap_env(monkeypatch)
    impl = _overlap_impl()
    impl.dcp_rank = 0
    impl._sink_key = torch.randn(2, 128, dtype=torch.float32)
    impl._dcp_fast_merge_enabled = True
    impl._dcp_merge_groups_result = (1, "tp", "pcp")
    impl._dcp_all_gather_fragments = lambda q, dim: (q,)
    helper = helper or _DirectDecodeHelper()
    impl._dcp_fast_merge = helper
    monkeypatch.setattr(dcp_attention, "use_history_current_split_decode", lambda *a, **k: False)
    cache = dcp_attention._DecodeFiaOutCache()
    monkeypatch.setattr(dcp_attention, "_DECODE_FIA_OUT_CACHE", cache)
    create_calls = []
    out_calls = []
    expected_out = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    expected_lse = torch.randn(1, 12, 1, dtype=torch.float32)

    def max_ws(q, k, v, **kwargs):
        create_calls.append((q, k, v, kwargs))
        return torch.empty(64, dtype=torch.uint8)

    def fia_out(q, k, v, **kwargs):
        out_calls.append((q, k, v, kwargs))
        if out_raises:
            raise RuntimeError("FIA .out rejected")
        kwargs["out"][0].copy_(expected_out)
        kwargs["out"][1].copy_(expected_lse)
        return tuple(kwargs["out"])

    monkeypatch.setattr(
        dcp_attention,
        "torch_npu",
        SimpleNamespace(
            npu_fused_infer_attention_score=SimpleNamespace(out=fia_out),
            _npu_fused_infer_attention_score_get_max_workspace=max_ws,
        ),
    )
    query = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    metadata = _fia_metadata()
    return impl, helper, query, metadata, cache, create_calls, out_calls, expected_out, expected_lse


def test_forward_decode_dcp_direct_out_writes_workspace_without_pack(monkeypatch, caplog):
    (
        impl,
        helper,
        query,
        metadata,
        cache,
        create_calls,
        out_calls,
        expected_out,
        expected_lse,
    ) = _direct_decode_setup(monkeypatch)
    out = torch.empty_like(query)
    impl._run_dcp_attention = Mock(side_effect=AssertionError("direct FIA must skip _run_dcp_attention"))
    impl._try_fast_decode_merge = Mock(side_effect=AssertionError("direct merge must skip pack merge"))
    impl._try_fast_sink = Mock(side_effect=AssertionError("fused sink must skip separate sink"))

    helper.merged.copy_(expected_out)
    helper.merged_lse.copy_(expected_lse)
    with caplog.at_level("WARNING", logger=dcp_attention.logger.name):
        result = impl._forward_decode_dcp(query, metadata, out=out)
    assert result is out
    assert torch.equal(out, expected_out)
    assert len(helper.prepare_dest_calls) == 1
    args, kwargs = helper.prepare_dest_calls[0]
    assert args[:5] == (1, 12, 128, torch.bfloat16, torch.float32)
    assert args[5] == query.device
    assert kwargs["capturing"] is False and kwargs["compiling"] is False
    sink_bundle = kwargs["sink"]
    assert sink_bundle[0] is query and sink_bundle[1] is impl._sink_key
    assert len(out_calls) == 1
    call_q, call_k, call_v, fia_kwargs = out_calls[0]
    assert call_q is query
    assert fia_kwargs["out"] == [helper.ws.send_out_view, helper.ws.send_lse_view]
    assert fia_kwargs["workspace"].numel() == 64
    assert fia_kwargs["softmax_lse_flag"] is True
    assert fia_kwargs["block_size"] == 128
    assert len(create_calls) == 1
    assert cache.stats()["workspaces"] == 1
    assert len(helper.merge_prepacked_calls) == 1
    ws, mq, msink, mout = helper.merge_prepacked_calls[0]
    assert ws is helper.ws and mq is query and msink is sink_bundle and mout is out
    assert helper.prepare_calls == [] and helper.merge_calls == []
    # Direct-out workspace key excludes token/KV lengths and names the mode.
    cache_key = next(iter(cache._workspaces))
    assert 1 not in cache_key and 5 not in cache_key
    assert cache_key[-1] is None  # full attention: no mask
    messages = [record.getMessage() for record in caplog.records]
    assert any("decode fast merge enabled" in message for message in messages)
    assert any("decode FIA .out direct write enabled" in message for message in messages)

    # Second step reuses the cached FIA workspace; still no pack.
    out2 = torch.empty_like(query)
    helper.merged.copy_(expected_out)
    assert impl._forward_decode_dcp(query, metadata, out=out2) is out2
    assert len(out_calls) == 2
    assert len(create_calls) == 1
    assert len(helper.merge_prepacked_calls) == 2
    assert torch.equal(out2, expected_out)

    # Growing KV lengths invalidate the cached FIA kwargs but not the max
    # workspace (its size is KV-length invariant on 950DT).
    metadata.decode.seq_lens_list = [7]
    metadata.decode.num_computed_tokens_of_dcp = np.array([[7, 7]], dtype=np.int32)
    out3 = torch.empty_like(query)
    helper.merged.copy_(expected_out)
    assert impl._forward_decode_dcp(query, metadata, out=out3) is out3
    assert len(out_calls) == 3
    assert out_calls[-1][3]["actual_seq_lengths_kv"] == [7]
    assert len(create_calls) == 1
    assert torch.equal(out3, expected_out)


def test_decode_fia_out_cache_bounds_and_drop(monkeypatch):
    monkeypatch.setattr(dcp_attention, "_MAX_DECODE_FIA_OUT_WORKSPACE_BYTES", 100)
    cache = dcp_attention._DecodeFiaOutCache()
    assert cache.workspace(("a",), lambda: torch.empty(101, dtype=torch.uint8)) is None
    ws_a = cache.workspace(("a",), lambda: torch.empty(60, dtype=torch.uint8))
    assert ws_a is not None and cache.stats() == {"workspaces": 1, "workspace_bytes": 60}
    assert cache.has_workspace(("a",)) and not cache.has_workspace(("z",))
    create = Mock(side_effect=AssertionError("must not recreate cached workspace"))
    assert cache.workspace(("a",), create) is ws_a
    # Second buffer would exceed the cap: refused without evicting the first.
    assert cache.workspace(("b",), lambda: torch.empty(60, dtype=torch.uint8)) is None
    assert cache.has_workspace(("a",))
    cache.drop(("a",))
    assert cache.stats()["workspace_bytes"] == 0
    assert cache.workspace(("b",), lambda: torch.empty(60, dtype=torch.uint8)) is not None
    assert cache.clear() == 60
    assert cache.stats()["workspace_bytes"] == 0


def test_forward_decode_dcp_direct_out_failure_falls_back_once_and_disables_shape(monkeypatch, caplog):
    (
        impl,
        helper,
        query,
        metadata,
        cache,
        create_calls,
        out_calls,
        expected_out,
        expected_lse,
    ) = _direct_decode_setup(monkeypatch, out_raises=True)
    history_output, history_lse = _fast_inputs()
    merged = torch.randn(1, 12, 128, dtype=torch.bfloat16)
    merged_lse = torch.randn(1, 12, 1, dtype=torch.float32)
    run_calls = []
    fast_calls = []

    def fake_run_dcp(q, k, v, meta, kind, num_heads):
        run_calls.append(1)
        return history_output, history_lse

    def fake_fast_merge(q, out_arg, lse, out=None):
        fast_calls.append((q, out_arg, lse, out))
        return merged, merged_lse, True

    impl._run_dcp_attention = fake_run_dcp
    impl._try_fast_decode_merge = fake_fast_merge
    impl._try_fast_sink = Mock(side_effect=AssertionError("fused sink must skip separate sink"))
    impl._apply_sink_key = Mock(side_effect=AssertionError("fused sink must skip legacy sink"))

    out = torch.empty_like(query)
    with caplog.at_level("WARNING", logger=dcp_attention.logger.name):
        result = impl._forward_decode_dcp(query, metadata, out=out)
    assert result is merged
    assert len(out_calls) == 1
    assert len(create_calls) == 1
    assert len(run_calls) == 1
    assert len(fast_calls) == 1 and fast_calls[0][3] is out
    assert helper.merge_prepacked_calls == []
    # The failed workspace was dropped, and every rank still issued exactly
    # one merge through the non-direct fast path.
    assert cache.stats()["workspaces"] == 0
    messages = [record.getMessage() for record in caplog.records]
    assert any("decode FIA .out direct write unavailable" in message for message in messages)

    # Same shape: direct .out is disabled, so no second FIA/.out attempt.
    out2 = torch.empty_like(query)
    result2 = impl._forward_decode_dcp(query, metadata, out=out2)
    assert result2 is merged
    assert len(out_calls) == 1
    assert len(create_calls) == 1
    assert len(helper.prepare_dest_calls) == 1
    assert len(run_calls) == 2
    assert len(fast_calls) == 2


def _mixed_direct_setup(monkeypatch, *, num_decode_tokens=1, decode_q=(1,), helper=None, num_decode_out=1):
    _patch_overlap_env(monkeypatch)
    impl = _overlap_impl()
    impl.dcp_rank = 0
    impl._sink_key = torch.randn(2, 128, dtype=torch.float32)
    impl._dcp_fast_merge_enabled = True
    impl._dcp_merge_groups_result = (1, "tp", "pcp")
    impl._maybe_clear_prefill_fia_out_cache = lambda metadata: None
    helper = helper or _DirectDecodeHelper(num_tokens=num_decode_out)
    impl._get_fast_decode_merge = lambda scatter_size, pcp_group: helper
    impl._dcp_all_gather_fragments = lambda q, dim: (q,)
    cache = dcp_attention._DecodeFiaOutCache()
    monkeypatch.setattr(dcp_attention, "_DECODE_FIA_OUT_CACHE", cache)
    log = []
    current = {"stream": "main"}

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

    class _SideStreamCtx:
        def __enter__(self):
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

    expected_decoded = torch.randn(num_decode_out, 12, 128, dtype=torch.bfloat16)
    expected_decoded_lse = torch.randn(num_decode_out, 12, 1, dtype=torch.float32)
    helper.merged = expected_decoded
    helper.merged_lse = expected_decoded_lse
    create_calls = []
    out_calls = []

    def max_ws(q, k, v, **kwargs):
        create_calls.append(1)
        return torch.empty(32, dtype=torch.uint8)

    def fia_out(q, k, v, **kwargs):
        log.append(("decode_fia_out", current["stream"]))
        out_calls.append(kwargs)
        kwargs["out"][0].copy_(expected_decoded)
        kwargs["out"][1].copy_(expected_decoded_lse)
        return tuple(kwargs["out"])

    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: main_stream), raising=False)
    monkeypatch.setattr(
        dcp_attention,
        "torch_npu",
        SimpleNamespace(
            npu=SimpleNamespace(stream=fake_stream),
            npu_fused_infer_attention_score=SimpleNamespace(out=fia_out),
            _npu_fused_infer_attention_score_get_max_workspace=max_ws,
        ),
    )
    monkeypatch.setattr(dcp_attention, "cp_decode_comm_stream", lambda: side_stream)
    impl._eager_dcp_fia_kwargs = lambda attn_metadata, kind, num_heads: {
        "num_heads": 12,
        "num_key_value_heads": 2,
        "input_layout": "TND",
        "atten_mask": None,
        "sparse_mode": 0,
        "scale": 0.125,
        "antiquant_mode": 0,
        "antiquant_scale": None,
        "softmax_lse_flag": True,
        "actual_seq_lengths": list(decode_q),
        "actual_seq_lengths_kv": [5] * len(decode_q),
        "block_size": 128,
        "inner_precise": 1,
    }
    impl._run_dcp_attention = Mock(side_effect=AssertionError("direct mixed path must skip _run_dcp_attention"))
    impl._try_fast_sink = Mock(side_effect=AssertionError("fused sink must skip separate sink"))
    impl._apply_sink_key = Mock(side_effect=AssertionError("fused sink must skip legacy sink"))
    prefill_streams = []
    expected_prefill = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    expected_prefill_lse = torch.randn(4, 12, 1, dtype=torch.float32)

    def fake_prefill(q, k, v, metadata, out=None):
        log.append(("prefill_fia", current["stream"], out is not None))
        prefill_streams.append((current["stream"], out))
        if out is not None:
            out.copy_(expected_prefill)
            return out, expected_prefill_lse
        return expected_prefill.clone(), expected_prefill_lse

    impl._forward_prefill_current_kv = fake_prefill

    def fake_prefill_sink(query_arg, out_arg, lse_arg, attn_metadata=None):
        log.append(("prefill_sink", current["stream"], out_arg is expected_prefill or out_arg.shape[0] == 4))

    impl._apply_prefill_sink = fake_prefill_sink
    record_calls = []
    impl._record_stream = lambda tensor, stream: record_calls.append((tensor, stream.name))

    metadata = AscendAttentionDCPMetadata(
        num_decodes=1,
        num_prefills=1,
        num_decode_tokens=num_decode_tokens,
        num_actual_tokens=5,
        prefill=SimpleNamespace(
            actual_seq_lengths_q=[4],
            pcp_current_kv_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            pcp_actual_seq_lengths_kv=[4],
            chunked_context=None,
            block_tables=None,
        ),
        decode=SimpleNamespace(actual_seq_lengths_q=list(decode_q), block_tables=None),
        causal=True,
        attn_mask=None,
    )
    query = torch.randn(5, 12, 128, dtype=torch.bfloat16)
    key = torch.randn(5, 2, 128, dtype=torch.bfloat16)
    value = torch.randn(5, 2, 128, dtype=torch.bfloat16)
    return (
        impl,
        helper,
        query,
        key,
        value,
        metadata,
        expected_decoded,
        expected_decoded_lse,
        expected_prefill,
        expected_prefill_lse,
        log,
        prefill_streams,
        record_calls,
        create_calls,
        out_calls,
    )


def test_forward_mixed_overlap_direct_decode_and_disjoint_prefill_out(monkeypatch):
    (
        impl,
        helper,
        query,
        key,
        value,
        metadata,
        expected_decoded,
        expected_decoded_lse,
        expected_prefill,
        expected_prefill_lse,
        log,
        prefill_streams,
        record_calls,
        create_calls,
        out_calls,
    ) = _mixed_direct_setup(monkeypatch)
    output = torch.zeros(5, 12, 128, dtype=torch.bfloat16)
    result = impl._forward_mixed_overlap(query, key, value, metadata, output)
    assert result is output
    assert torch.equal(output[:1], expected_decoded)
    assert torch.equal(output[1:5], expected_prefill)

    names = [entry[0] for entry in log]
    assert names[0] == "main.record_event"
    assert names.index("main.record_event") < names.index("decode_fia_out")
    assert names.index("decode_fia_out") < names.index("enter_side_stream")
    assert names.index("enter_side_stream") < names.index("side.wait_event") < names.index("prefill_fia")
    assert names.index("prefill_fia") < names.index("prefill_sink") < names.index("exit_side_stream")
    # Direct decode launch_all_gather happened between FIA and side prefill.
    assert len(helper.launch_calls) == 1
    assert len(helper.finish_calls) == 1
    assert helper.prepare_calls == [] and helper.merge_calls == []
    assert len(out_calls) == 1
    assert out_calls[0]["out"] == [helper.ws.send_out_view, helper.ws.send_lse_view]
    assert len(create_calls) == 1
    assert all(stream == "side" for stream, _ in prefill_streams)

    # The disjoint prefill output slice was passed directly on the side stream.
    side_out = prefill_streams[0][1]
    assert side_out is not None
    assert side_out.data_ptr() == output[1:].data_ptr()
    assert side_out.shape == (4, 12, 128) and side_out.is_contiguous()
    # Side writes to the caller output are covered by record_stream(output, side).
    assert any(tensor is output and stream == "side" for tensor, stream in record_calls)
    # No main-side copy of the prefill output was needed; the side-created LSE
    # is still recorded on main (current_lse is the fake prefill LSE).
    assert any(tensor is expected_prefill_lse and stream == "main" for tensor, stream in record_calls)

    # Decode sink bundle carries the decode query, sink key, scale and kv heads.
    args, kwargs = helper.prepare_dest_calls[0]
    assert args[:3] == (1, 12, 128)
    sink = kwargs["sink"]
    assert sink[0] is query[:1] or torch.equal(sink[0], query[:1])
    assert sink[1] is impl._sink_key and sink[2] == impl.scale and sink[3] == impl.num_kv_heads


def test_forward_mixed_overlap_overlapping_slices_keep_out_none_and_copy(monkeypatch):
    (
        impl,
        helper,
        query,
        key,
        value,
        metadata,
        expected_decoded,
        expected_decoded_lse,
        expected_prefill,
        expected_prefill_lse,
        log,
        prefill_streams,
        record_calls,
        create_calls,
        out_calls,
    ) = _mixed_direct_setup(
        monkeypatch,
        num_decode_tokens=1,
        decode_q=(2,),
        num_decode_out=2,
    )
    output = torch.zeros(5, 12, 128, dtype=torch.bfloat16)
    impl._forward_mixed_overlap(query, key, value, metadata, output)
    # decode slice [0:2) overlaps prefill slice [1:5): side must not write output.
    side_out = prefill_streams[0][1]
    assert side_out is None
    assert not any(tensor is output and stream == "side" for tensor, stream in record_calls)
    # Separate side tensor is consumed on main after the event and copied.
    assert torch.equal(output[1:5], expected_prefill)
    assert torch.equal(output[:1], expected_decoded[:1])
    cmain = [tensor for tensor, stream in record_calls if stream == "main"]
    assert any(tensor.shape == expected_prefill.shape for tensor in cmain)
    assert any(tensor.shape == expected_prefill_lse.shape for tensor in cmain)


def test_prefill_step_state_reuse_clear_and_prepared_sink(monkeypatch, caplog):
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
    builds = []
    original_build = impl._build_prefill_fia_entry

    def counting_build(*args, **kwargs):
        builds.append(1)
        return original_build(*args, **kwargs)

    impl._build_prefill_fia_entry = counting_build
    dest1 = torch.empty(4, 12, 128, dtype=torch.bfloat16)
    dest2 = torch.empty(4, 12, 128, dtype=torch.bfloat16)
    out1, lse1 = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest1)
    state1 = metadata._dcp_prefill_step_state
    assert out1 is dest1 and torch.equal(out1, expected_out)
    assert state1.workspace is not None and state1.lse is lse1
    out2, lse2 = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest2)
    assert out2 is dest2 and lse2 is lse1
    assert metadata._dcp_prefill_step_state is state1
    assert len(builds) == 1
    assert len(create_calls) == 1
    assert len(out_calls) == 2

    # Prepared sink layout is built once for the step and reused per layer.
    impl._sink_key = torch.randn(2, 128, dtype=torch.float32)
    sink_calls = {"prepare": 0, "apply": 0, "args": []}

    class _FakeSinkLauncher:
        def prepare(self, query_arg, out_arg, lse_arg, sink_key, scale, num_tokens, num_heads, nkv, head_dim):
            sink_calls["prepare"] += 1
            sink_calls["args"].append((query_arg, out_arg, lse_arg, sink_key, scale, num_tokens, num_heads, nkv, head_dim))
            return "prepared-layout"

        def apply_prepared(self, query_arg, out_arg, lse_arg, sink_key, scale, num_tokens, num_heads, nkv, head_dim, prepared):
            sink_calls["apply"] += 1
            assert prepared == "prepared-layout"
            return True

    impl._dcp_fast_sink = _FakeSinkLauncher()
    impl._apply_sink_key = Mock(side_effect=AssertionError("legacy sink must not run with prepared layout"))
    local_query = query[:4]
    impl._apply_prefill_sink(local_query, out1, lse1, metadata)
    impl._apply_prefill_sink(local_query, out2, lse2, metadata)
    assert sink_calls["prepare"] == 1
    assert sink_calls["apply"] == 2
    assert state1.sink_prepared == "prepared-layout"

    # A large-prefill clear drops the cached workspace/LSE refs from state and
    # emits the warning marker.
    monkeypatch.setattr(dcp_attention, "_MAX_PREFILL_FIA_OUT_TOKENS", 2)
    with caplog.at_level("WARNING", logger=dcp_attention.logger.name):
        impl._maybe_clear_prefill_fia_out_cache(metadata)
    assert cache.total_bytes() == 0
    assert state1.workspace is None and state1.lse is None and state1.key is None
    messages = [record.getMessage() for record in caplog.records]
    assert any("cleared prefill FIA .out cache" in message for message in messages)


def test_prefill_step_state_invalidates_on_stream_mask_length_and_shape(monkeypatch):
    impl, metadata, query, key, value, prefill, fia_kwargs, fia_calls = _prefill_context(monkeypatch)
    stream = {"id": 111}
    monkeypatch.setattr(dcp_attention, "_current_raw_stream", lambda device: stream["id"])
    impl._forward_prefill_current_kv(query, key, value, metadata)
    state1 = metadata._dcp_prefill_step_state
    assert state1.key is not None
    impl._forward_prefill_current_kv(query, key, value, metadata)
    assert metadata._dcp_prefill_step_state is state1

    stream["id"] = 222
    impl._forward_prefill_current_kv(query, key, value, metadata)
    state2 = metadata._dcp_prefill_step_state
    assert state2 is not state1

    metadata.attn_mask = torch.zeros(1, 1, dtype=torch.bool)
    impl._forward_prefill_current_kv(query, key, value, metadata)
    state3 = metadata._dcp_prefill_step_state
    assert state3 is not state2

    prefill.actual_seq_lengths_q = [5]
    prefill.pcp_actual_seq_lengths_kv = [5]
    impl._forward_prefill_current_kv(query, key, value, metadata)
    state4 = metadata._dcp_prefill_step_state
    assert state4 is not state3
    assert fia_kwargs[-1]["actual_seq_lengths"] == [5]

    key2 = torch.randn(8, 2, 128, dtype=torch.bfloat16)
    value2 = torch.randn(8, 2, 128, dtype=torch.bfloat16)
    impl._forward_prefill_current_kv(query, key2, value2, metadata)
    state5 = metadata._dcp_prefill_step_state
    assert state5 is not state4
    assert len(fia_calls) == 12


def _prefill_fia_v2_setup(monkeypatch, *, v2_raise=False):
    impl, metadata, query, key, value, prefill, _, _ = _prefill_context(monkeypatch)
    monkeypatch.setattr(dcp_attention, "is_950", lambda: True)
    monkeypatch.setattr(dcp_attention, "_current_raw_stream", lambda device: 6161)
    cache = dcp_attention._PrefillFiaOutCache()
    monkeypatch.setattr(dcp_attention, "_PREFILL_FIA_OUT_CACHE", cache)
    expected_out = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    expected_lse = torch.randn(4, 12, 1, dtype=torch.float32)
    v2_create = []
    v2_out_calls = []
    v1_out_calls = []
    v1_plain_calls = []

    def v2_max_ws(q, k, v, **kwargs):
        v2_create.append((q, k, v, kwargs))
        return torch.empty(64, dtype=torch.uint8)

    def v2_out(q, k, v, **kwargs):
        v2_out_calls.append((q, k, v, kwargs))
        if v2_raise:
            raise RuntimeError("FIA v2 .out rejected")
        kwargs["out"][0].copy_(expected_out)
        kwargs["out"][1].copy_(expected_lse)
        return tuple(kwargs["out"])

    def v1_max_ws(q, k, v, **kwargs):
        return torch.empty(64, dtype=torch.uint8)

    def v1_out(q, k, v, **kwargs):
        v1_out_calls.append((q, k, v, kwargs))
        kwargs["out"][0].copy_(expected_out)
        kwargs["out"][1].copy_(expected_lse)
        return tuple(kwargs["out"])

    def v1_plain(q, k, v, **kwargs):
        v1_plain_calls.append(1)
        return expected_out.clone(), expected_lse.clone()

    v1_op = _FakeFiaOp(v1_out, call_fn=v1_plain)
    monkeypatch.setattr(
        dcp_attention,
        "torch_npu",
        SimpleNamespace(
            npu_fused_infer_attention_score=v1_op,
            _npu_fused_infer_attention_score_get_max_workspace=v1_max_ws,
            npu_fused_infer_attention_score_v2=SimpleNamespace(out=v2_out),
            _npu_fused_infer_attention_score_v2_get_max_workspace=v2_max_ws,
        ),
    )
    return (
        impl,
        metadata,
        query,
        key,
        value,
        cache,
        expected_out,
        expected_lse,
        v2_create,
        v2_out_calls,
        v1_out_calls,
        v1_plain_calls,
    )


def test_forward_prefill_current_kv_uses_fia_v2_out_and_reuses_workspace(monkeypatch):
    (
        impl,
        metadata,
        query,
        key,
        value,
        cache,
        expected_out,
        expected_lse,
        v2_create,
        v2_out_calls,
        v1_out_calls,
        v1_plain_calls,
    ) = _prefill_fia_v2_setup(monkeypatch)
    dest = torch.empty(4, 12, 128, dtype=torch.bfloat16)
    out, lse = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest)
    assert out is dest
    assert torch.equal(out, expected_out) and torch.equal(lse, expected_lse)
    assert len(v2_out_calls) == 1 and v1_out_calls == [] and v1_plain_calls == []
    call_q, call_k, call_v, kwargs = v2_out_calls[0]
    assert call_q.shape == (4, 12, 128)
    assert kwargs["num_query_heads"] == 12 and kwargs["num_key_value_heads"] == 2
    assert kwargs["input_layout"] == "TND"
    assert kwargs["pre_tokens"] == dcp_attention._PREFILL_FIA_V2_PRE_TOKENS_FULL
    assert kwargs["next_tokens"] == 0
    assert kwargs["atten_mask"] is metadata.attn_mask
    assert kwargs["sparse_mode"] == 3
    assert kwargs["softmax_scale"] == impl.scale
    assert kwargs["block_table"] is None
    assert kwargs["block_size"] == 128
    assert kwargs["actual_seq_qlen"] == [4]
    assert kwargs["actual_seq_kvlen"] == [4]
    assert kwargs["return_softmax_lse"] is True
    assert kwargs["workspace"].numel() == 64
    assert kwargs["out"][0] is dest
    assert len(v2_create) == 1
    state = metadata._dcp_prefill_step_state
    assert state.workspace_key[-1] == "fia_v2"
    assert len(cache._workspaces) == 1

    dest2 = torch.empty(4, 12, 128, dtype=torch.bfloat16)
    out2, lse2 = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest2)
    assert out2 is dest2 and lse2 is lse
    assert len(v2_out_calls) == 2
    assert len(v2_create) == 1
    assert v1_out_calls == [] and v1_plain_calls == []


def test_forward_prefill_current_kv_fia_v2_failure_falls_back_to_v1_and_disables(monkeypatch, caplog):
    (
        impl,
        metadata,
        query,
        key,
        value,
        cache,
        expected_out,
        expected_lse,
        v2_create,
        v2_out_calls,
        v1_out_calls,
        v1_plain_calls,
    ) = _prefill_fia_v2_setup(monkeypatch, v2_raise=True)
    dest = torch.empty(4, 12, 128, dtype=torch.bfloat16)
    out, lse = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest)
    assert out is dest
    assert torch.equal(out, expected_out) and torch.equal(lse, expected_lse)
    assert len(v2_out_calls) == 1
    assert len(v1_out_calls) == 1
    assert v1_plain_calls == []
    assert len(v2_create) == 1
    entry = metadata._dcp_prefill_step_state.entry
    assert entry["fia_v2_kwargs"] is None
    assert len(cache._workspaces) == 1
    assert not any(str(key).endswith("fia_v2") for key in cache._workspaces)
    shape_key = dcp_attention.IQuestQ1AscendAttentionDCPImpl._prefill_fia_v2_shape_key(
        impl, query[:4].contiguous(), torch.index_select(key, 0, metadata.prefill.pcp_current_kv_indices), torch.index_select(value, 0, metadata.prefill.pcp_current_kv_indices), entry["fia_kwargs"]
    )
    assert shape_key in impl._dcp_prefill_fia_v2_disabled

    # Subsequent layers of the same step keep using v1 directly.
    dest2 = torch.empty(4, 12, 128, dtype=torch.bfloat16)
    out2, lse2 = impl._forward_prefill_current_kv(query, key, value, metadata, out=dest2)
    assert out2 is dest2 and torch.equal(lse2, expected_lse)
    assert len(v2_out_calls) == 1
    assert len(v1_out_calls) == 2


def test_combined_kv_gather_reshape_and_cache_pcp(monkeypatch):
    _patch_overlap_env(monkeypatch)
    monkeypatch.setattr(dcp_attention.envs, "VLLM_ASCEND_DCP_COMBINED_KV_GATHER", 1)
    impl = _overlap_impl()
    impl.is_pcp_decode_sharded = False

    class _FakePcpGroup:
        world_size = 2

        def all_gather(self, tensor, dim=0):
            assert dim == 0
            return torch.cat((tensor, tensor + 10), dim=0)

    impl.pcp_group = _FakePcpGroup()
    captured = {}

    def fake_reshape_and_cache(query, key, value, kv_cache, attn_metadata, output):
        captured["key"] = key.clone()
        captured["value"] = value.clone()
        captured["slot_mapping"] = attn_metadata.slot_mapping.clone()
        captured["num_actual_tokens"] = attn_metadata.num_actual_tokens

    impl.reshape_and_cache = fake_reshape_and_cache

    key = torch.arange(2 * 2 * 4, dtype=torch.float32).reshape(2, 2, 4)
    value = key + 100
    slots = torch.tensor([10, 11, 20, 21], dtype=torch.int64)

    def make_meta(num_decode_tokens):
        return SimpleNamespace(
            slot_mapping=slots.clone(),
            pcp_local_num_input_tokens=2,
            num_decode_tokens=num_decode_tokens,
            num_actual_tokens=7,
        )

    # Pure prefill (num_decode=0): one combined all_gather, all slots preserved.
    meta = make_meta(0)
    out_q, cache_key, cache_value, out = impl._reshape_and_cache_pcp(
        torch.empty(1), key, value, (torch.empty(1), torch.empty(1)), meta, torch.empty(1)
    )
    assert out_q.shape == (1,) and out.shape == (1,)
    expected_key = torch.cat((key[:2], key[:2] + 10), dim=0)
    expected_value = torch.cat((value[:2], value[:2] + 10), dim=0)
    assert torch.equal(cache_key, expected_key)
    assert torch.equal(cache_value, expected_value)
    assert torch.equal(captured["slot_mapping"], slots)
    assert captured["num_actual_tokens"] == 4
    assert meta.num_actual_tokens == 7
    assert torch.equal(meta.slot_mapping, slots)

    # Replicated decode prefix (num_decode=1): local row 0 kept first, prefill
    # rows gathered across pcp ranks in rank-major order with matching slots.
    meta = make_meta(1)
    impl._reshape_and_cache_pcp(
        torch.empty(1), key, value, (torch.empty(1), torch.empty(1)), meta, torch.empty(1)
    )
    assert torch.equal(captured["key"], torch.cat((key[:1], key[1:2], key[1:2] + 10), dim=0))
    assert torch.equal(captured["value"], torch.cat((value[:1], value[1:2], value[1:2] + 10), dim=0))
    assert torch.equal(captured["slot_mapping"], torch.tensor([10, 11, 21], dtype=torch.int64))
    assert meta.num_actual_tokens == 7


def test_gather_prefill_kv_contiguous_slice_fast_path_gated(monkeypatch):
    key = torch.arange(8 * 2 * 4, dtype=torch.float32).reshape(8, 2, 4)
    value = key + 100
    contiguous = torch.tensor([2, 3, 4, 5], dtype=torch.int64)
    expected_k = key[2:6].clone()
    expected_v = value[2:6].clone()
    calls = []

    def fake_index_select(input_tensor, dim, index):
        calls.append((dim, index.tolist()))
        return input_tensor[index]

    monkeypatch.setattr(dcp_attention.torch, "index_select", fake_index_select)
    impl = _overlap_impl()

    # Env default/off: existing index_select path unchanged, even if bounds
    # are supplied by a caller.
    _patch_overlap_env(monkeypatch, prefill_kv_slice=0)
    k0, v0 = impl._gather_prefill_kv(key, value, contiguous, False, slice_bounds=(2, 6))
    assert len(calls) == 2
    assert torch.equal(k0, expected_k) and torch.equal(v0, expected_v)

    # Env on: contiguous ascending range returns zero-copy row slices.
    calls.clear()
    _patch_overlap_env(monkeypatch, prefill_kv_slice=1)
    bounds = impl._prefill_kv_slice_bounds(contiguous, key_rows=8)
    assert bounds == (2, 6)
    k1, v1 = impl._gather_prefill_kv(key, value, contiguous, slice_bounds=bounds)
    assert len(calls) == 0
    assert torch.equal(k1, expected_k) and torch.equal(v1, expected_v)
    assert k1.data_ptr() == key[2:].data_ptr() and k1.is_contiguous()
    # Same contiguous indices without precomputed bounds also take slice path.
    k2, v2 = impl._gather_prefill_kv(key, value, contiguous)
    assert len(calls) == 0 and torch.equal(k2, expected_k) and torch.equal(v2, expected_v)

    # Non-contiguous / empty indices fall back to torch.index_select (never
    # a wrong slice); out-of-range/negative bounds are rejected up front.
    assert impl._prefill_kv_slice_bounds(torch.tensor([6, 7, 8, 9], dtype=torch.int64), key_rows=8) is None
    assert impl._prefill_kv_slice_bounds(torch.tensor([-1, 0, 1], dtype=torch.int64), key_rows=8) is None
    for bad in (
        torch.tensor([2, 4, 5], dtype=torch.int64),
        torch.tensor([], dtype=torch.int64),
    ):
        calls.clear()
        kb, vb = impl._gather_prefill_kv(key, value, bad)
        assert len(calls) == 2
        assert torch.equal(kb, key[bad]) and torch.equal(vb, value[bad])


def test_prefill_cache_fast_pure_prefill_reuses_step_slots(monkeypatch):
    _patch_overlap_env(monkeypatch, prefill_cache_fast=1)
    impl = _overlap_impl()
    impl.is_pcp_decode_sharded = False
    impl.attn_type = dcp_attention.AttentionType.DECODER
    impl.kv_sharing_target_layer_name = None
    impl.use_bnsd_kv_cache = False
    impl.key_cache = None
    impl.value_cache = None

    class _FakePcpGroup:
        world_size = 2

        def all_gather(self, tensor, dim=0):
            assert dim == 0
            return torch.cat((tensor, tensor + 10), dim=0)

    impl.pcp_group = _FakePcpGroup()
    scatter_calls = []
    notify_calls = []

    def fake_scatter(**kwargs):
        scatter_calls.append(kwargs)

    monkeypatch.setattr(dcp_attention, "torch_npu", SimpleNamespace(npu_scatter_pa_kv_cache=fake_scatter))
    monkeypatch.setattr(dcp_attention, "notify_kv_cache_written", lambda: notify_calls.append(1))

    key = torch.arange(2 * 2 * 4, dtype=torch.float32).reshape(2, 2, 4)
    value = key + 100
    slots = torch.tensor([10, 11, 20, 21], dtype=torch.int64)
    meta = SimpleNamespace(
        slot_mapping=slots,
        pcp_local_num_input_tokens=2,
        num_decode_tokens=0,
        num_actual_tokens=7,
    )
    k_cache = torch.empty(4, 4, 2, 4)
    v_cache = torch.empty(4, 4, 2, 4)
    kv_cache = (k_cache, v_cache)
    q = torch.empty(1)
    out = torch.empty(1)

    res = impl._reshape_and_cache_pcp(q, key, value, kv_cache, meta, out)
    assert res[0] is q and res[3] is out
    assert len(scatter_calls) == 1 and len(notify_calls) == 1
    call1 = scatter_calls[0]
    assert call1["key_cache"] is k_cache and call1["value_cache"] is v_cache
    assert torch.equal(call1["key"], torch.cat((key, key + 10), dim=0))
    assert torch.equal(call1["value"], torch.cat((value, value + 10), dim=0))
    assert torch.equal(call1["slot_mapping"], slots)
    assert call1["cache_mode"] == "Norm"
    slots_obj1 = call1["slot_mapping"]

    # Second layer (new K/V tensors, same step metadata) reuses the cached
    # slot view object instead of re-slicing / rebuilding it.
    key2 = key + 50
    value2 = value + 50
    impl._reshape_and_cache_pcp(q, key2, value2, kv_cache, meta, out)
    assert len(scatter_calls) == 2 and len(notify_calls) == 2
    call2 = scatter_calls[1]
    assert call2["slot_mapping"] is slots_obj1
    assert torch.equal(call2["key"], torch.cat((key2, key2 + 10), dim=0))
    assert meta.slot_mapping is slots and meta.num_actual_tokens == 7

    # Changed slot mapping invalidates the cached view.
    meta.slot_mapping = slots + 1
    impl._reshape_and_cache_pcp(q, key, value, kv_cache, meta, out)
    assert len(scatter_calls) == 3
    assert scatter_calls[2]["slot_mapping"] is not slots_obj1
    assert torch.equal(scatter_calls[2]["slot_mapping"], slots + 1)

    # Mixed batch / unsupported layout is rejected before any collective.
    meta.slot_mapping = slots
    meta.num_decode_tokens = 1
    assert impl._reshape_and_cache_pcp_fast(q, key, value, kv_cache, meta, out) is None
    assert len(scatter_calls) == 3


def test_mixed_fused_default_off_bit_equivalent_and_on_branch(monkeypatch):
    # default fused=0: existing serial mixed path runs, no new branch call.
    _patch_overlap_env(monkeypatch, overlap=0, comm_overlap=0, fused=0)
    impl = _overlap_impl()
    calls = []
    dec = torch.arange(1 * 12 * 128, dtype=torch.float32).reshape(1, 12, 128).to(torch.bfloat16)
    pre = torch.arange(4 * 12 * 128, dtype=torch.float32).reshape(4, 12, 128).to(torch.bfloat16)
    lse = torch.zeros(4, 12, 1, dtype=torch.float32)

    def fake_decode(query, attn_metadata, *a, **k):
        calls.append("decode")
        return dec

    def fake_prefill(query, key, value, attn_metadata, out=None):
        calls.append("prefill")
        return pre, lse

    impl._forward_decode_dcp = fake_decode
    impl._forward_prefill_current_kv = fake_prefill
    impl._apply_prefill_sink = lambda *a, **k: calls.append("sink")
    impl._forward_mixed_fused = Mock(side_effect=AssertionError("fused must not run when env=0"))
    output0 = torch.zeros(5, 12, 128, dtype=torch.bfloat16)
    metadata = _mixed_metadata()
    query = torch.zeros(5, 12, 128, dtype=torch.bfloat16)
    key = torch.zeros(5, 2, 128, dtype=torch.bfloat16)
    value = torch.zeros(5, 2, 128, dtype=torch.bfloat16)
    assert impl.forward_impl(query, key, value, (), metadata, output0) is output0
    assert calls == ["decode", "prefill", "sink"]
    assert torch.equal(output0[:1], dec)
    assert torch.equal(output0[1:5], pre)

    # fused=1: new branch is entered; scaffold returns None and falls back to
    # the same existing path with bit-identical output.
    _patch_overlap_env(monkeypatch, overlap=0, comm_overlap=0, fused=1)
    impl2 = _overlap_impl()
    calls2 = []
    impl2._forward_decode_dcp = lambda query, attn_metadata, *a, **k: calls2.append("decode") or dec
    impl2._forward_prefill_current_kv = lambda query, key, value, attn_metadata, out=None: (
        calls2.append("prefill") or (pre, lse)
    )
    impl2._apply_prefill_sink = lambda *a, **k: calls2.append("sink")
    orig_fused = impl2._forward_mixed_fused
    impl2._forward_mixed_fused = Mock(wraps=orig_fused)
    output1 = torch.zeros(5, 12, 128, dtype=torch.bfloat16)
    assert impl2.forward_impl(query, key, value, (), metadata, output1) is output1
    assert impl2._forward_mixed_fused.call_count == 1
    assert calls2 == ["decode", "prefill", "sink"]
    assert torch.equal(output1, output0)


def test_mixed_fused_env_default_is_zero(monkeypatch):
    # Real env accessor defaults to 0 when the env var is unset.
    monkeypatch.delenv("VLLM_ASCEND_DCP_MIXED_FUSED", raising=False)
    assert bool(dcp_attention.envs.VLLM_ASCEND_DCP_MIXED_FUSED) is False


def test_mixed_fused_dense_numerical_equivalence_rel_l2(monkeypatch):
    _patch_overlap_env(monkeypatch, overlap=0, comm_overlap=0, fused=1)
    impl = _overlap_impl()
    impl.pcp_enabled = True
    impl.dcp_size = 2
    impl._sink_key = torch.randn(2, 128, dtype=torch.float32)
    head_dim, num_heads, num_kv_heads, group = 128, 12, 2, 6
    scale = 0.125
    torch.manual_seed(0)

    def ref_attention(q, k, v, q_lens, kv_lens):
        # q: [Tq,H,D], k/v: [Tk,Hkv,D]; q_lens/kv_lens are cumulative ends.
        outs, lses = [], []
        q_prev = kv_prev = 0
        for q_end, kv_end in zip(q_lens, kv_lens):
            qs = q[q_prev:q_end]
            ks = k[kv_prev:kv_end].repeat_interleave(group, dim=1)
            vs = v[kv_prev:kv_end].repeat_interleave(group, dim=1)
            qlen, kvlen = q_end - q_prev, kv_end - kv_prev
            scores = torch.einsum("thd,shd->hts", qs, ks) * scale
            qi = torch.arange(qlen).view(1, qlen, 1)
            ki = torch.arange(kvlen).view(1, 1, kvlen)
            valid = ki <= (kvlen - qlen + qi)
            scores = scores.masked_fill(~valid, float("-inf"))
            lse = torch.logsumexp(scores, dim=-1).transpose(0, 1)  # [qlen, h]
            probs = torch.softmax(scores, dim=-1)
            out = torch.einsum("hts,shd->thd", probs, vs)
            outs.append(out)
            lses.append(lse)
            q_prev, kv_prev = q_end, kv_end
        return torch.cat(outs, dim=0), torch.cat(lses, dim=0).unsqueeze(-1)  # lse: [T,h,1]

    def ref_sink(query, out, lse, attn_metadata=None):
        sk = impl._sink_key.repeat_interleave(group, dim=0)
        sink_logit = torch.einsum("thd,hd->th", query, sk).unsqueeze(-1) * scale
        denom = 1.0 + torch.exp(sink_logit - lse)
        out.copy_(out / denom)
        return out

    impl._apply_prefill_sink = ref_sink
    impl._run_mixed_fused_dense_attention = lambda q, k, v, ql, kvl, meta: ref_attention(q, k, v, ql, kvl)

    # decode history (excluding current token) + current token = H_full tokens.
    hist_len = 7
    hist_key = torch.randn(hist_len, num_kv_heads, head_dim)
    hist_value = torch.randn(hist_len, num_kv_heads, head_dim)
    cur_decode_key = torch.randn(1, num_kv_heads, head_dim)
    cur_decode_value = torch.randn(1, num_kv_heads, head_dim)
    decode_key = torch.cat((hist_key, cur_decode_key), dim=0)  # [H_full,2,D]
    decode_value = torch.cat((hist_value, cur_decode_value), dim=0)
    H_full = hist_len + 1
    impl._gather_decode_history_dense = lambda key, value, meta: (decode_key, decode_value, [H_full])

    metadata = _mixed_metadata()
    metadata.prefill.pcp_current_kv_indices = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    query = torch.randn(5, num_heads, head_dim)
    key = torch.randn(5, num_kv_heads, head_dim)
    value = torch.randn(5, num_kv_heads, head_dim)
    output = torch.zeros_like(query)
    assert impl.forward_impl(query, key, value, (), metadata, output) is output

    # Unfused reference: decode over full history, prefill over its own K/V, sink each separately.
    dec_q = query[:1]
    pre_q = query[1:5]
    pre_k = key[1:5]
    pre_v = value[1:5]
    ref_dec, ref_dec_lse = ref_attention(dec_q, decode_key, decode_value, [1], [H_full])
    ref_sink(dec_q, ref_dec, ref_dec_lse)
    ref_pre, ref_pre_lse = ref_attention(pre_q, pre_k, pre_v, [4], [4])
    ref_sink(pre_q, ref_pre, ref_pre_lse)
    fused_dec = output[:1]
    fused_pre = output[1:5]
    rel_dec = torch.linalg.norm(fused_dec - ref_dec) / torch.linalg.norm(ref_dec)
    rel_pre = torch.linalg.norm(fused_pre - ref_pre) / torch.linalg.norm(ref_pre)
    assert rel_dec <= 1e-3, rel_dec
    assert rel_pre <= 1e-3, rel_pre
    # Sink applied once to the combined fused output (not bypassed).
    raw_dec, _ = ref_attention(dec_q, decode_key, decode_value, [1], [H_full])
    assert not torch.allclose(fused_dec, raw_dec, atol=1e-4)


def test_mixed_fused_stub_history_falls_back_to_serial(monkeypatch):
    _patch_overlap_env(monkeypatch, overlap=0, comm_overlap=0, fused=1)
    impl = _overlap_impl()
    impl.pcp_enabled = True
    impl.dcp_size = 2
    impl._sink_key = torch.randn(2, 128, dtype=torch.float32)
    calls = []
    impl._forward_decode_dcp = lambda q, meta, *a, **k: calls.append("decode") or torch.zeros(1, 12, 128, dtype=torch.bfloat16)
    impl._forward_prefill_current_kv = lambda q, key, value, meta, out=None: (
        calls.append("prefill") or torch.zeros(4, 12, 128, dtype=torch.bfloat16),
        torch.zeros(4, 12, 1, dtype=torch.float32),
    )
    impl._apply_prefill_sink = lambda *a, **k: calls.append("sink")
    metadata = _mixed_metadata()
    query = torch.zeros(5, 12, 128, dtype=torch.bfloat16)
    key = torch.zeros(5, 2, 128, dtype=torch.bfloat16)
    value = torch.zeros(5, 2, 128, dtype=torch.bfloat16)
    output = torch.zeros(5, 12, 128, dtype=torch.bfloat16)
    assert impl.forward_impl(query, key, value, (), metadata, output) is output
    assert calls == ["decode", "prefill", "sink"]


def test_gather_decode_history_dense_pcp_interleave_and_fused_equivalence(monkeypatch):
    _patch_overlap_env(monkeypatch, overlap=0, comm_overlap=0, fused=1)
    impl = _overlap_impl()
    torch.manual_seed(7)
    num_heads, num_kv_heads, head_dim = 2, 1, 4
    impl.num_heads = num_heads
    impl.num_kv_heads = num_kv_heads
    impl.head_size = head_dim
    impl.scale = 0.5
    impl.pcp_enabled = True
    impl.dcp_size = 2
    impl.dcp_rank = 0
    impl._sink_key = torch.randn(num_kv_heads, head_dim)
    impl.vllm_config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=1),
    )

    block_size, num_blocks = 4, 4
    key_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim)
    value_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim)
    hist_full = 7  # rank0 local=4 (even positions), rank1 local=3 (odd positions)
    hist_k = torch.randn(hist_full, num_kv_heads, head_dim)
    hist_v = torch.randn(hist_full, num_kv_heads, head_dim)
    # rank0 cache slots (block 0, pos 0..3) hold even global history rows.
    key_cache[0, :4, :, :] = hist_k[0::2]
    value_cache[0, :4, :, :] = hist_v[0::2]
    # rank1 padded local rows: 3 odd rows + one pad row (4 rows total).
    peer_k_pad = torch.zeros(4, num_kv_heads, head_dim)
    peer_v_pad = torch.zeros(4, num_kv_heads, head_dim)
    peer_k_pad[:3] = hist_k[1::2]
    peer_v_pad[:3] = hist_v[1::2]
    impl.key_cache = key_cache
    impl.value_cache = value_cache

    ag_calls = []

    def fake_all_gather(tensor, dim=0):
        assert dim == 0
        ag_calls.append(tuple(tensor.shape))
        assert tuple(tensor.shape) == (2, 4, num_kv_heads, head_dim)
        peer = torch.stack((peer_k_pad, peer_v_pad), dim=0)
        assert tensor.shape == peer.shape
        return torch.cat((tensor, peer), dim=0)

    impl.pcp_group = SimpleNamespace(
        world_size=2,
        unique_name="pcp",
        device_group=object(),
        all_gather=fake_all_gather,
    )

    cur_decode_k = torch.randn(1, num_kv_heads, head_dim)
    cur_decode_v = torch.randn(1, num_kv_heads, head_dim)
    prefill_k = torch.randn(4, num_kv_heads, head_dim)
    prefill_v = torch.randn(4, num_kv_heads, head_dim)
    key = torch.cat((cur_decode_k, prefill_k), dim=0)
    value = torch.cat((cur_decode_v, prefill_v), dim=0)

    metadata = _mixed_metadata()
    metadata.prefill.pcp_current_kv_indices = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    metadata.prefill.pcp_actual_seq_lengths_kv = [4]
    metadata.prefill.actual_seq_lengths_q = [4]
    metadata.decode.actual_seq_lengths_q = [1]
    metadata.decode.block_tables = torch.tensor([[0, 1]], dtype=torch.int64)
    metadata.decode.seq_lens_list = [hist_full + 1]
    metadata.decode.cp_history_seq_len = [4]
    metadata.num_decode_tokens = 1
    metadata.num_actual_tokens = 5

    dense_k, dense_v, kv_cum = impl._gather_decode_history_dense(key, value, metadata)
    assert kv_cum == [hist_full + 1]
    expected_k = torch.cat((hist_k, cur_decode_k), dim=0)
    expected_v = torch.cat((hist_v, cur_decode_v), dim=0)
    assert torch.equal(dense_k, expected_k)
    assert torch.equal(dense_v, expected_v)
    assert len(ag_calls) == 1  # single combined K+V all_gather per layer

    # Fused forward using the real history gather path; compare with unfused
    # reference attention (decode over full history, prefill over current K/V).
    group = num_heads // num_kv_heads

    def ref_attention(q, k, v, q_lens, kv_lens):
        outs, lses = [], []
        q_prev = kv_prev = 0
        for q_end, kv_end in zip(q_lens, kv_lens):
            qs = q[q_prev:q_end]
            ks = k[kv_prev:kv_end].repeat_interleave(group, dim=1)
            vs = v[kv_prev:kv_end].repeat_interleave(group, dim=1)
            qlen, kvlen = q_end - q_prev, kv_end - kv_prev
            scores = torch.einsum("thd,shd->hts", qs, ks) * impl.scale
            qi = torch.arange(qlen).view(1, qlen, 1)
            ki = torch.arange(kvlen).view(1, 1, kvlen)
            scores = scores.masked_fill(ki > (kvlen - qlen + qi), float("-inf"))
            lse = torch.logsumexp(scores, dim=-1).transpose(0, 1)
            probs = torch.softmax(scores, dim=-1)
            outs.append(torch.einsum("hts,shd->thd", probs, vs))
            lses.append(lse)
            q_prev, kv_prev = q_end, kv_end
        return torch.cat(outs, dim=0), torch.cat(lses, dim=0).unsqueeze(-1)

    def ref_sink(query, out, lse, attn_metadata=None):
        sk = impl._sink_key.repeat_interleave(group, dim=0)
        sink_logit = torch.einsum("thd,hd->th", query, sk).unsqueeze(-1) * impl.scale
        out.copy_(out / (1.0 + torch.exp(sink_logit - lse)))
        return out

    impl._apply_prefill_sink = ref_sink
    impl._run_mixed_fused_dense_attention = lambda q, k, v, ql, kvl, meta: ref_attention(q, k, v, ql, kvl)

    query = torch.randn(5, num_heads, head_dim)
    output = torch.zeros_like(query)
    metadata.attn_mask = None
    assert impl.forward_impl(query, key, value, (), metadata, output) is output

    ref_dec, ref_dec_lse = ref_attention(query[:1], expected_k, expected_v, [1], [hist_full + 1])
    ref_sink(query[:1], ref_dec, ref_dec_lse)
    ref_pre, ref_pre_lse = ref_attention(query[1:5], prefill_k, prefill_v, [4], [4])
    ref_sink(query[1:5], ref_pre, ref_pre_lse)
    rel_dec = torch.linalg.norm(output[:1] - ref_dec) / torch.linalg.norm(ref_dec)
    rel_pre = torch.linalg.norm(output[1:5] - ref_pre) / torch.linalg.norm(ref_pre)
    assert rel_dec <= 1e-3, rel_dec
    assert rel_pre <= 1e-3, rel_pre


def test_mixed_fused_p0_guards_reject_invalid_inputs(monkeypatch):
    _patch_overlap_env(monkeypatch, overlap=0, comm_overlap=0, fused=1)
    impl = _overlap_impl()
    num_heads, num_kv_heads, head_dim = 2, 1, 4
    impl.num_heads, impl.num_kv_heads, impl.head_size, impl.scale = num_heads, num_kv_heads, head_dim, 0.5
    impl.pcp_enabled, impl.dcp_size, impl.dcp_rank = True, 2, 0
    impl._sink_key = torch.randn(num_kv_heads, head_dim)
    impl.vllm_config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=1),
    )
    impl.key_cache = torch.zeros(4, 4, num_kv_heads, head_dim)
    impl.value_cache = torch.zeros(4, 4, num_kv_heads, head_dim)
    impl.pcp_group = SimpleNamespace(world_size=2, unique_name="pcp", device_group=object())

    def make_meta():
        m = _mixed_metadata()
        m.prefill.pcp_current_kv_indices = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        m.prefill.pcp_actual_seq_lengths_kv = [4]
        m.prefill.actual_seq_lengths_q = [4]
        m.decode.actual_seq_lengths_q = [1]
        m.decode.block_tables = torch.tensor([[0, 1]], dtype=torch.int64)
        m.decode.seq_lens_list = [8]
        m.decode.cp_history_seq_len = [4]
        m.num_decode_tokens = 1
        m.num_actual_tokens = 5
        m.attn_mask = None
        return m

    metadata = make_meta()
    query = torch.randn(5, num_heads, head_dim)
    key = torch.randn(5, num_kv_heads, head_dim)
    value = torch.randn(5, num_kv_heads, head_dim)

    # Baseline eligible.
    ok, _ = impl._mixed_fused_eligible(query, key, value, metadata)
    assert ok is True

    # dtype / contiguity / device / shape guards.
    assert impl._mixed_fused_eligible(query[..., :], key, value.to(torch.bfloat16), metadata)[0] is False
    non_contig = torch.randn(5, num_heads, head_dim * 2)[..., ::2]
    assert impl._mixed_fused_eligible(non_contig, key, value, metadata)[0] is False
    non_contig_k = torch.randn(5, num_kv_heads, head_dim * 2)[..., ::2]
    assert impl._mixed_fused_eligible(query, non_contig_k, value, metadata)[0] is False
    bad_key = torch.randn(5, num_kv_heads + 1, head_dim)
    assert impl._mixed_fused_eligible(query, bad_key, bad_key.clone(), metadata)[0] is False
    assert impl._mixed_fused_eligible(query.to(torch.int32), key.to(torch.int32), value.to(torch.int32), metadata)[0] is False

    # causal / mask / sliding-window guards.
    meta_nc = make_meta(); meta_nc.causal = False
    assert impl._mixed_fused_eligible(query, key, value, meta_nc)[0] is False
    impl.sliding_window = 4096
    assert impl._mixed_fused_eligible(query, key, value, metadata)[0] is False  # SWA requires mask
    meta_long = make_meta(); meta_long.attn_mask = torch.zeros(4, 4, dtype=torch.bool)
    meta_long.decode.seq_lens_list = [5001]
    meta_long.decode.cp_history_seq_len = [5000]
    impl.sliding_window = 4096
    assert impl._mixed_fused_eligible(query, key, value, meta_long)[0] is False  # history > window
    impl.sliding_window = None
    meta_ok_mask = make_meta(); meta_ok_mask.attn_mask = torch.zeros(4, 4, dtype=torch.bool)
    assert impl._mixed_fused_eligible(query, key, value, meta_ok_mask)[0] is True
    meta_bad_mask = make_meta(); meta_bad_mask.attn_mask = torch.zeros(4, 8, dtype=torch.bool)[:, ::2]
    assert impl._mixed_fused_eligible(query, key, value, meta_bad_mask)[0] is False

    # sink_key shape/device/contiguity guards.
    saved_sink = impl._sink_key
    impl._sink_key = torch.randn(num_kv_heads, head_dim + 1)
    assert impl._mixed_fused_eligible(query, key, value, metadata)[0] is False
    impl._sink_key = torch.randn(num_kv_heads, head_dim * 2)[..., ::2]
    assert impl._mixed_fused_eligible(query, key, value, metadata)[0] is False
    impl._sink_key = saved_sink

    # Output/token-order guards in _forward_mixed_fused must return None before gather.
    called = []
    impl._gather_decode_history_dense = lambda k, v, m: called.append("gather") or None
    assert impl._forward_mixed_fused(query, key, value, metadata, torch.zeros(5, num_heads, head_dim, dtype=torch.bfloat16)) is None
    assert impl._forward_mixed_fused(query, key, value, metadata, torch.zeros(4, num_heads, head_dim)) is None
    meta_bad_q = make_meta(); meta_bad_q.prefill.actual_seq_lengths_q = [3]
    assert impl._forward_mixed_fused(query, key, value, meta_bad_q, torch.zeros_like(query)) is None
    meta_bad_dec = make_meta(); meta_bad_dec.decode.actual_seq_lengths_q = [2]
    assert impl._mixed_fused_eligible(query, key, value, meta_bad_dec)[0] is False
    assert called == []


def test_gather_decode_history_p0_layout_guards_no_collective(monkeypatch):
    _patch_overlap_env(monkeypatch, overlap=0, comm_overlap=0, fused=1)
    impl = _overlap_impl()
    num_heads, num_kv_heads, head_dim = 2, 1, 4
    impl.num_heads, impl.num_kv_heads, impl.head_size, impl.scale = num_heads, num_kv_heads, head_dim, 0.5
    impl.pcp_enabled, impl.dcp_size, impl.dcp_rank = True, 2, 0
    impl.vllm_config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=1),
    )
    impl.key_cache = torch.zeros(4, 4, num_kv_heads, head_dim)
    impl.value_cache = torch.zeros(4, 4, num_kv_heads, head_dim)
    ag_calls = []
    impl.pcp_group = SimpleNamespace(
        world_size=2, unique_name="pcp", device_group=object(),
        all_gather=lambda t, dim=0: ag_calls.append(1) or torch.cat((t, t), dim=0),
    )
    metadata = _mixed_metadata()
    metadata.decode.actual_seq_lengths_q = [1]
    metadata.decode.block_tables = torch.tensor([[0, 1]], dtype=torch.int64)
    metadata.decode.seq_lens_list = [8]
    metadata.decode.cp_history_seq_len = [4]
    metadata.num_decode_tokens = 1
    metadata.num_actual_tokens = 5
    key = torch.randn(5, num_kv_heads, head_dim)
    value = torch.randn(5, num_kv_heads, head_dim)

    assert impl._gather_decode_history_dense(key, value, metadata) is not None
    ag_calls.clear()

    # interleave != 1.
    impl.vllm_config.parallel_config.cp_kv_cache_interleave_size = 2
    assert impl._gather_decode_history_dense(key, value, metadata) is None
    impl.vllm_config.parallel_config.cp_kv_cache_interleave_size = 1

    # block table out of cache bounds / negative.
    meta_bt = _mixed_metadata(); meta_bt.decode = metadata.decode
    meta_bt.decode.block_tables = torch.tensor([[9, 10]], dtype=torch.int64)
    assert impl._gather_decode_history_dense(key, value, meta_bt) is None
    meta_bt.decode.block_tables = torch.tensor([[-1, 0]], dtype=torch.int64)
    assert impl._gather_decode_history_dense(key, value, meta_bt) is None

    # local length mismatch with seq_lens metadata.
    meta_len = _mixed_metadata(); meta_len.decode = SimpleNamespace(
        actual_seq_lengths_q=[1], block_tables=torch.tensor([[0, 1]], dtype=torch.int64),
        seq_lens_list=[8], cp_history_seq_len=[3],
    )
    assert impl._gather_decode_history_dense(key, value, meta_len) is None

    # cache dtype / kv_heads mismatch with key/impl.
    impl.key_cache = impl.key_cache.to(torch.bfloat16)
    assert impl._gather_decode_history_dense(key, value, metadata) is None
    impl.key_cache = torch.zeros(4, 4, num_kv_heads, head_dim)
    impl.value_cache = torch.zeros(4, 4, num_kv_heads, head_dim)
    impl.num_kv_heads = 2
    assert impl._gather_decode_history_dense(key, value, metadata) is None
    assert ag_calls == []  # every rejected case returned None before any collective


def test_mixed_fused_history_step_cache_hit_and_collective_count(monkeypatch):
    _patch_overlap_env(monkeypatch, overlap=0, comm_overlap=0, fused=1)
    impl = _overlap_impl()
    num_heads, num_kv_heads, head_dim = 2, 1, 4
    impl.num_heads, impl.num_kv_heads, impl.head_size, impl.scale = num_heads, num_kv_heads, head_dim, 0.5
    impl.pcp_enabled, impl.dcp_size, impl.dcp_rank = True, 2, 0
    impl.vllm_config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=1),
    )
    impl.key_cache = torch.randn(4, 4, num_kv_heads, head_dim)
    impl.value_cache = torch.randn(4, 4, num_kv_heads, head_dim)
    ag_calls = []
    impl.pcp_group = SimpleNamespace(
        world_size=2, unique_name="pcp", device_group=object(),
        all_gather=lambda t, dim=0: ag_calls.append(tuple(t.shape)) or torch.cat((t, t), dim=0),
    )
    metadata = _mixed_metadata()
    metadata.decode.actual_seq_lengths_q = [1]
    metadata.decode.block_tables = torch.tensor([[0, 1]], dtype=torch.int64)
    metadata.decode.seq_lens_list = [8]
    metadata.decode.cp_history_seq_len = [4]
    metadata.num_decode_tokens = 1
    metadata.num_actual_tokens = 5
    key = torch.randn(5, num_kv_heads, head_dim)
    value = torch.randn(5, num_kv_heads, head_dim)

    prep_calls = []
    orig_prepare = impl._prepare_mixed_fused_history_step

    def counting_prepare(*a, **k):
        prep_calls.append(1)
        return orig_prepare(*a, **k)

    impl._prepare_mixed_fused_history_step = counting_prepare
    bt_calls = []
    orig_bt = impl._mixed_fused_block_tables_cpu

    def counting_bt(bt):
        bt_calls.append(1)
        return orig_bt(bt)

    impl._mixed_fused_block_tables_cpu = counting_bt

    k1, v1, cum1 = impl._gather_decode_history_dense(key, value, metadata)
    k2, v2, cum2 = impl._gather_decode_history_dense(key, value, metadata)
    assert torch.equal(k1, k2) and torch.equal(v1, v2) and cum1 == cum2
    # Per-step metadata preparation happens once for both layers; tensor
    # block_tables path performs ZERO CPU conversion (D2H) calls; collective
    # count stays 2 (K, V) per call.
    assert len(prep_calls) == 1
    assert len(bt_calls) == 0
    assert len(ag_calls) == 2  # single combined K+V collective per call

    # New block_tables tensor invalidates the step cache -> re-prepares once.
    metadata.decode.block_tables = torch.tensor([[0, 1]], dtype=torch.int64)
    k3, v3, cum3 = impl._gather_decode_history_dense(key, value, metadata)
    assert torch.equal(k1, k3) and torch.equal(v1, v3) and cum1 == cum3
    assert len(prep_calls) == 2
    assert len(bt_calls) == 0
    assert len(ag_calls) == 3

    # In-place update bumps tensor version -> also invalidates the cache.
    metadata.decode.block_tables.add_(0)
    impl._gather_decode_history_dense(key, value, metadata)
    assert len(prep_calls) == 3
    assert len(bt_calls) == 0
    assert len(ag_calls) == 4

    # Python-list fallback still uses the CPU conversion helper once per
    # cache miss and produces identical outputs.
    metadata.decode.block_tables = [[0, 1]]
    k4, v4, cum4 = impl._gather_decode_history_dense(key, value, metadata)
    assert torch.equal(k1, k4) and torch.equal(v1, v4) and cum1 == cum4
    assert len(prep_calls) == 4
    assert len(bt_calls) == 1
    assert len(ag_calls) == 5


def test_build_mixed_fused_mask_combined_sequences(monkeypatch):
    _patch_overlap_env(monkeypatch, overlap=0, comm_overlap=0, fused=1)
    impl = _overlap_impl()
    metadata = _mixed_metadata()
    metadata.causal = True
    impl.sliding_window = None
    mask = impl._build_mixed_fused_mask(metadata, [1, 5], [8, 12], device=None)
    assert mask is not None and tuple(mask.shape) == (5, 12) and mask.dtype == torch.bool
    # decode row 0 attends its full 8-row history, not prefill KV (8..11).
    assert bool(mask[0, :8].all()) and not bool(mask[0, 8:].any())
    # prefill rows are causal within their own block (kv cols 8..11).
    expected_pre = torch.tensor(
        [[True, False, False, False],
         [True, True, False, False],
         [True, True, True, False],
         [True, True, True, True]], dtype=torch.bool)
    assert torch.equal(mask[1:5, 8:12], expected_pre)
    assert not bool(mask[1:5, :8].any())

    # SWA window restriction applies per sequence.
    impl.sliding_window = 4
    mask_w = impl._build_mixed_fused_mask(metadata, [1, 5], [8, 12], device=None)
    assert mask_w is not None
    assert not bool(mask_w[0, :4].any()) and bool(mask_w[0, 4:8].all())
    assert torch.equal(mask_w[1:5, 8:12], expected_pre)

    # Non-causal and malformed lens return None (fallback).
    metadata.causal = False
    impl.sliding_window = None
    assert impl._build_mixed_fused_mask(metadata, [1, 5], [8, 12]) is None
    metadata.causal = True
    assert impl._build_mixed_fused_mask(metadata, [5, 5], [4, 8]) is None  # kv_len < q_len
    assert impl._build_mixed_fused_mask(metadata, [1], [8, 12]) is None

    # _run_mixed_fused_dense_attention mirrors the dense prefill FIA mask
    # contract: sparse_mode=3 passes metadata.attn_mask (square fixed mask).
    captured = {}
    def fake_fia(q, k, v, **kw):
        captured.update(kw)
        out = torch.zeros_like(q)
        lse = torch.zeros(q.shape[0], q.shape[1], 1, dtype=torch.float32)
        return out, lse
    monkeypatch.setattr(dcp_attention, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score=fake_fia))
    impl.sliding_window = None
    impl.num_heads, impl.num_kv_heads, impl.head_size, impl.scale = 2, 1, 4, 0.5
    metadata.attn_mask = torch.ones(8, 8, dtype=torch.bool)
    q = torch.randn(5, 2, 4); k = torch.randn(12, 1, 4); v = torch.randn(12, 1, 4)
    out, lse = impl._run_mixed_fused_dense_attention(q, k, v, [1, 5], [8, 12], metadata)
    assert tuple(out.shape) == (5, 2, 4) and tuple(lse.shape) == (5, 2, 1)
    assert captured["atten_mask"] is metadata.attn_mask
    assert captured["sparse_mode"] == 3 and "pre_tokens" not in captured
    assert captured["actual_seq_lengths"] == [1, 5] and captured["actual_seq_lengths_kv"] == [8, 12]
    # SWA layer: sparse_mode=4 window also passes metadata.attn_mask.
    impl.sliding_window = 4096
    captured.clear()
    impl._run_mixed_fused_dense_attention(q, k, v, [1, 5], [8, 12], metadata)
    assert captured["atten_mask"] is metadata.attn_mask
    assert captured["sparse_mode"] == 4 and captured["pre_tokens"] == 4095
