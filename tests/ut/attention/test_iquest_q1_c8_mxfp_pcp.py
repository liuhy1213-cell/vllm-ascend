# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the C8-MXFP (QFA) replicated-cache PCP path.

PCP keeps the KV cache replicated: each rank gathers the rank-local float K/V
with the PCP-expanded slot mapping, quantizes/scatters the gathered rows, and
QFA reads the complete cache for rank-local queries. These tests pin the gate
(backend advertises PCP, DCP still rejected), the gather contract, and the
explicit-slot-mapping scatter used by the gathered batch.
"""

from types import SimpleNamespace

import torch

from vllm_ascend.attention import attention_c8_mxfp as mxfp


def _make_impl(**attrs):
    impl = mxfp.AscendC8MXFPAttentionBackendImpl.__new__(mxfp.AscendC8MXFPAttentionBackendImpl)
    impl.pcp_enabled = False
    impl.is_pcp_decode_sharded = False
    for name, value in attrs.items():
        setattr(impl, name, value)
    return impl


def _metadata(num_actual_tokens, num_padded, num_decode_tokens=0, slot_mapping=None):
    return SimpleNamespace(
        num_actual_tokens=num_actual_tokens,
        pcp_local_num_input_tokens=num_padded,
        num_decode_tokens=num_decode_tokens,
        slot_mapping=slot_mapping if slot_mapping is not None else torch.arange(2 * num_padded),
    )


def test_backend_advertises_pcp_and_selects_dcp_impl(monkeypatch):
    from vllm_ascend.attention.attention_c8_mxfp_dcp import (
        AscendC8MXFPAttentionDCPImpl,
        AscendC8MXFPDCPMetadataBuilder,
    )

    assert mxfp.AscendC8MXFPAttentionBackend.supports_pcp() is True

    monkeypatch.setattr(mxfp, "enable_dcp", lambda: True)
    assert mxfp.AscendC8MXFPAttentionBackend.get_impl_cls() is AscendC8MXFPAttentionDCPImpl
    assert mxfp.AscendC8MXFPAttentionBackend.get_builder_cls() is AscendC8MXFPDCPMetadataBuilder

    monkeypatch.setattr(mxfp, "enable_dcp", lambda: False)
    assert mxfp.AscendC8MXFPAttentionBackend.get_impl_cls() is mxfp.AscendC8MXFPAttentionBackendImpl
    assert mxfp.AscendC8MXFPAttentionBackend.get_builder_cls() is mxfp.AscendC8MXFPMetadataBuilder


def test_prepare_cache_inputs_without_pcp_returns_local_rows():
    impl = _make_impl(pcp_enabled=False)
    key = torch.arange(4 * 2 * 3, dtype=torch.float32).view(4, 2, 3)
    value = key + 1
    metadata = _metadata(num_actual_tokens=2, num_padded=4)

    cache_key, cache_value, slots = impl._prepare_cache_inputs(key, value, metadata)

    assert slots is None
    assert torch.equal(cache_key, key[:2])
    assert torch.equal(cache_value, value[:2])


def test_prepare_cache_inputs_with_pcp_pads_and_gathers(monkeypatch):
    seen = {}

    def fake_gather(tensors, slot_mapping, num_decode_tokens):
        seen["rows"] = tensors[0].shape[0]
        seen["num_decode_tokens"] = num_decode_tokens
        seen["local_key"] = tensors[0].clone()
        pcp_size = 2
        return (
            tuple(tensor.repeat(pcp_size, *([1] * (tensor.dim() - 1))) for tensor in tensors),
            slot_mapping[: pcp_size * tensors[0].shape[0]],
        )

    monkeypatch.setattr(mxfp, "_gather_prefill_cache_inputs", fake_gather)

    impl = _make_impl(pcp_enabled=True, is_pcp_decode_sharded=True)
    key = torch.ones(4, 2, 3)
    value = torch.full((4, 2, 3), 2.0)
    metadata = _metadata(num_actual_tokens=2, num_padded=4, num_decode_tokens=2)

    cache_key, cache_value, slots = impl._prepare_cache_inputs(key, value, metadata)

    # Rank-local padded rows go into the collective; the padding tail is zeroed.
    assert seen["rows"] == 4
    assert seen["num_decode_tokens"] == 0  # sharded decode is gathered too
    assert torch.equal(seen["local_key"][:2], key[:2])
    assert torch.equal(seen["local_key"][2:], torch.zeros(2, 2, 3))
    # The gathered batch is what gets quantized and scattered.
    assert cache_key.shape[0] == 8
    assert torch.equal(slots, torch.arange(8))


def test_reshape_and_cache_uses_explicit_gathered_slot_mapping(monkeypatch):
    written = []
    monkeypatch.setattr(
        mxfp,
        "scatter_mxfp_pa_nz_kv_cache",
        lambda qk, qv, kc, vc, slots: written.append(("kv", slots.clone())),
    )
    monkeypatch.setattr(
        mxfp,
        "scatter_mxfp_k_scale_cache",
        lambda ks, ksc, slots: written.append(("kscale", slots.clone())),
    )
    monkeypatch.setattr(mxfp, "notify_kv_cache_written", lambda: None)

    impl = _make_impl()
    gathered_slots = torch.tensor([5, 6, 7])
    impl.reshape_and_cache(
        torch.zeros(3, 2, 3),
        torch.zeros(3, 2, 3),
        torch.zeros(3, 2, 1, 2, dtype=torch.uint8),
        (torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1)),
        SimpleNamespace(slot_mapping=torch.zeros(8, dtype=torch.long)),
        slot_mapping=gathered_slots,
    )

    assert [kind for kind, _ in written] == ["kv", "kscale"]
    for _, slots in written:
        assert torch.equal(slots, gathered_slots)
