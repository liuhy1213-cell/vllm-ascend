# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for the C8-MXFP8/QFA DCP specialization.

QFA reads the paged shard cache; the DCP path merges per-shard output/LSE
before the sink, derives the shard lengths on device (token interleave == 1)
and divides the sliding window by the DCP size on shard reads.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention import attention_c8_mxfp as mxfp
from vllm_ascend.attention import attention_c8_mxfp_dcp as dcp


def _impl(dcp_size=2, dcp_rank=0, sliding_window=None, pcp_size=1):
    impl = dcp.AscendC8MXFPAttentionDCPImpl.__new__(dcp.AscendC8MXFPAttentionDCPImpl)
    impl.dcp_size = dcp_size
    impl.dcp_rank = dcp_rank
    impl.sliding_window = sliding_window
    impl.pcp_enabled = pcp_size > 1
    return impl


def test_backend_selects_qfa_dcp_classes(monkeypatch):
    monkeypatch.setattr(mxfp, "enable_dcp", lambda: True)
    assert mxfp.AscendC8MXFPAttentionBackend.get_impl_cls() is dcp.AscendC8MXFPAttentionDCPImpl
    assert mxfp.AscendC8MXFPAttentionBackend.get_builder_cls() is dcp.AscendC8MXFPDCPMetadataBuilder

    monkeypatch.setattr(mxfp, "enable_dcp", lambda: False)
    assert mxfp.AscendC8MXFPAttentionBackend.get_impl_cls() is mxfp.AscendC8MXFPAttentionBackendImpl
    assert mxfp.AscendC8MXFPAttentionBackend.get_builder_cls() is mxfp.AscendC8MXFPMetadataBuilder


def test_impl_exposes_dcp_and_lse_contracts():
    assert dcp.AscendC8MXFPAttentionDCPImpl.supports_dcp is True
    assert dcp.AscendC8MXFPAttentionDCPImpl.can_return_lse_for_decode is True


def test_local_dcp_len_under_token_interleave():
    lens = torch.tensor([0, 1, 2, 3, 4, 5])
    assert _impl(dcp_size=2, dcp_rank=0)._local_dcp_len(lens).tolist() == [0, 1, 1, 2, 2, 3]
    assert _impl(dcp_size=2, dcp_rank=1)._local_dcp_len(lens).tolist() == [0, 0, 1, 1, 2, 2]
    assert _impl(dcp_size=4, dcp_rank=3)._local_dcp_len(lens).tolist() == [0, 0, 0, 0, 1, 1]


def test_swa_shard_window_divides_by_dcp():
    impl = _impl(sliding_window=4096, dcp_size=2)
    assert impl._shard_mask_mode(1) == (mxfp.QFA_MASK_MODE_SLIDING_WINDOW, 4096 // 2 - 1, 0)
    assert impl._current_mask_mode() == (mxfp.QFA_MASK_MODE_SLIDING_WINDOW, 4095, 0)

    impl.sliding_window = None
    assert impl._shard_mask_mode(1) == (mxfp.QFA_MASK_MODE_NO_MASK, -1, -1)
    assert impl._shard_mask_mode(4) == (mxfp.QFA_MASK_MODE_CAUSAL, -1, -1)
    assert impl._current_mask_mode() == (mxfp.QFA_MASK_MODE_CAUSAL, -1, -1)


def test_lse_head_major_to_token_major():
    lse = torch.arange(2 * 3, dtype=torch.float32).view(2, 3, 1)
    converted = dcp.AscendC8MXFPAttentionDCPImpl._lse_to_tth(lse)
    assert converted.shape == (3, 2, 1)
    assert converted[0, 0, 0].item() == 0.0
    assert converted[2, 1, 0].item() == 5.0


def test_empty_shard_contribution_is_masked():
    attn_output = torch.ones(3, 2, 2)
    lse = torch.zeros(3, 2, 1)
    cu_seqlens_q = torch.tensor([0, 1, 3])
    local_lens = torch.tensor([0, 3])

    out, out_lse = dcp.AscendC8MXFPAttentionDCPImpl._mask_zero_shards(
        attn_output, lse, cu_seqlens_q, local_lens
    )

    assert torch.count_nonzero(out[0]) == 0
    assert torch.isinf(out_lse[0]).all() and bool((out_lse[0] < 0).all())
    assert torch.equal(out[1:], attn_output[1:])
    assert torch.equal(out_lse[1:], lse[1:])


def test_pcp_is_rejected_before_touching_tensors():
    impl = _impl(pcp_size=2)
    with pytest.raises(NotImplementedError, match="standalone DCP"):
        impl.forward(
            layer=None,
            query=torch.zeros(1),
            key=None,
            value=None,
            kv_cache=(torch.zeros(1),) * 4,
            attn_metadata=SimpleNamespace(),
            output=torch.zeros(1),
        )
