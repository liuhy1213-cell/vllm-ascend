# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import torch
import torch.nn as nn

from vllm_ascend.models.iquest_q1 import model as iquest_model


def test_load_weights_skips_unregistered_remapped_v_cache_scale(monkeypatch):
    v_cache_scale_param = nn.Parameter(torch.zeros(4, dtype=torch.uint8), requires_grad=False)
    fake_model = SimpleNamespace(
        named_parameters=lambda: [("layers.0.self_attn.attn.v_cache_scale", v_cache_scale_param)],
        get_expert_mapping=lambda: [],
        enable_sink_attention=True,
        use_oe_embedding=False,
    )
    monkeypatch.setattr(iquest_model, "is_pp_missing_parameter", lambda name, model: False)

    weights = [
        ("layers.0.self_attn.attn.v_cache_scale", torch.full((4,), 129, dtype=torch.uint8)),
        ("layers.10.self_attn.attn.v_cache_scale", torch.full((4,), 130, dtype=torch.uint8)),
    ]

    loaded = iquest_model.IQuestQ1Model.load_weights(fake_model, weights)

    assert "layers.0.self_attn.attn.v_cache_scale" in loaded
    assert "layers.10.self_attn.attn.v_cache_scale" not in loaded
    assert torch.equal(v_cache_scale_param.data, torch.full((4,), 129, dtype=torch.uint8))
