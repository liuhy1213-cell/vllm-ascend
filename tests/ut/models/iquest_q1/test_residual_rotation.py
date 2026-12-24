# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm_ascend.models.iquest_q1 import model as iquest
from vllm_ascend.models.iquest_q1.residual_rotation import IQuestResidualBasis


def sidecar(directory, rotation, **extra):
    subdir = directory / "iquest_rotation"
    subdir.mkdir(exist_ok=True)
    save_file({"rotation": rotation.contiguous(), **extra}, subdir / "r1.safetensors")


def test_sidecar_validation(tmp_path):
    assert IQuestResidualBasis.from_checkpoint(str(tmp_path), 8, 2) is None
    with pytest.raises(ValueError, match="sidecar is missing"):
        IQuestResidualBasis.from_checkpoint(str(tmp_path), 8, 2, required=True)
    sidecar(tmp_path, torch.ones(8, 8))
    assert IQuestResidualBasis.from_checkpoint(str(tmp_path), 8, 2, required=False) is None
    with pytest.raises(ValueError, match="orthogonal"):
        IQuestResidualBasis.from_checkpoint(str(tmp_path), 8, 2, required=True)
    sidecar(tmp_path, torch.eye(8), **{"model.layers.1.feed_forward_norm.r1_output_scale": torch.zeros(8)})
    with pytest.raises(ValueError, match="multiplier"):
        IQuestResidualBasis.from_checkpoint(str(tmp_path), 8, 2, required=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_two_pp_stages_keep_target_and_draft_output_in_original_basis(dtype, monkeypatch, tmp_path):
    gen = torch.Generator().manual_seed(27)
    width = 16
    rotation = torch.linalg.qr(torch.randn(width, width, generator=gen)).Q
    gains = torch.linspace(0.7, 1.6, width)
    sidecar(tmp_path, rotation, **{"model.layers.1.feed_forward_norm.r1_output_scale": gains})
    basis = IQuestResidualBasis.from_checkpoint(str(tmp_path), width, 2, required=True)
    pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=False)
    monkeypatch.setattr(iquest, "get_pp_group", lambda: pp_group)
    norms = [torch.randn(width, generator=gen).to(dtype) for _ in range(8)]
    matrices = [torch.randn(width, width, generator=gen).div(4).to(dtype) for _ in range(4)]

    class RMS(nn.Module):
        variance_epsilon = 1e-6

        def __init__(self, gamma):
            super().__init__()
            self.weight = nn.Parameter(gamma)

        def forward(self, x):
            a = x.float()
            return (a * torch.rsqrt(a.square().mean(-1, keepdim=True) + self.variance_epsilon) * self.weight).to(
                x.dtype
            )

    class Attention(nn.Module):
        def __init__(self, matrix):
            super().__init__()
            self.matrix = matrix

        def forward(self, *, hidden_states, **kwargs):
            return hidden_states @ self.matrix

    def rotated_layer(i):
        layer = iquest.IQuestQ1DecoderLayer.__new__(iquest.IQuestQ1DecoderLayer)
        nn.Module.__init__(layer)
        layer.use_sequence_parallel = False
        layer.layer_idx = i
        layer.use_sandwich_norm = i == 0
        layer.attn_out_scale, layer.ffn_out_scale = 0.8, 1.2
        layer.attention_norm, layer.attn_out_norm, layer.feed_forward_norm, layer.ffn_out_norm = (
            RMS(gamma) for gamma in norms[i * 4 : i * 4 + 4]
        )
        layer.self_attn = Attention((rotation.T @ matrices[2 * i].float() @ rotation).to(dtype))
        mlp = nn.Linear(width, width, bias=False, dtype=dtype)
        transformed = rotation.T @ matrices[2 * i + 1].float() @ rotation
        if i == 1:
            transformed = transformed / gains[:, None]
        mlp.weight.data.copy_(transformed.T)
        layer.mlp = mlp
        return layer

    final_norm = RMS(torch.randn(width, generator=gen).to(dtype))
    embedding = torch.randn(6, width, generator=gen).to(dtype)
    positions = torch.arange(6)
    stages = [
        SimpleNamespace(
            residual_basis=basis,
            use_sequence_parallel=False,
            layers=[rotated_layer(0), rotated_layer(1)],
            start_layer=i,
            end_layer=i + 1,
            norm=final_norm,
            embed_input_ids=lambda ids, **kwargs: embedding[ids],
        )
        for i in (0, 1)
    ]
    ref = embedding
    for i in range(2):
        n1, n2, n3, n4 = (RMS(gamma) for gamma in norms[i * 4 : i * 4 + 4])
        normalized = n1(ref)
        h = (ref if i == 0 else normalized) + n2(normalized @ matrices[2 * i]) * 0.8
        out = n3(h) @ matrices[2 * i + 1]
        ref = h + (n4(out) if i == 0 else out) * 1.2
    expected = final_norm(ref)

    first = iquest.IQuestQ1Model.forward(stages[0], positions, positions)
    external = iquest.IQuestQ1Model.forward(stages[0], None, positions, inputs_embeds=embedding)
    torch.testing.assert_close(first["hidden_states"], external["hidden_states"], rtol=0, atol=0)
    pp_group.is_first_rank, pp_group.is_last_rank = False, True
    actual = iquest.IQuestQ1Model.forward(stages[1], None, positions, intermediate_tensors=first)
    relative_error = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert relative_error.item() < (0.04 if dtype == torch.bfloat16 else 1e-5)
