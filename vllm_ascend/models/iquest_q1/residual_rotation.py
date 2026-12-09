# SPDX-License-Identifier: Apache-2.0
"""Residual-basis operations for an offline-rotated IQuest-Q1 checkpoint."""

import re
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn


class IQuestResidualBasis(nn.Module):
    def __init__(self, rotation: torch.Tensor, ffn_scales: dict[int, torch.Tensor]):
        super().__init__()
        self.register_buffer("rotation", rotation, persistent=False)
        for layer_idx, scale in ffn_scales.items():
            self.register_buffer(f"ffn_scale_{layer_idx}", scale, persistent=False)

    @classmethod
    def from_checkpoint(cls, model_dir: str, hidden_size: int, layer_count: int, *, required: bool = False):
        # Only a checkpoint whose projections were folded into R1 can use it.
        # A stale auxiliary file must not rotate an ordinary checkpoint.
        if not required:
            return None
        path = Path(model_dir) / "iquest_rotation" / "r1.safetensors"
        if not path.is_file():
            raise ValueError(f"IQuest checkpoint declares iquest_r1=true but the R1 sidecar is missing: {path}")
        with safe_open(path, framework="pt", device="cpu") as file:
            keys = file.keys()
            if "rotation" not in keys:
                raise ValueError(f"Missing IQuest R1 rotation in {path}")
            rotation = file.get_tensor("rotation")
            if rotation.dtype != torch.float32 or rotation.shape != (hidden_size, hidden_size):
                raise ValueError(f"IQuest R1 rotation must be float32[{hidden_size}, {hidden_size}]")
            identity = torch.eye(hidden_size, dtype=torch.float32, device="cpu")
            if not torch.allclose(rotation.T @ rotation, identity, atol=1e-4, rtol=0):
                raise ValueError("IQuest R1 rotation is not orthogonal")
            device = torch.empty(0).device  # vLLM places modules on the worker device during construction.
            ffn_scales = {}
            for key in keys:
                if key == "rotation":
                    continue
                match = re.fullmatch(r"model\.layers\.(0|[1-9][0-9]*)\.feed_forward_norm\.r1_output_scale", key)
                if match is None or int(match[1]) >= layer_count:
                    raise ValueError(f"Unexpected IQuest R1 tensor: {key}")
                scale = file.get_tensor(key)
                if (
                    not scale.is_floating_point()
                    or scale.shape != (hidden_size,)
                    or not torch.all(torch.isfinite(scale) & (scale > 0))
                ):
                    raise ValueError(
                        f"Invalid IQuest R1 multiplier {key}, expected {hidden_size} positive finite values"
                    )
                ffn_scales[int(match[1])] = scale.to(device=device, dtype=torch.float32)
        return cls(rotation.to(device=device), ffn_scales)

    def apply_basis(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() @ self.rotation).to(x.dtype)

    def remove_basis(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() @ self.rotation.T).to(x.dtype)

    def norm(self, x: torch.Tensor, norm: nn.Module, ffn_layer: int | None = None) -> torch.Tensor:
        # Keep the conjugation and the optional rotated-coordinate multiplier in FP32.
        original = x.float() @ self.rotation.T
        inv_rms = torch.rsqrt(original.square().mean(dim=-1, keepdim=True) + norm.variance_epsilon)
        rotated = (original * inv_rms * norm.weight.float()) @ self.rotation
        if ffn_layer is not None:
            scale = getattr(self, f"ffn_scale_{ffn_layer}", None)
            if scale is not None:
                rotated = rotated * scale
        return rotated.to(x.dtype)


def residual_norm(norm: nn.Module, x: torch.Tensor, basis: IQuestResidualBasis | None, ffn_layer: int | None = None):
    if basis is None:
        return norm(x)
    return basis.norm(x, norm, ffn_layer)
