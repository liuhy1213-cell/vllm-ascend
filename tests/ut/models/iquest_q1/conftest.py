# SPDX-License-Identifier: Apache-2.0
"""Local fixtures for the IQuest-Q1 CPU unit tests.

The shared ``tests/ut/conftest.py`` mocks ``torch_npu`` only when no NPU is
visible; on an NPU runner the real ops are called with the CPU tensors these
tests build, which raises ``NotImplementedError`` (no CPU kernel). Wrap the two
RMSNorm operators so CPU tensors compute locally and leave NPU tensors to the
real implementation.
"""

import torch
import torch.nn.functional as F
import torch_npu

_orig_rms_norm = getattr(torch_npu, "npu_rms_norm", None)
_orig_add_rms_norm = getattr(torch_npu, "npu_add_rms_norm", None)


def _cpu_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float):
    # Mirror the torch reference the tests use, so exact-equality assertions
    # hold: fp32 accumulation, gamma in fp32, cast back to the input dtype.
    y = F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps).to(x.dtype)
    return y, None


def _cpu_add_rms_norm(x1: torch.Tensor, x2: torch.Tensor, weight: torch.Tensor, eps: float):
    added = x1 + x2
    y, _ = _cpu_rms_norm(added, weight, eps)
    return y, None, added


def _rms_norm(x, weight, eps, *args, **kwargs):
    if isinstance(x, torch.Tensor) and x.device.type == "cpu":
        return _cpu_rms_norm(x, weight, eps)
    return _orig_rms_norm(x, weight, eps, *args, **kwargs)


def _add_rms_norm(x1, x2, weight, eps, *args, **kwargs):
    if isinstance(x1, torch.Tensor) and x1.device.type == "cpu":
        return _cpu_add_rms_norm(x1, x2, weight, eps)
    if _orig_add_rms_norm is None:
        raise NotImplementedError("npu_add_rms_norm is unavailable in this environment")
    return _orig_add_rms_norm(x1, x2, weight, eps, *args, **kwargs)


torch_npu.npu_rms_norm = _rms_norm
torch_npu.npu_add_rms_norm = _add_rms_norm
