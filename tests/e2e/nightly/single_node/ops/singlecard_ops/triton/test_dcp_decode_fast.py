# SPDX-License-Identifier: Apache-2.0
"""NPU kernel tests for the eager BF16/LSE4 DCP decode fast merge."""

import time

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.dcp import dcp_decode_fast as fast
from vllm_ascend.ops.triton.dcp.dcp_a2a import fused_dcp_lse_combine, pack_dcp_output_lse
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_DEVICE = torch.device("npu")


def _reference_merge(output: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(lse)
    safe_lse = lse.masked_fill(~finite, float("-inf"))
    weights = torch.nan_to_num(torch.softmax(safe_lse, dim=0), nan=0.0)
    safe_output = torch.where(finite.unsqueeze(-1), output.float(), 0.0)
    return (safe_output * weights.unsqueeze(-1)).sum(0).to(output.dtype)


def _reference_lse(lse: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(lse)
    return torch.logsumexp(lse.masked_fill(~finite, float("-inf")), dim=0)


def _grid(num_tokens: int, num_heads: int) -> tuple[int]:
    init_device_properties_triton()
    return (min(num_tokens * num_heads, get_vectorcore_num()),)


def _pack_one(output: torch.Tensor, lse: torch.Tensor, grid, runner=None) -> torch.Tensor:
    num_tokens, num_heads, head_dim = output.shape
    send = torch.empty(1, num_heads, num_tokens, head_dim + 4, dtype=torch.bfloat16, device=output.device)
    args = fast._pack_decode_args(output, lse, send)
    if runner is None:
        fast._pack_dcp_output_lse_kernel[grid](*args)
    else:
        runner(*args, grid=grid)
    return send


def _combine_one(recv: torch.Tensor, head_dim: int, grid, runner=None):
    world, num_heads, num_tokens, _ = recv.shape
    output = torch.empty(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=recv.device)
    lse = torch.empty(num_tokens, num_heads, 1, dtype=torch.float32, device=recv.device)
    args = fast._combine_decode_args(recv, output, lse)
    if runner is None:
        fast._fused_dcp_lse_combine_bf16_lse_kernel[grid](*args)
    else:
        runner(*args, grid=grid)
    return output, lse


def _run_fast_merge(sender_outputs: torch.Tensor, sender_lses: torch.Tensor):
    world, num_tokens, num_heads, head_dim = sender_outputs.shape
    grid = _grid(num_tokens, num_heads)
    send_buffers = [
        _pack_one(sender_outputs[rank], sender_lses[rank], grid) for rank in range(world)
    ]
    recv = torch.cat(send_buffers, dim=0).contiguous()
    output, lse = _combine_one(recv, head_dim, grid)
    return output, lse


def _run_legacy_merge(sender_outputs: torch.Tensor, sender_lses: torch.Tensor):
    world, num_tokens, num_heads, head_dim = sender_outputs.shape
    legacy_sends = [
        pack_dcp_output_lse(sender_outputs[rank].float(), sender_lses[rank], 1, 1)
        for rank in range(world)
    ]
    legacy_recv = torch.cat(legacy_sends, dim=0).contiguous()
    legacy = fused_dcp_lse_combine(legacy_recv, head_dim, scatter_dim=1, return_lse=True)
    return legacy[..., :head_dim], legacy[..., head_dim]


def _time_us(fn, iterations=200) -> float:
    for _ in range(20):
        fn()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) / iterations * 1e6


@pytest.mark.parametrize("num_tokens", [1, 4])
@torch.inference_mode()
def test_fast_bf16_pack_combine_matches_legacy_and_reference(num_tokens: int) -> None:
    torch.manual_seed(2026 + num_tokens)
    world, num_heads, head_dim = 2, 12, 128
    sender_outputs = torch.randn(
        world, num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE
    )
    sender_lses = torch.randn(
        world, num_tokens, num_heads, 1, dtype=torch.float32, device=_DEVICE
    ) * 3.0
    # Make rank 1 clearly dominant or weaker on different rows without making
    # any row invalid, so weights span a realistic range.
    sender_lses[0] += torch.linspace(-8.0, 8.0, num_tokens, device=_DEVICE).view(num_tokens, 1, 1)

    output, lse = _run_fast_merge(sender_outputs, sender_lses)
    legacy_output, legacy_lse = _run_legacy_merge(sender_outputs, sender_lses)
    ref_output = _reference_merge(sender_outputs, sender_lses[..., 0])
    ref_lse = _reference_lse(sender_lses[..., 0])

    assert output.dtype == torch.bfloat16 and output.is_contiguous()
    assert output.shape == (num_tokens, num_heads, head_dim)
    assert lse.dtype == torch.float32 and lse.is_contiguous()
    assert lse.shape == (num_tokens, num_heads, 1)
    assert torch.isfinite(output).all() and torch.isfinite(lse).all()

    torch.testing.assert_close(output, ref_output, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse[..., 0], ref_lse, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(output, legacy_output.to(torch.bfloat16), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse[..., 0], legacy_lse, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("num_tokens", [1, 4])
@torch.inference_mode()
def test_fast_bf16_pack_combine_invalid_lse_and_all_invalid_rows(num_tokens: int) -> None:
    torch.manual_seed(404 + num_tokens)
    world, num_heads, head_dim = 2, 12, 128
    sender_outputs = torch.randn(
        world, num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE
    )
    sender_lses = torch.randn(
        world, num_tokens, num_heads, 1, dtype=torch.float32, device=_DEVICE
    )
    # One row with mixed invalid LSE values and NaNs in the matching outputs.
    sender_lses[0, 0, 0, 0] = float("nan")
    sender_lses[1, 0, 1, 0] = float("inf")
    sender_lses[0, 0, 2, 0] = float("-inf")
    sender_outputs[0, 0, 0] = float("nan")
    sender_outputs[1, 0, 1] = float("nan")
    sender_outputs[0, 0, 2] = float("nan")
    # A fully invalid row (every rank -inf and NaN outputs) must yield zero
    # output and an all-invalid merged LSE of -inf.
    sender_lses[:, 0, 3, 0] = float("-inf")
    sender_outputs[:, 0, 3] = float("nan")

    output, lse = _run_fast_merge(sender_outputs, sender_lses)
    legacy_output, legacy_lse = _run_legacy_merge(sender_outputs, sender_lses)
    ref_output = _reference_merge(sender_outputs, sender_lses[..., 0])
    ref_lse = _reference_lse(sender_lses[..., 0])

    assert torch.isfinite(output[0, 0]).all()
    assert torch.count_nonzero(output[0, 3]) == 0
    assert torch.isinf(lse[0, 3, 0]) and bool(lse[0, 3, 0] < 0)
    assert torch.isfinite(lse[0, 0, 0]) and torch.isfinite(lse[0, 1, 0])
    assert torch.isfinite(lse[0, 2, 0])
    torch.testing.assert_close(output, ref_output, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse[0, 0, 0], ref_lse[0, 0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse[0, 1, 0], ref_lse[0, 1], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse[0, 2, 0], ref_lse[0, 2], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(output, legacy_output.to(torch.bfloat16), atol=2e-2, rtol=2e-2)
    valid = torch.isfinite(ref_lse)
    torch.testing.assert_close(lse[..., 0][valid], legacy_lse[valid], atol=2e-2, rtol=2e-2)


@torch.inference_mode()
def test_fast_bf16_pack_combine_swa_large_finite_lse() -> None:
    torch.manual_seed(505)
    world, num_tokens, num_heads, head_dim = 2, 4, 12, 128
    sender_outputs = torch.randn(
        world, num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE
    )
    # Sliding-window LSEs can be tens of thousands while still being finite;
    # include negative large values and an exact zero.
    sender_lses = torch.full(
        (world, num_tokens, num_heads, 1), 70_000.0, dtype=torch.float32, device=_DEVICE
    )
    sender_lses += torch.arange(world, dtype=torch.float32, device=_DEVICE).view(-1, 1, 1, 1) * 0.25
    sender_lses[1, 1, :, 0] = -65_536.0
    sender_lses[0, 2, :, 0] = 0.0

    output, lse = _run_fast_merge(sender_outputs, sender_lses)
    legacy_output, legacy_lse = _run_legacy_merge(sender_outputs, sender_lses)
    ref_output = _reference_merge(sender_outputs, sender_lses[..., 0])
    ref_lse = _reference_lse(sender_lses[..., 0])

    assert torch.isfinite(output).all() and torch.isfinite(lse).all()
    assert torch.count_nonzero(output).item() > 0
    torch.testing.assert_close(output, ref_output, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse[..., 0], ref_lse, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(output, legacy_output.to(torch.bfloat16), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse[..., 0], legacy_lse, atol=2e-2, rtol=2e-2)


@torch.inference_mode()
def test_cached_runner_matches_normal_launch_and_prints_host_timing() -> None:
    torch.manual_seed(606)
    world, num_tokens, num_heads, head_dim = 2, 1, 12, 128
    grid = _grid(num_tokens, num_heads)
    sender_outputs = torch.randn(
        world, num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE
    )
    sender_lses = torch.randn(
        world, num_tokens, num_heads, 1, dtype=torch.float32, device=_DEVICE
    )

    # Pack: normal launch vs cached runner (first call compiles/misses, second
    # call uses the cached CompiledKernel runner).
    normal_sends = [_pack_one(sender_outputs[r], sender_lses[r], grid) for r in range(world)]
    normal_recv = torch.cat(normal_sends, dim=0).contiguous()

    pack_runner = fast.CachedTritonRunner(fast._pack_dcp_output_lse_kernel)
    cached_send = torch.empty(1, num_heads, num_tokens, head_dim + 4, dtype=torch.bfloat16, device=_DEVICE)
    pack_args = fast._pack_decode_args(sender_outputs[0], sender_lses[0], cached_send)
    pack_key = fast._pack_cache_key(sender_outputs[0], sender_lses[0], cached_send, pack_args)
    pack_runner(*pack_args, grid=grid, cache_key=pack_key)  # cache miss (normal launch)
    pack_runner(*pack_args, grid=grid, cache_key=pack_key)  # cache hit
    torch.testing.assert_close(cached_send, normal_sends[0], atol=0, rtol=0)
    assert pack_runner.cache_hits == 1

    # Combine: normal launch vs cached runner.
    normal_output, normal_lse = _combine_one(normal_recv, head_dim, grid)
    combine_runner = fast.CachedTritonRunner(fast._fused_dcp_lse_combine_bf16_lse_kernel)
    cached_output = torch.empty(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    cached_lse = torch.empty(num_tokens, num_heads, 1, dtype=torch.float32, device=_DEVICE)
    combine_args = fast._combine_decode_args(normal_recv, cached_output, cached_lse)
    combine_key = fast._combine_cache_key(normal_recv, cached_output, cached_lse, combine_args)
    combine_runner(*combine_args, grid=grid, cache_key=combine_key)  # cache miss
    combine_runner(*combine_args, grid=grid, cache_key=combine_key)  # cache hit
    torch.testing.assert_close(cached_output, normal_output, atol=0, rtol=0)
    torch.testing.assert_close(cached_lse, normal_lse, atol=0, rtol=0)
    assert combine_runner.cache_hits == 1

    # Host-side launch timing (device work is tiny; this measures dispatch).
    pack_normal_us = _time_us(lambda: fast._pack_dcp_output_lse_kernel[grid](*pack_args))
    pack_cached_us = _time_us(lambda: pack_runner(*pack_args, grid=grid, cache_key=pack_key))
    combine_normal_us = _time_us(
        lambda: fast._fused_dcp_lse_combine_bf16_lse_kernel[grid](*combine_args)
    )
    combine_cached_us = _time_us(
        lambda: combine_runner(*combine_args, grid=grid, cache_key=combine_key)
    )
    print(
        "DCP decode fast merge host launch (us/call): "
        f"pack normal={pack_normal_us:.2f} cached={pack_cached_us:.2f}; "
        f"combine normal={combine_normal_us:.2f} cached={combine_cached_us:.2f}"
    )
    assert pack_cached_us < pack_normal_us * 1.5
    assert combine_cached_us < combine_normal_us * 1.5
