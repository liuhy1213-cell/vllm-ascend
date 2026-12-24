# SPDX-License-Identifier: Apache-2.0
"""NPU kernel tests for the eager exact-FP32-LSE DCP decode fast merge."""

import time
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.dcp import dcp_decode_fast as fast
from vllm_ascend.ops.triton.dcp.dcp_a2a import fused_dcp_lse_combine, pack_dcp_output_lse
from vllm_ascend.ops.triton.sink import sink_apply_triton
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
    row_elems = num_tokens * num_heads * (head_dim + 2)
    send = torch.empty(1, row_elems, dtype=torch.bfloat16, device=output.device)
    args = fast._pack_decode_args(output, lse, send)
    if runner is None:
        fast._pack_dcp_output_fp32_lse_kernel[grid](*args)
    else:
        runner(*args, grid=grid)
    return send


def _combine_one(recv: torch.Tensor, head_dim: int, grid, runner=None):
    world, row_elems = recv.shape
    num_tokens, num_heads = None, None
    # Layout is flat [T*H*D bf16][T*H fp32]; row_elems = T*H*(D+2) so
    # T*H = row_elems // (D + 2) and the caller passes head_dim only.
    total_rows = row_elems // (head_dim + 2)
    num_heads = 12
    num_tokens = total_rows // num_heads
    output = torch.empty(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=recv.device)
    lse = torch.empty(num_tokens, num_heads, 1, dtype=torch.float32, device=recv.device)
    args = fast._combine_decode_args(recv, output, lse)
    if runner is None:
        fast._fused_dcp_lse_combine_fp32_lse_kernel[grid](*args)
    else:
        runner(*args, grid=grid)
    return output, lse


def _combine_one_sink(
    recv: torch.Tensor,
    query: torch.Tensor,
    sink_key: torch.Tensor,
    scale: float,
    num_kv_heads: int,
    grid,
    *,
    fused: bool,
):
    num_tokens, num_heads, head_dim = query.shape
    output = torch.empty(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=recv.device)
    lse = torch.empty(num_tokens, num_heads, 1, dtype=torch.float32, device=recv.device)
    if fused:
        args = fast._combine_decode_args(
            recv,
            output,
            lse,
            query=query,
            sink=sink_key,
            scale=scale,
            num_kv_heads=num_kv_heads,
        )
    else:
        args = fast._combine_decode_args(recv, output, lse)
    fast._fused_dcp_lse_combine_fp32_lse_kernel[grid](*args)
    if not fused:
        sink_apply_triton(query, output, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim)
    return output, lse


def _run_fast_merge(sender_outputs: torch.Tensor, sender_lses: torch.Tensor):
    world, num_tokens, num_heads, head_dim = sender_outputs.shape
    grid = _grid(num_tokens, num_heads)
    send_buffers = [_pack_one(sender_outputs[rank], sender_lses[rank], grid) for rank in range(world)]
    recv = torch.cat(send_buffers, dim=0).contiguous()
    output, lse = _combine_one(recv, head_dim, grid)
    return output, lse


def _run_legacy_merge(sender_outputs: torch.Tensor, sender_lses: torch.Tensor):
    world, num_tokens, num_heads, head_dim = sender_outputs.shape
    legacy_sends = [
        pack_dcp_output_lse(sender_outputs[rank].float(), sender_lses[rank], 1, 1) for rank in range(world)
    ]
    legacy_recv = torch.cat(legacy_sends, dim=0).contiguous()
    legacy = fused_dcp_lse_combine(legacy_recv, head_dim, scatter_dim=1, return_lse=True)
    return legacy[..., :head_dim].to(torch.bfloat16), legacy[..., head_dim:].contiguous()


def _time_us(fn, iterations=200) -> float:
    for _ in range(20):
        fn()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) / iterations * 1e6


def _assert_exact_with_report(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    mismatch = int((actual != expected).sum().item())
    if mismatch:
        diff = (actual.float() - expected.float()).abs()
        finite = torch.isfinite(diff)
        max_diff = float(diff[finite].max().item()) if finite.any() else float("nan")
        raise AssertionError(f"{name}: {mismatch} mismatches, max abs diff {max_diff}")
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("num_tokens", [1, 4, 16])
@torch.inference_mode()
def test_fast_fp32_lse_pack_combine_matches_legacy_and_reference(num_tokens: int) -> None:
    torch.manual_seed(2026 + num_tokens)
    world, num_heads, head_dim = 2, 12, 128
    sender_outputs = torch.randn(
        world, num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE
    )
    sender_lses = (
        torch.randn(world, num_tokens, num_heads, 1, dtype=torch.float32, device=_DEVICE) * 3.0
    )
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
    # Exact transport must reproduce the legacy FP32 pack/combine bit-for-bit.
    _assert_exact_with_report(output, legacy_output, "bf16 output vs legacy")
    _assert_exact_with_report(lse[..., 0], legacy_lse[..., 0], "fp32 lse vs legacy")


@pytest.mark.parametrize("num_tokens", [1, 4, 16])
@torch.inference_mode()
def test_fast_fp32_lse_pack_combine_invalid_lse_and_all_invalid_rows(num_tokens: int) -> None:
    torch.manual_seed(404 + num_tokens)
    world, num_heads, head_dim = 2, 12, 128
    sender_outputs = torch.randn(
        world, num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE
    )
    sender_lses = torch.randn(world, num_tokens, num_heads, 1, dtype=torch.float32, device=_DEVICE)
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
    if num_tokens > 1:
        # Both ranks invalid with different non-finite encodings.
        sender_lses[0, 1, 0, 0] = float("nan")
        sender_lses[1, 1, 0, 0] = float("inf")
        sender_outputs[:, 1, 0] = float("nan")
        # Only rank 1 valid; rank 0 invalid.
        sender_lses[0, 1, 1, 0] = float("-inf")
        sender_lses[1, 1, 1, 0] = 2.5
        sender_outputs[0, 1, 1] = float("nan")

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
    _assert_exact_with_report(output, legacy_output, "invalid bf16 output vs legacy")
    _assert_exact_with_report(lse[..., 0], legacy_lse[..., 0], "invalid fp32 lse vs legacy")


@torch.inference_mode()
def test_fast_fp32_lse_pack_combine_swa_large_finite_lse() -> None:
    torch.manual_seed(505)
    world, num_tokens, num_heads, head_dim = 2, 4, 12, 128
    sender_outputs = torch.randn(
        world, num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE
    )
    # Sliding-window LSEs can be tens of thousands while still being finite;
    # include negative large values and an exact zero.
    sender_lses = torch.full(
        (world, num_tokens, num_heads, 1), 1_500.0, dtype=torch.float32, device=_DEVICE
    )
    sender_lses += torch.arange(world, dtype=torch.float32, device=_DEVICE).view(-1, 1, 1, 1) * 0.25
    sender_lses[1, 1, :, 0] = -1_500.0
    sender_lses[0, 2, :, 0] = 0.0
    sender_lses[0, 3, :, 0] = 1e4 + torch.arange(num_heads, dtype=torch.float32, device=_DEVICE)

    output, lse = _run_fast_merge(sender_outputs, sender_lses)
    legacy_output, legacy_lse = _run_legacy_merge(sender_outputs, sender_lses)
    ref_output = _reference_merge(sender_outputs, sender_lses[..., 0])
    ref_lse = _reference_lse(sender_lses[..., 0])

    assert torch.isfinite(output).all() and torch.isfinite(lse).all()
    assert torch.count_nonzero(output).item() > 0
    torch.testing.assert_close(output, ref_output, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse[..., 0], ref_lse, atol=2e-2, rtol=2e-2)
    _assert_exact_with_report(output, legacy_output, "swa bf16 output vs legacy")
    _assert_exact_with_report(lse[..., 0], legacy_lse[..., 0], "swa fp32 lse vs legacy")


@pytest.mark.parametrize("num_tokens", [1, 4, 64])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
@pytest.mark.parametrize("sink_dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_fused_sink_matches_separate_sink_apply(num_tokens, num_kv_heads, sink_dtype) -> None:
    torch.manual_seed(707 + num_tokens + num_kv_heads)
    world, num_heads, head_dim = 2, 12, 128
    scale = 0.125
    sender_outputs = torch.randn(
        world, num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE
    )
    sender_lses = (
        torch.randn(world, num_tokens, num_heads, 1, dtype=torch.float32, device=_DEVICE) * 4.0 + 2.0
    )
    if num_tokens > 1:
        sender_lses[0, 0, 0, 0] = float("nan")
        sender_outputs[0, 0, 0] = float("nan")
        sender_lses[:, 1, 1, 0] = float("-inf")
        sender_outputs[:, 1, 1] = float("nan")
    query = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    sink_key = torch.randn(num_kv_heads, head_dim, dtype=sink_dtype, device=_DEVICE)

    grid = _grid(num_tokens, num_heads)
    sends = [_pack_one(sender_outputs[r], sender_lses[r], grid) for r in range(world)]
    recv = torch.cat(sends, dim=0).contiguous()

    fused_out, fused_lse = _combine_one_sink(
        recv, query, sink_key, scale, num_kv_heads, grid, fused=True
    )
    separate_out, separate_lse = _combine_one_sink(
        recv, query, sink_key, scale, num_kv_heads, grid, fused=False
    )
    assert fused_out.dtype == torch.bfloat16 and fused_lse.dtype == torch.float32
    assert torch.isfinite(fused_lse).all() or torch.isinf(fused_lse).any()
    assert torch.equal(fused_lse, separate_lse)

    mismatch = int((fused_out != separate_out).sum().item())
    if mismatch:
        diff = (fused_out.float() - separate_out.float()).abs()
        finite = torch.isfinite(diff)
        max_diff = float(diff[finite].max().item()) if finite.any() else float("nan")
        a_ulp = (fused_out.view(torch.int16).to(torch.int32) - separate_out.view(torch.int16).to(torch.int32)).abs()
        max_ulp = int(a_ulp.max().item())
    else:
        max_diff, max_ulp = 0.0, 0
    print(
        f"fused sink parity T={num_tokens} nkv={num_kv_heads} dtype={sink_dtype}: "
        f"mismatches={mismatch} max_abs={max_diff} max_ulp={max_ulp}"
    )
    assert mismatch == 0, (
        f"fused sink differs from separate sink_apply_triton: mismatches={mismatch}, "
        f"max_abs={max_diff}, max_ulp={max_ulp}"
    )


@torch.inference_mode()
def test_cached_runner_matches_normal_launch_and_prints_host_timing() -> None:
    torch.manual_seed(606)
    world, num_tokens, num_heads, head_dim = 2, 1, 12, 128
    grid = _grid(num_tokens, num_heads)
    sender_outputs = torch.randn(
        world, num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE
    )
    sender_lses = torch.randn(world, num_tokens, num_heads, 1, dtype=torch.float32, device=_DEVICE)

    # Pack: normal launch vs cached runner (first call compiles/misses, second
    # call uses the cached CompiledKernel runner).
    normal_sends = [_pack_one(sender_outputs[r], sender_lses[r], grid) for r in range(world)]
    normal_recv = torch.cat(normal_sends, dim=0).contiguous()

    row_elems = num_tokens * num_heads * (head_dim + 2)
    send = torch.empty(1, row_elems, dtype=torch.bfloat16, device=_DEVICE)
    pack_args = fast._pack_decode_args(sender_outputs[0], sender_lses[0], send)
    pack_runner = fast.CachedTritonRunner(fast._pack_dcp_output_fp32_lse_kernel)
    pack_key = (
        fast._pack_static_fingerprint(
            sender_outputs[0], sender_lses[0], send, send.view(torch.float32), pack_args[4:]
        ),
        *fast._pack_tensor_alignments(sender_outputs[0], sender_lses[0]),
    )
    pack_runner(*pack_args, grid=grid, cache_key=pack_key)  # cache miss
    pack_runner(*pack_args, grid=grid, cache_key=pack_key)  # cache hit
    torch.testing.assert_close(send, normal_sends[0], atol=0, rtol=0)
    assert pack_runner.cache_hits == 1

    # Combine: normal launch vs cached runner.
    normal_output, normal_lse = _combine_one(normal_recv, head_dim, grid)
    cached_output = torch.empty(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    cached_lse = torch.empty(num_tokens, num_heads, 1, dtype=torch.float32, device=_DEVICE)
    combine_args = fast._combine_decode_args(normal_recv, cached_output, cached_lse)
    combine_runner = fast.CachedTritonRunner(fast._fused_dcp_lse_combine_fp32_lse_kernel)
    combine_key = (
        fast._combine_static_fingerprint(
            normal_recv, normal_recv.view(torch.float32), cached_output, cached_lse, combine_args
        ),
        *fast._combine_tensor_alignments(cached_output, combine_args[4], combine_args[5]),
    )
    combine_runner(*combine_args, grid=grid, cache_key=combine_key)  # cache miss
    combine_runner(*combine_args, grid=grid, cache_key=combine_key)  # cache hit
    torch.testing.assert_close(cached_output, normal_output, atol=0, rtol=0)
    torch.testing.assert_close(cached_lse, normal_lse, atol=0, rtol=0)
    assert combine_runner.cache_hits == 1

    # Host-side launch timing (device work is tiny; this measures dispatch).
    pack_normal_us = _time_us(lambda: fast._pack_dcp_output_fp32_lse_kernel[grid](*pack_args))
    pack_cached_us = _time_us(lambda: pack_runner(*pack_args, grid=grid, cache_key=pack_key))
    combine_normal_us = _time_us(lambda: fast._fused_dcp_lse_combine_fp32_lse_kernel[grid](*combine_args))
    combine_cached_us = _time_us(lambda: combine_runner(*combine_args, grid=grid, cache_key=combine_key))
    print(
        "DCP decode fast merge host launch (us/call): "
        f"pack normal={pack_normal_us:.2f} cached={pack_cached_us:.2f}; "
        f"combine normal={combine_normal_us:.2f} cached={combine_cached_us:.2f}"
    )
    assert pack_cached_us < pack_normal_us * 1.5
    assert combine_cached_us < combine_normal_us * 1.5


@torch.inference_mode()
def test_odd_head_dim_is_ineligible() -> None:
    assert not fast.FastDcpDecodeMerge.shape_is_eligible(1, 12, 127)
    assert not fast.FastDcpDecodeMerge.shape_is_eligible(1, 12, 129)
    assert fast.FastDcpDecodeMerge.shape_is_eligible(1, 12, 128)
    helper = fast.FastDcpDecodeMerge(
        SimpleNamespace(world_size=2, unique_name="pcp", device_group=object()),
        1,
        object(),
    )
    attn_output = torch.randn(1, 12, 127, dtype=torch.bfloat16, device=_DEVICE)
    lse = torch.randn(1, 12, 1, dtype=torch.float32, device=_DEVICE)
    assert not helper.is_eligible(attn_output, lse)


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("kv_heads", [2, 8])
@pytest.mark.parametrize("num_rows", [640, 4096])
@torch.inference_mode()
def test_prefill_kv_gather_matches_index_select_exactly(idx_dtype, kv_heads, num_rows) -> None:
    torch.manual_seed(808 + kv_heads + num_rows)
    src_rows, head_dim = num_rows * 2 + 17, 128
    key = torch.randn(src_rows, kv_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    value = torch.randn(src_rows, kv_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    indices = torch.randint(0, src_rows, (num_rows,), dtype=idx_dtype, device=_DEVICE)
    # Force duplicates and repeated rows.
    indices[0] = 0
    indices[1] = 0
    indices[-1] = src_rows - 1

    gather = fast.PrefillKVGather()
    result = gather.run(key, value, indices)
    assert result is not None
    k_out, v_out = result
    expected_k = torch.index_select(key, 0, indices)
    expected_v = torch.index_select(value, 0, indices)
    _assert_exact_with_report(k_out, expected_k, "prefill gather k")
    _assert_exact_with_report(v_out, expected_v, "prefill gather v")
    assert k_out.shape == (num_rows, kv_heads, head_dim)
    assert v_out.shape == (num_rows, kv_heads, head_dim)

    iterations = 100 if num_rows <= 640 else 30
    gather_us = _time_us(lambda: gather.run(key, value, indices), iterations=iterations)
    index_select_us = _time_us(
        lambda: (torch.index_select(key, 0, indices), torch.index_select(value, 0, indices)),
        iterations=iterations,
    )
    print(
        f"PrefillKVGather (idx={idx_dtype}, kv_heads={kv_heads}, rows={num_rows}): "
        f"gather={gather_us:.2f} us vs 2x index_select={index_select_us:.2f} us"
    )


@torch.inference_mode()
def test_prefill_kv_gather_rejects_over_budget_rows_and_bytes() -> None:
    kv_heads, head_dim = 8, 128
    src_rows = 9000
    key = torch.randn(src_rows, kv_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    value = torch.randn(src_rows, kv_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    gather = fast.PrefillKVGather()
    # Boundary: 4096 rows (16 MiB K+V) is eligible; one more row is not.
    idx_ok = torch.zeros(fast._MAX_FAST_PREFILL_ROWS_SMALL, dtype=torch.int64, device=_DEVICE)
    idx_over = torch.zeros(fast._MAX_FAST_PREFILL_ROWS_SMALL + 1, dtype=torch.int64, device=_DEVICE)
    assert fast.PrefillKVGather.is_eligible(key, value, idx_ok)
    assert not fast.PrefillKVGather.is_eligible(key, value, idx_over)
    assert gather.run(key, value, idx_over) is None
    # Byte budget at max kv_elems=2048: bf16 4096 rows is exactly 32 MiB
    # (allowed); float32 doubles it to 64 MiB and must be rejected.
    key_wide = torch.randn(4096 + 17, 16, 128, dtype=torch.bfloat16, device=_DEVICE)
    value_wide = torch.randn(4096 + 17, 16, 128, dtype=torch.bfloat16, device=_DEVICE)
    assert fast._MAX_FAST_KV_ELEMS == 2048
    assert fast.PrefillKVGather.is_eligible(key_wide, value_wide, idx_ok)
    key_wide_f32 = key_wide.float()
    value_wide_f32 = value_wide.float()
    assert not fast.PrefillKVGather.is_eligible(key_wide_f32, value_wide_f32, idx_ok)
    assert gather.run(key_wide_f32, value_wide_f32, idx_ok) is None
    # The 32K prefill shape (40,960 rows, 167.8 MiB) is always ineligible.
    key32 = torch.randn(40960, kv_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    value32 = torch.randn(40960, kv_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    idx32 = torch.zeros(40960, dtype=torch.int64, device=_DEVICE)
    assert not fast.PrefillKVGather.is_eligible(key32, value32, idx32)
    assert gather.run(key32, value32, idx32) is None


@pytest.mark.parametrize("num_tokens,expect_cached", [(2, True), (342, False)])
@torch.inference_mode()
def test_fast_sink_apply_view_cache_small_and_large_parity(num_tokens, expect_cached) -> None:
    torch.manual_seed(1010 + num_tokens)
    num_heads, num_kv_heads, head_dim = 12, 2, 128
    scale = 0.125
    query = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    out = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    lse = torch.randn(num_tokens, num_heads, 1, dtype=torch.float32, device=_DEVICE) * 2.0
    sink_key = torch.randn(num_kv_heads, head_dim, dtype=torch.float32, device=_DEVICE)

    ref_out = out.clone()
    sink_apply_triton(query, ref_out, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim)

    launcher = fast.FastSinkApply()
    assert launcher.apply(query, out, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim)
    _assert_exact_with_report(out, ref_out, "fast sink apply output")
    if expect_cached:
        assert num_tokens * num_heads <= fast._SINK_VIEW_CACHE_MAX_ROWS
        assert launcher._query_source is query and launcher._out_source is out and launcher._lse_source is lse
    else:
        assert num_tokens * num_heads > fast._SINK_VIEW_CACHE_MAX_ROWS
        assert launcher._query_source is None and launcher._q2d is None
        assert launcher._out_source is None and launcher._out2d is None
        assert launcher._lse_source is None and launcher._lse2d is None


@pytest.mark.parametrize("num_tokens", [1, 4])
@pytest.mark.parametrize("sparse_mode", [0, 4])
@pytest.mark.parametrize("kv_len", [512, 4096])
@torch.inference_mode()
def test_fia_out_direct_write_matches_pack_fp32_lse(num_tokens, sparse_mode, kv_len) -> None:
    """FIA .out writing into workspace send views matches non-out + pack bitwise."""
    import torch_npu

    from vllm_ascend.models.iquest_q1 import attention_dcp

    torch.manual_seed(3100 + num_tokens + sparse_mode + kv_len)
    num_heads, num_kv_heads, head_dim, block_size = 12, 2, 128, 128
    nblocks = max(1, (kv_len + num_tokens + block_size - 1) // block_size) + 1
    key = torch.randn(nblocks, block_size, num_kv_heads * head_dim, dtype=torch.bfloat16, device=_DEVICE)
    value = torch.randn(nblocks, block_size, num_kv_heads * head_dim, dtype=torch.bfloat16, device=_DEVICE)
    block_table = torch.arange(nblocks, dtype=torch.int32, device=_DEVICE).view(1, -1).expand(num_tokens, -1).contiguous()
    mask = torch.triu(torch.ones(2048, 2048), diagonal=1).to(torch.int8).to(_DEVICE)
    query = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    query_lens = list(range(1, num_tokens + 1))
    kv_lens = [kv_len + i for i in range(num_tokens)]
    kwargs = dict(
        num_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        input_layout="TND",
        atten_mask=mask if sparse_mode == 4 else None,
        scale=0.125,
        antiquant_mode=0,
        antiquant_scale=None,
        softmax_lse_flag=True,
        actual_seq_lengths=query_lens,
        actual_seq_lengths_kv=kv_lens,
        block_table=block_table,
        block_size=block_size,
        inner_precise=1,
        sparse_mode=sparse_mode,
    )
    if sparse_mode == 4:
        kwargs.update(pre_tokens=2047, next_tokens=0)

    ref_out, ref_lse = torch_npu.npu_fused_infer_attention_score(query, key, value, **kwargs)
    grid = _grid(num_tokens, num_heads)
    ref_send = _pack_one(ref_out, ref_lse, grid)

    helper = fast.FastDcpDecodeMerge(
        SimpleNamespace(world_size=2, unique_name="pcp", device_group=object()),
        1,
        object(),
    )
    ws = helper.prepare_attention_destination(
        num_tokens,
        num_heads,
        head_dim,
        torch.bfloat16,
        torch.float32,
        query.device,
        capturing=False,
        compiling=False,
    )
    assert ws is not None and ws.direct_views_ok
    assert ws.send_lse_view.data_ptr() == ws.send_out_view.data_ptr() + (
        num_tokens * num_heads * head_dim * 2
    )
    workspace = torch_npu._npu_fused_infer_attention_score_get_max_workspace(query, key, value, **kwargs)
    torch_npu.npu_fused_infer_attention_score.out(
        query,
        key,
        value,
        **kwargs,
        workspace=workspace,
        out=[ws.send_out_view, ws.send_lse_view],
    )
    torch.npu.synchronize()
    _assert_exact_with_report(ws.send_out_view, ref_out, "direct FIA out")
    _assert_exact_with_report(ws.send_lse_view, ref_lse, "direct FIA lse")
    # Compare raw 16-bit payload words: the trailing block is FP32 bit-packed
    # into bf16 slots, so elementwise bf16 NaN semantics do not apply.
    _assert_exact_with_report(
        ws.send.view(torch.int16), ref_send.view(torch.int16), "direct flat send payload"
    )


@pytest.mark.parametrize("sliding_window", [None, 4096])
@torch.inference_mode()
def test_fia_v2_prefill_dense_matches_v1_multi_segment(sliding_window) -> None:
    """FIA v2 dense .out matches v1 dense bitwise on cumulative multi-segment lengths."""
    import torch_npu

    from vllm_ascend.models.iquest_q1 import attention_dcp

    torch.manual_seed(3200 + (sliding_window or 0))
    num_heads, num_kv_heads, head_dim = 12, 2, 128
    query_lens = [256, 512, 768]
    kv_lens = [640, 1280, 1920]
    q, kv_rows = query_lens[-1], kv_lens[-1]
    query = torch.randn(q, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    key = torch.randn(kv_rows, num_kv_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    value = torch.randn(kv_rows, num_kv_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    mask = torch.triu(torch.ones(2048, 2048), diagonal=1).to(torch.int8).to(_DEVICE)
    v1_kwargs = dict(
        num_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        input_layout="TND",
        scale=0.125,
        antiquant_mode=0,
        antiquant_scale=None,
        softmax_lse_flag=True,
        actual_seq_lengths=query_lens,
        actual_seq_lengths_kv=kv_lens,
    )
    if sliding_window is None:
        v1_kwargs.update(atten_mask=mask, sparse_mode=3, pre_tokens=2147483647, next_tokens=0)
    else:
        v1_kwargs.update(atten_mask=mask, sparse_mode=4, pre_tokens=sliding_window - 1, next_tokens=0)
    v2_kwargs = attention_dcp.IQuestQ1AscendAttentionDCPImpl._compose_prefill_fia_v2_kwargs(v1_kwargs)
    assert v2_kwargs is not None
    assert v2_kwargs["num_query_heads"] == num_heads
    assert v2_kwargs["actual_seq_qlen"] == query_lens
    assert v2_kwargs["actual_seq_kvlen"] == kv_lens
    assert v2_kwargs["return_softmax_lse"] is True

    v1_out, v1_lse = torch_npu.npu_fused_infer_attention_score(query, key, value, **v1_kwargs)
    out = torch.empty(q, num_heads, head_dim, dtype=torch.bfloat16, device=_DEVICE)
    lse = torch.empty(q, num_heads, 1, dtype=torch.float32, device=_DEVICE)
    workspace = torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(query, key, value, **v2_kwargs)
    torch_npu.npu_fused_infer_attention_score_v2.out(
        query, key, value, **v2_kwargs, workspace=workspace, out=[out, lse]
    )
    torch.npu.synchronize()
    _assert_exact_with_report(out, v1_out, "v2 prefill out vs v1")
    _assert_exact_with_report(lse, v1_lse, "v2 prefill lse vs v1")
