# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the eager IQuest-Q1 DCP decode fast merge."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.triton.dcp import dcp_decode_fast as fast


class _FakeCompiledKernel:
    def __init__(self, launches):
        self._launches = launches

    def __getitem__(self, grid):
        def runner(*args, stream=None):
            self._launches.append((grid, args, stream))

        return runner


class _FakeResult:
    def __init__(self, kernel):
        self._kernel = kernel

    def result(self):
        return self._kernel


class _RecordingJIT:
    """Stand-in for a Triton JITFunction that records both launch paths."""

    def __init__(self, wrap_result=False, raise_in_runner=False):
        self.normal_launches = []
        self.runner_launches = []
        self.wrap_result = wrap_result
        self.raise_in_runner = raise_in_runner

    def __getitem__(self, grid):
        def launch(*args):
            self.normal_launches.append((grid, args))
            compiled = _FakeCompiledKernel(self.runner_launches)
            if self.raise_in_runner:
                original = self.runner_launches

                class _RaisingRunner:
                    def __getitem__(inner_self, runner_grid):
                        def runner(*runner_args, stream=None):
                            original.append((runner_grid, runner_args, stream))
                            raise RuntimeError("cached runner failed")

                        return runner

                compiled = _RaisingRunner()
            return _FakeResult(compiled) if self.wrap_result else compiled

        return launch


class _FakeWork:
    def __init__(self, name="work"):
        self.name = name
        self.wait_calls = 0

    def wait(self):
        self.wait_calls += 1


def _make_pcp_group(world_size=2, base=None):
    device_group = SimpleNamespace() if base is not None else object()
    if base is not None:
        device_group._allgather_base = base
    group = SimpleNamespace(
        world_size=world_size,
        unique_name="pcp_test",
        device_group=device_group,
    )
    group.all_gather = Mock(side_effect=AssertionError("fast path must call dist.all_gather_into_tensor"))
    return group


def _make_fast_inputs(num_tokens=2, num_heads=12, head_dim=128):
    attn_output = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16)
    softmax_lse = torch.randn(num_tokens, num_heads, 1, dtype=torch.float32)
    return attn_output, softmax_lse


def _patch_fast_environment(monkeypatch, *, a5=True, capturing=False, compiling=False):
    monkeypatch.setattr(fast, "is_950", lambda: a5)
    monkeypatch.setattr(fast, "is_graph_capturing", lambda: capturing)
    monkeypatch.setattr(fast, "is_torch_compiling", lambda: compiling)
    monkeypatch.setattr(fast, "_is_npu_device", lambda device: True)
    monkeypatch.setattr(fast, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(fast, "get_vectorcore_num", lambda: 64)


# ---------------------------------------------------------------------------
# CachedTritonRunner
# ---------------------------------------------------------------------------


def test_cached_runner_hit_miss_argument_order_and_no_double_launch(monkeypatch):
    monkeypatch.setattr(fast, "_current_raw_stream", lambda device: 4242)
    jit = _RecordingJIT(wrap_result=True)
    runner = fast.CachedTritonRunner(jit, grid=(2,))
    tensor = torch.empty(2, 3)
    args = (tensor, tensor, 7, False)

    runner(*args)
    assert len(jit.normal_launches) == 1
    assert jit.normal_launches[0][0] == (2, 1, 1)
    assert jit.normal_launches[0][1] == args
    assert jit.runner_launches == []
    assert runner.cache_misses == 1
    assert runner.cache_hits == 0

    # Cache hit: only the cached CompiledKernel runner launches, with the raw
    # stream and the complete positional argument list in exact order.
    runner(*args)
    assert len(jit.normal_launches) == 1
    assert len(jit.runner_launches) == 1
    grid, launched_args, stream = jit.runner_launches[0]
    assert grid == (2, 1, 1)
    assert launched_args == args
    assert stream == 4242
    assert runner.cache_hits == 1
    assert runner.cache_misses == 1


def test_cached_runner_key_covers_grid_shape_scalar_dtype_and_alignment(monkeypatch):
    monkeypatch.setattr(fast, "_current_raw_stream", lambda device: 11)
    jit = _RecordingJIT()
    runner = fast.CachedTritonRunner(jit, grid=(3,))
    base = torch.empty(4, 8, dtype=torch.float32)
    scalar = 16
    runner(base, scalar, False)
    assert len(jit.normal_launches) == 1

    # A distinct tensor with identical metadata shares the specialization.
    same_meta = torch.empty(4, 8, dtype=torch.float32)
    runner(same_meta, scalar, False)
    assert len(jit.normal_launches) == 1
    assert len(jit.runner_launches) == 1

    # Every fingerprint dimension invalidates the cached launcher.
    cases = [
        (torch.empty(4, 8, dtype=torch.float32), 17, False),  # scalar value
        (torch.empty(4, 8, dtype=torch.float32), 16, True),  # constexpr bool
        (torch.empty(4, 8, dtype=torch.float16), 16, False),  # dtype
        (torch.empty(8, 4, dtype=torch.float32), 16, False),  # shape/stride
    ]
    for case_args in cases:
        before = len(jit.normal_launches)
        runner(*case_args)
        assert len(jit.normal_launches) == before + 1

    before = len(jit.normal_launches)
    runner(base, scalar, False, grid=(5,))
    assert len(jit.normal_launches) == before + 1

    # Misaligned pointer is a different specialization and must not reuse the
    # aligned runner.
    unaligned = torch.empty(4 * 8 + 1, dtype=torch.float32)[1:].view(4, 8)
    assert unaligned.data_ptr() % fast._POINTER_ALIGNMENT != base.data_ptr() % fast._POINTER_ALIGNMENT
    before = len(jit.normal_launches)
    runner(unaligned, scalar, False)
    assert len(jit.normal_launches) == before + 1


def test_cached_runner_stream_unavailable_calls_runner_without_stream(monkeypatch):
    monkeypatch.setattr(fast, "_current_raw_stream", lambda device: None)
    jit = _RecordingJIT()
    runner = fast.CachedTritonRunner(jit, grid=(1,))
    args = (torch.empty(1), 3)
    runner(*args)
    runner(*args)
    assert len(jit.normal_launches) == 1
    assert len(jit.runner_launches) == 1
    assert jit.runner_launches[0][2] is None


def test_cached_runner_run_cached_and_cached_runner_api(monkeypatch):
    monkeypatch.setattr(fast, "_current_raw_stream", lambda device: 55)
    jit = _RecordingJIT()
    runner = fast.CachedTritonRunner(jit, grid=(1,))
    args = (torch.empty(1),)
    key = ("custom", 1)
    assert runner.cached_runner(grid=(1,), cache_key=key) is None
    assert runner.run_cached(*args, grid=(1,), cache_key=key) is False

    runner(*args, grid=(1,), cache_key=key)
    assert len(jit.normal_launches) == 1
    assert runner.cached_runner(grid=(1,), cache_key=key) is not None
    assert runner.run_cached(*args, grid=(1,), cache_key=key) is True
    assert len(jit.normal_launches) == 1
    assert len(jit.runner_launches) == 1
    assert jit.runner_launches[0] == ((1, 1, 1), args, 55)


def test_cached_runner_falls_back_to_normal_launch_after_runner_exception(monkeypatch):
    monkeypatch.setattr(fast, "_current_raw_stream", lambda device: 9)
    jit = _RecordingJIT(raise_in_runner=True)
    runner = fast.CachedTritonRunner(jit, grid=(1,))
    args = (torch.empty(1),)

    runner(*args)
    assert len(jit.normal_launches) == 1
    assert len(jit.runner_launches) == 0

    runner(*args)  # cached runner raises, normal launch takes over
    assert len(jit.normal_launches) == 2
    assert len(jit.runner_launches) == 1
    assert runner.fallback_launches == 1

    # The failing specialization stays disabled, so the next call goes
    # straight to the normal launch path.
    runner(*args)
    assert len(jit.normal_launches) == 3
    assert len(jit.runner_launches) == 1


def test_cached_runner_uncacheable_argument_always_uses_normal_launch():
    jit = _RecordingJIT()
    runner = fast.CachedTritonRunner(jit, grid=(1,))
    args = (torch.empty(1), object())
    runner(*args)
    runner(*args)
    assert len(jit.normal_launches) == 2
    assert jit.runner_launches == []
    assert runner.cache_hits == 0
    assert runner.cache_misses == 2


# ---------------------------------------------------------------------------
# FastDcpDecodeMerge eligibility
# ---------------------------------------------------------------------------


def test_flat_layout_math_matches_row_elems():
    for tokens, heads, dim in ((1, 12, 128), (4, 12, 128), (16, 2, 128)):
        assert fast._row_elems(tokens, heads, dim) == tokens * heads * (dim + 2)
        assert fast._row_elems(tokens, heads, dim) % 2 == 0
        assert fast._send_lse_offset(tokens, heads, dim) == tokens * heads * dim // 2


def test_fast_decode_merge_eligible_baseline(monkeypatch):
    _patch_fast_environment(monkeypatch)
    pcp_group = _make_pcp_group(world_size=2)
    helper = fast.FastDcpDecodeMerge(pcp_group, 1, pcp_group.device_group)
    attn_output, lse = _make_fast_inputs(2, 12, 128)

    assert helper.is_eligible(attn_output, lse)
    assert helper.is_eligible(attn_output, lse, scatter_size=1)
    assert not helper.is_eligible(attn_output, lse, scatter_size=2)
    assert not helper.is_eligible(attn_output, lse, capturing=True)
    assert not helper.is_eligible(attn_output, lse, compiling=True)
    # T=1 covers the single-request decode shape.
    one_out, one_lse = _make_fast_inputs(1, 12, 128)
    assert helper.is_eligible(one_out, one_lse)
    # T=16 is the largest fast decode batch.
    max_out, max_lse = _make_fast_inputs(fast._MAX_FAST_DECODE_TOKENS, 12, 128)
    assert helper.is_eligible(max_out, max_lse)


def test_shape_is_eligible_matrix():
    assert fast.FastDcpDecodeMerge.shape_is_eligible(1, 12, 128)
    assert not fast.FastDcpDecodeMerge.shape_is_eligible(0, 12, 128)
    assert not fast.FastDcpDecodeMerge.shape_is_eligible(fast._MAX_FAST_DECODE_TOKENS + 1, 12, 128)
    assert not fast.FastDcpDecodeMerge.shape_is_eligible(1, 0, 128)
    assert not fast.FastDcpDecodeMerge.shape_is_eligible(1, 12, 0)
    assert not fast.FastDcpDecodeMerge.shape_is_eligible(1, 12, 127)
    assert not fast.FastDcpDecodeMerge.shape_is_eligible(1, 12, fast._MAX_FAST_HEAD_DIM + 1)
    assert not fast.FastDcpDecodeMerge.shape_is_eligible(1, 12, 128, torch.float16)
    assert not fast.FastDcpDecodeMerge.shape_is_eligible(1, 12, 128, lse_dtype=torch.float16)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("enabled", False),
        ("dcp_size", 2),
        ("world_size", 1),
        ("device_group", None),
        ("a5", False),
        ("capturing", True),
        ("compiling", True),
        ("token_count", 0),
        ("token_count", fast._MAX_FAST_DECODE_TOKENS + 1),
        ("head_dim", fast._MAX_FAST_HEAD_DIM + 1),
        ("head_dim", 127),
        ("output_dtype", torch.float16),
        ("lse_dtype", torch.float16),
        ("lse_shape", "flat"),
        ("output_layout", "strided"),
        ("lse_layout", "strided"),
        ("device", "mismatch"),
    ],
)
def test_fast_decode_merge_eligibility_matrix(monkeypatch, field, value):
    _patch_fast_environment(
        monkeypatch,
        a5=(value if field == "a5" else True),
        capturing=(value if field == "capturing" else False),
        compiling=(value if field == "compiling" else False),
    )
    enabled = value if field == "enabled" else True
    dcp_size = value if field == "dcp_size" else 1
    world_size = value if field == "world_size" else 2
    pcp_group = _make_pcp_group(world_size=world_size)
    device_group = value if field == "device_group" else pcp_group.device_group
    helper = fast.FastDcpDecodeMerge(pcp_group, dcp_size, device_group, enabled=enabled)

    tokens = 2
    heads = 12
    head_dim = 128
    attn_output, lse = _make_fast_inputs(tokens, heads, head_dim)
    if field == "token_count":
        attn_output, lse = _make_fast_inputs(value, heads, head_dim) if value > 0 else (
            torch.empty(0, heads, head_dim, dtype=torch.bfloat16),
            torch.empty(0, heads, 1, dtype=torch.float32),
        )
    elif field == "head_dim":
        attn_output, lse = _make_fast_inputs(tokens, heads, value)
    elif field == "output_dtype":
        attn_output = attn_output.to(value)
    elif field == "lse_dtype":
        lse = lse.to(value)
    elif field == "lse_shape":
        lse = lse.squeeze(-1)
    elif field == "output_layout":
        attn_output = torch.randn(tokens, heads, head_dim * 2, dtype=torch.bfloat16)[..., ::2]
    elif field == "lse_layout":
        lse = torch.randn(tokens, heads, 2, dtype=torch.float32)[..., :1]
    elif field == "device":
        lse = torch.empty(tokens, heads, 1, dtype=torch.float32, device="meta")

    assert not helper.is_eligible(attn_output, lse)


def test_fast_decode_merge_default_capturing_and_compiling(monkeypatch):
    pcp_group = _make_pcp_group()
    attn_output, lse = _make_fast_inputs()
    monkeypatch.setattr(fast, "is_950", lambda: True)
    monkeypatch.setattr(fast, "_is_npu_device", lambda device: True)

    monkeypatch.setattr(fast, "is_graph_capturing", lambda: True)
    monkeypatch.setattr(fast, "is_torch_compiling", lambda: False)
    helper = fast.FastDcpDecodeMerge(pcp_group, 1, pcp_group.device_group)
    assert not helper.is_eligible(attn_output, lse)

    monkeypatch.setattr(fast, "is_graph_capturing", lambda: False)
    monkeypatch.setattr(fast, "is_torch_compiling", lambda: True)
    assert not helper.is_eligible(attn_output, lse)

    monkeypatch.setattr(fast, "is_torch_compiling", lambda: False)
    assert helper.is_eligible(attn_output, lse)


# ---------------------------------------------------------------------------
# Fused sink eligibility
# ---------------------------------------------------------------------------


def _sink_bundle(num_tokens=2, num_heads=12, num_kv_heads=2, head_dim=128, dtype=torch.bfloat16):
    query = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype)
    sink_key = torch.randn(num_kv_heads, head_dim, dtype=torch.float32)
    return (query, sink_key, 0.125, num_kv_heads)


@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_fused_sink_eligible_baseline(monkeypatch, num_kv_heads):
    monkeypatch.setattr(fast, "_is_npu_device", lambda device: True)
    query, sink_key, scale, nkv = _sink_bundle(num_kv_heads=num_kv_heads)
    assert fast.FastDcpDecodeMerge.fused_sink_eligible(query, sink_key, scale, 12, nkv, 2)
    # bf16/fp16 sink keys are accepted too.
    for dtype in (torch.bfloat16, torch.float16):
        assert fast.FastDcpDecodeMerge.fused_sink_eligible(query, sink_key.to(dtype), scale, 12, nkv, 2)


def test_fused_sink_eligible_rejects_cpu_device(monkeypatch):
    query, sink_key, scale, nkv = _sink_bundle()
    assert not fast.FastDcpDecodeMerge.fused_sink_eligible(query, sink_key, scale, 12, nkv, 2)


@pytest.mark.parametrize(
    "case",
    [
        "non_contiguous_query",
        "non_contiguous_sink",
        "query_dtype",
        "sink_dtype",
        "sink_shape",
        "kv_not_divisor",
        "scale_bool",
        "scale_str",
        "zero_tokens",
        "wrong_heads",
        "wrong_tokens",
        "non_tensor",
        "odd_head_dim",
    ],
)
def test_fused_sink_eligibility_rejections(monkeypatch, case):
    monkeypatch.setattr(fast, "_is_npu_device", lambda device: True)
    query, sink_key, scale, nkv = _sink_bundle()
    num_tokens, num_heads, head_dim = 2, 12, 128
    if case == "non_contiguous_query":
        query = torch.randn(num_tokens, num_heads, head_dim * 2, dtype=torch.bfloat16)[..., ::2]
    elif case == "non_contiguous_sink":
        sink_key = torch.randn(nkv, head_dim * 2, dtype=torch.float32)[..., ::2]
    elif case == "query_dtype":
        query = query.float()
    elif case == "sink_dtype":
        sink_key = sink_key.to(torch.int32)
    elif case == "sink_shape":
        sink_key = torch.randn(nkv, head_dim + 1, dtype=torch.float32)
    elif case == "kv_not_divisor":
        nkv = 5
        sink_key = torch.randn(nkv, head_dim, dtype=torch.float32)
    elif case == "scale_bool":
        scale = True
    elif case == "scale_str":
        scale = "0.1"
    elif case == "zero_tokens":
        query = torch.empty(0, num_heads, head_dim, dtype=torch.bfloat16)
        num_tokens = 0
    elif case == "wrong_heads":
        num_heads = 10
    elif case == "wrong_tokens":
        num_tokens = 3
    elif case == "non_tensor":
        query = object()
    elif case == "odd_head_dim":
        query = torch.randn(num_tokens, num_heads, 127, dtype=torch.bfloat16)
        sink_key = torch.randn(nkv, 127, dtype=torch.float32)
    assert not fast.FastDcpDecodeMerge.fused_sink_eligible(query, sink_key, scale, num_heads, nkv, num_tokens)


# ---------------------------------------------------------------------------
# _CachedAllGather
# ---------------------------------------------------------------------------


def test_cached_all_gather_uses_cached_base_and_reused_options(monkeypatch):
    works = [_FakeWork("a"), _FakeWork("b"), _FakeWork("c")]
    base = Mock(side_effect=works)
    group = SimpleNamespace(_allgather_base=base)
    gather = fast._CachedAllGather(group)
    recv = torch.empty(2, 8, dtype=torch.bfloat16)
    send = torch.empty(1, 8, dtype=torch.bfloat16)

    work = gather.start(recv, send)
    assert work is works[0]
    assert base.call_count == 1
    args = base.call_args[0]
    assert args[0] is recv and args[1] is send
    opts = args[2]
    assert opts.asyncOp is True
    gather.finish(work)
    assert works[0].wait_calls == 1
    assert gather.fallback_calls == 0

    work2 = gather.start(recv, send)
    assert work2 is works[1]
    assert base.call_count == 2
    assert base.call_args[0][2] is opts  # reused options object
    gather.finish(work2)
    assert works[1].wait_calls == 1

    work3 = gather.start(recv, send)
    gather.finish(work3)
    assert len(base.call_args_list) == 3


def test_cached_all_gather_run_is_start_plus_finish():
    work = _FakeWork()
    group = SimpleNamespace(_allgather_base=Mock(return_value=work))
    gather = fast._CachedAllGather(group)
    recv = torch.empty(2, 8)
    send = torch.empty(1, 8)
    gather.run(recv, send)
    assert work.wait_calls == 1


def test_cached_all_gather_fallback_when_base_missing(monkeypatch):
    fallback_work = _FakeWork("fallback")
    calls = []

    def fake_gather(recv, send, group=None, async_op=False):
        calls.append((recv, send, group, async_op))
        return fallback_work

    monkeypatch.setattr(fast.dist, "all_gather_into_tensor", fake_gather)
    group = object()
    gather = fast._CachedAllGather(group)
    recv = torch.empty(2, 8, dtype=torch.bfloat16)
    send = torch.empty(1, 8, dtype=torch.bfloat16)
    work = gather.start(recv, send)
    assert work is fallback_work
    assert calls == [(recv, send, group, True)]
    gather.finish(work)
    assert fallback_work.wait_calls == 1
    assert gather.fallback_calls == 1


def test_cached_all_gather_fallback_on_base_exception_no_double_collective(monkeypatch):
    fallback_works = [_FakeWork("f1"), _FakeWork("f2")]
    base = Mock(side_effect=RuntimeError("unsupported"))
    group = SimpleNamespace(_allgather_base=base)
    dist_calls = []

    def fake_gather(recv, send, group=None, async_op=False):
        dist_calls.append((recv, send, group, async_op))
        return fallback_works[len(dist_calls) - 1]

    monkeypatch.setattr(fast.dist, "all_gather_into_tensor", fake_gather)
    gather = fast._CachedAllGather(group)
    recv = torch.empty(2, 8, dtype=torch.bfloat16)
    send = torch.empty(1, 8, dtype=torch.bfloat16)

    work = gather.start(recv, send)
    assert base.call_count == 1
    assert len(dist_calls) == 1  # a single collective, not a retried double
    gather.finish(work)
    assert fallback_works[0].wait_calls == 1

    # The failed private entrypoint stays invalidated.
    work2 = gather.start(recv, send)
    assert base.call_count == 1
    assert len(dist_calls) == 2
    gather.finish(work2)
    assert fallback_works[1].wait_calls == 1


# ---------------------------------------------------------------------------
# PrefillKVGather
# ---------------------------------------------------------------------------


def _patch_prefill_env(monkeypatch, *, a5=True, cores=64):
    monkeypatch.setattr(fast, "_is_npu_device", lambda device: True)
    monkeypatch.setattr(fast, "is_950", lambda: a5)
    monkeypatch.setattr(fast, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(fast, "get_vectorcore_num", lambda: cores)


def _prefill_inputs(num_rows=6, src_rows=8, kv_heads=2, head_dim=128, idx_dtype=torch.int64):
    key = torch.randn(src_rows, kv_heads, head_dim, dtype=torch.bfloat16)
    value = torch.randn(src_rows, kv_heads, head_dim, dtype=torch.bfloat16)
    indices = torch.tensor([0, 2, 5, 1, 3, 2], dtype=idx_dtype)[:num_rows]
    return key, value, indices


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_prefill_kv_gather_argument_parity_and_reuse(monkeypatch, idx_dtype):
    _patch_prefill_env(monkeypatch)
    monkeypatch.setattr(fast, "_current_raw_stream", lambda device: 9090)
    kernel = _RecordingJIT()
    monkeypatch.setattr(fast, "_gather_kv_rows_kernel", kernel)
    key, value, indices = _prefill_inputs(idx_dtype=idx_dtype)
    gather = fast.PrefillKVGather()

    result = gather.run(key, value, indices)
    assert result is not None
    k_out, v_out = result
    num_rows, kv_elems = 6, 2 * 128
    assert k_out.shape == (6, 2, 128) and v_out.shape == (6, 2, 128)
    assert k_out.dtype == torch.bfloat16 and v_out.dtype == torch.bfloat16
    assert k_out.is_contiguous() and v_out.is_contiguous()
    assert k_out.data_ptr() != v_out.data_ptr()

    assert len(kernel.normal_launches) == 1
    grid, args = kernel.normal_launches[0]
    block_elems = fast._next_power_of_2(kv_elems)
    expected_grid = (min(num_rows, 64), 1, 1)
    assert grid == expected_grid
    assert len(args) == 8
    assert args[0] is key and args[1] is value
    assert args[2] is k_out and args[3] is v_out
    assert args[4] is indices
    assert args[5:] == (num_rows, kv_elems, block_elems)

    # Second call reuses the cached specialization once the layout is stable.
    result2 = gather.run(key, value, indices)
    assert result2 is not None
    assert len(gather._runner._runners) == 1
    assert gather._runner.cache_misses == 1
    assert len(kernel.normal_launches) == 1
    assert len(kernel.runner_launches) == 1


@pytest.mark.parametrize(
    "case",
    [
        "non_contiguous_key",
        "non_contiguous_value",
        "non_contiguous_indices",
        "bad_indices_dtype",
        "indices_2d",
        "shape_mismatch",
        "dtype_mismatch",
        "zero_rows",
        "zero_src_rows",
        "kv_elems_bound",
        "row_bound",
        "row_small_bound",
        "kv_bytes_bound",
        "total_elems_bound",
        "not_a5",
        "non_tensor",
    ],
)
def test_prefill_kv_gather_rejections(monkeypatch, case):
    _patch_prefill_env(monkeypatch)
    key, value, indices = _prefill_inputs()
    if case == "non_contiguous_key":
        key = torch.randn(8, 2, 256, dtype=torch.bfloat16)[..., ::2]
    elif case == "non_contiguous_value":
        value = torch.randn(8, 2, 256, dtype=torch.bfloat16)[..., ::2]
    elif case == "non_contiguous_indices":
        indices = torch.arange(12, dtype=torch.int64)[::2]
        assert not indices.is_contiguous()
    elif case == "bad_indices_dtype":
        indices = indices.to(torch.float32)
    elif case == "indices_2d":
        indices = indices.view(2, 3)
    elif case == "shape_mismatch":
        value = torch.randn(7, 2, 128, dtype=torch.bfloat16)
    elif case == "dtype_mismatch":
        value = value.float()
    elif case == "zero_rows":
        indices = torch.empty(0, dtype=torch.int64)
    elif case == "zero_src_rows":
        key = torch.empty(0, 2, 128, dtype=torch.bfloat16)
        value = torch.empty(0, 2, 128, dtype=torch.bfloat16)
    elif case == "kv_elems_bound":
        monkeypatch.setattr(fast, "_MAX_FAST_KV_ELEMS", 16)
    elif case == "row_bound":
        monkeypatch.setattr(fast, "_MAX_FAST_PREFILL_ROWS", 3)
    elif case == "row_small_bound":
        monkeypatch.setattr(fast, "_MAX_FAST_PREFILL_ROWS_SMALL", 3)
    elif case == "kv_bytes_bound":
        monkeypatch.setattr(fast, "_MAX_FAST_PREFILL_KV_BYTES", 100)
    elif case == "total_elems_bound":
        monkeypatch.setattr(fast, "_MAX_FAST_KV_TOTAL_ELEMS", 100)
    elif case == "not_a5":
        monkeypatch.setattr(fast, "is_950", lambda: False)
    elif case == "non_tensor":
        key = object()
    assert not fast.PrefillKVGather.is_eligible(key, value, indices)
    gather = fast.PrefillKVGather()
    assert gather.run(key, value, indices) is None


def test_prefill_kv_gather_rejects_cpu_device_without_patching(monkeypatch):
    monkeypatch.setattr(fast, "is_950", lambda: True)
    key = torch.randn(4, 2, 16, dtype=torch.bfloat16)
    value = torch.randn(4, 2, 16, dtype=torch.bfloat16)
    indices = torch.tensor([0, 1], dtype=torch.int64)
    assert not fast.PrefillKVGather.is_eligible(key, value, indices)
    assert fast.PrefillKVGather().run(key, value, indices) is None


def test_prefill_kv_gather_small_row_and_kv_byte_budget_boundaries(monkeypatch):
    _patch_prefill_env(monkeypatch)
    monkeypatch.setattr(fast, "_current_raw_stream", lambda device: 9090)
    kernel = _RecordingJIT()
    monkeypatch.setattr(fast, "_gather_kv_rows_kernel", kernel)
    assert fast._MAX_FAST_PREFILL_ROWS_SMALL == 4096
    assert fast._MAX_FAST_PREFILL_KV_BYTES == 32 * 1024 * 1024

    # 4096 rows * (8 * 128 elems) * 2 bytes * 2 (K+V) = 16 MiB: allowed.
    key = torch.randn(8192, 8, 128, dtype=torch.bfloat16)
    value = torch.randn(8192, 8, 128, dtype=torch.bfloat16)
    idx_ok = torch.zeros(4096, dtype=torch.int64)
    idx_over = torch.zeros(4097, dtype=torch.int64)
    assert fast.PrefillKVGather.is_eligible(key, value, idx_ok)
    assert not fast.PrefillKVGather.is_eligible(key, value, idx_over)
    gather = fast.PrefillKVGather()
    assert gather.run(key, value, idx_over) is None
    assert kernel.normal_launches == []

    # Byte budget at max kv_elems=2048: bf16 4096 rows is exactly 32 MiB
    # (allowed); float32 doubles it to 64 MiB and must be rejected.
    key_bf16 = torch.randn(4096, 16, 128, dtype=torch.bfloat16)
    value_bf16 = torch.randn(4096, 16, 128, dtype=torch.bfloat16)
    key_f32 = key_bf16.float()
    value_f32 = value_bf16.float()
    assert fast.PrefillKVGather.is_eligible(key_bf16, value_bf16, idx_ok)
    assert not fast.PrefillKVGather.is_eligible(key_f32, value_f32, idx_ok)
    assert gather.run(key_f32, value_f32, idx_ok) is None
    assert kernel.normal_launches == []


# ---------------------------------------------------------------------------
# FastDcpDecodeMerge merge flow
# ---------------------------------------------------------------------------


def _setup_merge(
    monkeypatch,
    *,
    world_size=2,
    num_tokens=2,
    num_heads=12,
    head_dim=128,
    base=None,
):
    _patch_fast_environment(monkeypatch)
    monkeypatch.setattr(fast, "_current_raw_stream", lambda device: 7070)
    pack_kernel = _RecordingJIT()
    combine_kernel = _RecordingJIT()
    monkeypatch.setattr(fast, "_pack_dcp_output_fp32_lse_kernel", pack_kernel)
    monkeypatch.setattr(fast, "_fused_dcp_lse_combine_fp32_lse_kernel", combine_kernel)
    pcp_group = _make_pcp_group(world_size=world_size, base=base)
    helper = fast.FastDcpDecodeMerge(pcp_group, 1, pcp_group.device_group)
    attn_output, lse = _make_fast_inputs(num_tokens, num_heads, head_dim)
    return helper, pcp_group, pack_kernel, combine_kernel, attn_output, lse


def test_fast_decode_merge_flat_layout_workspace_reuse_and_args(monkeypatch):
    helper, pcp_group, pack_kernel, combine_kernel, attn_output, lse = _setup_merge(monkeypatch)
    gather_calls = []
    works = []

    def fake_gather(recv, send, group=None, async_op=False):
        recv_t = recv
        send_t = send
        work = _FakeWork("gather")
        gathers.append((recv_t, send_t, group, async_op, work))
        return work

    gathers = []
    monkeypatch.setattr(fast.dist, "all_gather_into_tensor", fake_gather)

    num_tokens, num_heads, head_dim = attn_output.shape
    total_rows = num_tokens * num_heads
    row_elems = total_rows * (head_dim + 2)
    result = helper.merge(attn_output, lse, scatter_size=1, capturing=False, compiling=False)
    assert result is not None
    output1, lse1, sink_fused1 = result
    assert sink_fused1 is False

    workspace = next(iter(helper._workspaces.values()))
    assert workspace.output is output1
    assert workspace.lse is lse1
    assert output1.shape == (num_tokens, num_heads, head_dim)
    assert output1.dtype == torch.bfloat16
    assert lse1.shape == (num_tokens, num_heads, 1)
    assert lse1.dtype == torch.float32
    assert workspace.send.shape == (1, row_elems)
    assert workspace.recv.shape == (2, row_elems)
    assert workspace.send.dtype == torch.bfloat16 and workspace.send.is_contiguous()
    assert workspace.recv.dtype == torch.bfloat16 and workspace.recv.is_contiguous()
    assert workspace.send_f32.shape == (1, row_elems // 2)
    assert workspace.send_f32.dtype == torch.float32
    assert workspace.recv_f32.shape == (2, row_elems // 2)
    assert workspace.recv_f32.dtype == torch.float32
    assert workspace.send_f32.data_ptr() == workspace.send.data_ptr()
    assert workspace.recv_f32.data_ptr() == workspace.recv.data_ptr()
    assert workspace.stream_id == 7070
    assert workspace.grid == (min(total_rows, 64), 1, 1)

    assert len(gathers) == 1
    recv, send, group, async_op, work = gathers[0]
    assert recv is workspace.recv
    assert send is workspace.send
    assert group is pcp_group.device_group
    assert async_op is True
    assert work.wait_calls == 1
    pcp_group.all_gather.assert_not_called()

    # Pack kernel positional argument order: flat send + raw fp32 LSE.
    assert len(pack_kernel.normal_launches) == 1
    pack_grid, pack_args = pack_kernel.normal_launches[0]
    assert pack_grid == (min(total_rows, 64), 1, 1)
    expected_pack = (
        attn_output,
        lse,
        workspace.send,
        workspace.send_f32,
        *attn_output.stride(),
        lse.stride(0),
        lse.stride(1),
        fast._send_lse_offset(num_tokens, num_heads, head_dim),
        head_dim,
        num_heads,
        total_rows,
        fast._next_power_of_2(head_dim),
    )
    assert len(pack_args) == len(expected_pack)
    for actual, expected in zip(pack_args, expected_pack):
        if isinstance(expected, torch.Tensor):
            assert actual is expected
        else:
            assert actual == expected

    # Combine kernel positional argument order (no sink variant).
    assert len(combine_kernel.normal_launches) == 1
    combine_grid, combine_args = combine_kernel.normal_launches[0]
    assert combine_grid == (min(total_rows, 64), 1, 1)
    expected_combine = (
        workspace.recv,
        workspace.recv_f32,
        workspace.output,
        workspace.lse,
        workspace.recv,
        workspace.recv,
        0.0,
        workspace.recv.stride(0),
        workspace.recv_f32.stride(0),
        fast._send_lse_offset(num_tokens, num_heads, head_dim),
        *workspace.output.stride(),
        workspace.lse.stride(0),
        workspace.lse.stride(1),
        head_dim,
        num_heads,
        1,
        total_rows,
        2,
        fast._next_power_of_2(head_dim),
        False,
        False,
        1,
    )
    assert len(combine_args) == len(expected_combine)
    for actual, expected in zip(combine_args, expected_combine):
        if isinstance(expected, torch.Tensor):
            assert actual is expected
        else:
            assert actual == expected

    # Second call reuses the workspace and cached launchers: no new normal
    # launch and no new allocation.
    result2 = helper.merge(attn_output, lse, scatter_size=1, capturing=False, compiling=False)
    assert result2 is not None
    output2, lse2, sink_fused2 = result2
    assert output2 is output1 and lse2 is lse1 and sink_fused2 is False
    assert len(helper._workspaces) == 1
    assert len(pack_kernel.normal_launches) == 1
    assert len(combine_kernel.normal_launches) == 1
    assert len(pack_kernel.runner_launches) == 1
    assert len(combine_kernel.runner_launches) == 1
    assert pack_kernel.runner_launches[0][2] == 7070
    assert combine_kernel.runner_launches[0][2] == 7070
    assert len(gathers) == 2
    assert gathers[1][0] is workspace.recv
    assert gathers[1][1] is workspace.send
    assert gathers[1][4].wait_calls == 1

    # A new token count gets a separate workspace and specialization.
    larger_output, larger_lse = _make_fast_inputs(num_tokens + 1, num_heads, head_dim)
    result3 = helper.merge(larger_output, larger_lse, scatter_size=1, capturing=False, compiling=False)
    assert result3 is not None
    assert result3[0] is not output1
    assert len(helper._workspaces) == 2
    assert len(pack_kernel.normal_launches) == 2
    assert len(combine_kernel.normal_launches) == 2


def test_fast_decode_merge_out_destination_strides(monkeypatch):
    helper, pcp_group, pack_kernel, combine_kernel, attn_output, lse = _setup_merge(monkeypatch)
    monkeypatch.setattr(fast.dist, "all_gather_into_tensor", lambda *a, **k: _FakeWork())
    num_tokens, num_heads, head_dim = attn_output.shape
    destination = torch.empty(num_tokens + 3, num_heads, head_dim, dtype=torch.bfloat16)
    out = destination[1 : 1 + num_tokens]
    assert out.is_contiguous()

    output, lse_out, sink_fused = helper.merge(
        attn_output, lse, scatter_size=1, capturing=False, compiling=False, out=out
    )
    assert output is out and sink_fused is False
    assert lse_out is not out
    combine_args = combine_kernel.normal_launches[0][1]
    # output ptr (index 2) and output strides (indices 10..12).
    assert combine_args[2] is out
    assert combine_args[10:13] == out.stride()
    workspace = next(iter(helper._workspaces.values()))
    assert workspace.output is not output

    # An ineligible out (non-contiguous bf16) falls back to workspace output.
    bad_out = torch.empty(num_tokens, num_heads, head_dim * 2, dtype=torch.bfloat16)[..., ::2]
    output2, lse2, _ = helper.merge(
        attn_output, lse, scatter_size=1, capturing=False, compiling=False, out=bad_out
    )
    assert output2 is workspace.output and lse2 is workspace.lse


def test_fast_decode_merge_sink_fused_and_runner_separation(monkeypatch):
    helper, pcp_group, pack_kernel, combine_kernel, attn_output, lse = _setup_merge(monkeypatch)
    monkeypatch.setattr(fast.dist, "all_gather_into_tensor", lambda *a, **k: _FakeWork())
    num_tokens, num_heads, head_dim = attn_output.shape
    query, sink_key, scale, nkv = _sink_bundle(num_tokens, num_heads, 2, head_dim)
    sink = (query, sink_key, scale, nkv)

    output, lse_out, sink_fused = helper.merge(
        attn_output, lse, scatter_size=1, capturing=False, compiling=False, sink=sink
    )
    assert sink_fused is True
    assert output is next(iter(helper._workspaces.values())).output
    assert len(combine_kernel.normal_launches) == 1
    args = combine_kernel.normal_launches[0][1]
    assert args[4] is query
    assert args[5] is sink_key
    assert args[6] == scale
    assert args[17] == nkv
    assert args[21:] == (True, False, num_heads // nkv)

    assert helper._combine_runner is None
    assert helper._sink_combine_runner is not None
    sink_runner = helper._sink_combine_runner
    assert sink_runner.cache_misses == 1

    # Non-sink merge uses a separate runner and its own cached specialization.
    output3, lse3, sink_fused3 = helper.merge(
        attn_output, lse, scatter_size=1, capturing=False, compiling=False
    )
    assert sink_fused3 is False and output3 is output and lse3 is lse_out
    assert helper._combine_runner is not None
    assert helper._combine_runner is not sink_runner
    assert helper._combine_runner.cache_misses == 1
    assert len(combine_kernel.normal_launches) == 2

    # Second sink merge hits the sink runner cache directly.
    output4, _, sink_fused4 = helper.merge(
        attn_output, lse, scatter_size=1, capturing=False, compiling=False, sink=sink
    )
    assert sink_fused4 is True and output4 is output
    assert sink_runner.cache_misses == 1
    sink_hits = [
        launch for launch in combine_kernel.runner_launches
    ]
    assert len(sink_hits) >= 1


def test_fast_decode_merge_ineligible_sink_falls_back_without_fusing(monkeypatch):
    helper, pcp_group, pack_kernel, combine_kernel, attn_output, lse = _setup_merge(monkeypatch)
    monkeypatch.setattr(fast.dist, "all_gather_into_tensor", lambda *a, **k: _FakeWork())
    query, sink_key, scale, nkv = _sink_bundle()
    bad_sink = (query.float(), sink_key, scale, nkv)
    result = helper.merge(
        attn_output, lse, scatter_size=1, capturing=False, compiling=False, sink=bad_sink
    )
    assert result is not None
    _, _, sink_fused = result
    assert sink_fused is False
    args = combine_kernel.normal_launches[0][1]
    assert args[4] is not query and args[5] is not sink_key
    assert args[21:] == (False, False, 1)

    # An ineligible shape still returns None before any collective even with sink.
    gather = Mock(side_effect=AssertionError("no collective on eligibility failure"))
    monkeypatch.setattr(fast.dist, "all_gather_into_tensor", gather)
    bad_output = attn_output.float()
    assert helper.merge(bad_output, lse, scatter_size=1, capturing=False, compiling=False, sink=_sink_bundle()) is None
    gather.assert_not_called()


def test_fast_decode_merge_returns_none_before_collective(monkeypatch):
    helper, pcp_group, pack_kernel, combine_kernel, attn_output, lse = _setup_merge(monkeypatch)
    gather = Mock()
    monkeypatch.setattr(fast.dist, "all_gather_into_tensor", gather)

    assert helper.merge(attn_output, lse, scatter_size=2, capturing=False, compiling=False) is None
    assert helper.merge(attn_output, lse, scatter_size=1, capturing=True, compiling=False) is None
    assert helper.merge(attn_output, lse, scatter_size=1, capturing=False, compiling=True) is None
    bad_output = attn_output.float()
    assert helper.merge(bad_output, lse, scatter_size=1, capturing=False, compiling=False) is None

    gather.assert_not_called()
    assert pack_kernel.normal_launches == []
    assert combine_kernel.normal_launches == []
    assert helper._workspaces == {}


def test_fast_decode_merge_prepare_launch_finish_overlap_api(monkeypatch):
    helper, pcp_group, pack_kernel, combine_kernel, attn_output, lse = _setup_merge(monkeypatch)
    gathers = []

    def fake_gather(recv, send, group=None, async_op=False):
        work = _FakeWork("overlap")
        gathers.append((recv, send, group, async_op, work))
        return work

    monkeypatch.setattr(fast.dist, "all_gather_into_tensor", fake_gather)
    query, sink_key, scale, nkv = _sink_bundle()
    sink = (query, sink_key, scale, nkv)

    ws = helper.prepare(attn_output, lse, sink)
    assert ws is not None
    assert len(pack_kernel.normal_launches) == 1
    assert gathers == []
    work = helper.launch_all_gather_workspace(ws)
    assert work is gathers[0][4]
    assert gathers[0][3] is True
    # Nothing waited or combined yet, so overlap can defer finish.
    assert work.wait_calls == 0
    assert combine_kernel.normal_launches == []

    output, lse_out, sink_fused = helper.finish_workspace(ws, sink=sink, out=None)
    assert sink_fused is True
    assert work.wait_calls == 1
    assert len(combine_kernel.normal_launches) == 1
    assert output is ws.output and lse_out is ws.lse

    # prepare() rejects ineligible inputs before any collective or pack.
    assert helper.prepare(attn_output.float(), lse) is None
    assert len(gathers) == 1
    assert len(pack_kernel.normal_launches) == 1


def test_fast_decode_merge_grid_and_device_props_cached_once(monkeypatch):
    _patch_fast_environment(monkeypatch)
    monkeypatch.setattr(fast, "_current_raw_stream", lambda device: 7070)
    init_calls = []
    core_calls = []
    monkeypatch.setattr(fast, "init_device_properties_triton", lambda: init_calls.append(1))
    monkeypatch.setattr(fast, "get_vectorcore_num", lambda: core_calls.append(1) or 64)
    pack_kernel = _RecordingJIT()
    combine_kernel = _RecordingJIT()
    monkeypatch.setattr(fast, "_pack_dcp_output_fp32_lse_kernel", pack_kernel)
    monkeypatch.setattr(fast, "_fused_dcp_lse_combine_fp32_lse_kernel", combine_kernel)
    monkeypatch.setattr(fast.dist, "all_gather_into_tensor", lambda *a, **k: _FakeWork())
    pcp_group = _make_pcp_group()
    helper = fast.FastDcpDecodeMerge(pcp_group, 1, pcp_group.device_group)
    attn_output, lse = _make_fast_inputs(2, 12, 128)

    helper.merge(attn_output, lse, scatter_size=1, capturing=False, compiling=False)
    helper.merge(attn_output, lse, scatter_size=1, capturing=False, compiling=False)
    other_out, other_lse = _make_fast_inputs(1, 12, 128)
    helper.merge(other_out, other_lse, scatter_size=1, capturing=False, compiling=False)
    assert len(init_calls) == 1
    assert len(core_calls) == 1


def test_fast_decode_merge_a5_gate_and_disabled_flag(monkeypatch):
    pcp_group = _make_pcp_group()
    attn_output, lse = _make_fast_inputs()
    monkeypatch.setattr(fast, "_is_npu_device", lambda device: True)
    monkeypatch.setattr(fast, "is_graph_capturing", lambda: False)
    monkeypatch.setattr(fast, "is_torch_compiling", lambda: False)
    monkeypatch.setattr(fast, "is_950", lambda: False)
    helper = fast.FastDcpDecodeMerge(pcp_group, 1, pcp_group.device_group)
    assert not helper.is_eligible(attn_output, lse)

    monkeypatch.setattr(fast, "is_950", lambda: True)
    disabled = fast.FastDcpDecodeMerge(pcp_group, 1, pcp_group.device_group, enabled=False)
    assert not disabled.is_eligible(attn_output, lse)


# ---------------------------------------------------------------------------
# FastSinkApply
# ---------------------------------------------------------------------------


def _setup_sink(monkeypatch, *, num_tokens=2, num_heads=12, num_kv_heads=2, head_dim=128):
    monkeypatch.setattr(fast, "_is_npu_device", lambda device: True)
    monkeypatch.setattr(fast, "_current_raw_stream", lambda device: 8080)
    sink_kernel = _RecordingJIT()
    monkeypatch.setattr(fast, "_triton_sink_apply", sink_kernel)
    query = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16)
    attn_output = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16)
    lse = torch.randn(num_tokens, num_heads, 1, dtype=torch.float32)
    sink_key = torch.randn(num_kv_heads, head_dim, dtype=torch.float32)
    return sink_kernel, query, attn_output, lse, sink_key


@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_fast_sink_launcher_argument_parity_and_reuse(monkeypatch, num_kv_heads):
    sink_kernel, query, attn_output, lse, sink_key = _setup_sink(
        monkeypatch, num_kv_heads=num_kv_heads
    )
    launcher = fast.FastSinkApply()
    num_tokens, num_heads, head_dim = query.shape
    scale = 0.125
    assert launcher.apply(
        query, attn_output, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim
    )
    assert len(sink_kernel.normal_launches) == 1
    grid, args = sink_kernel.normal_launches[0]
    num_rows = num_tokens * num_heads
    assert grid == (fast.triton.cdiv(num_rows, fast._SINK_BLOCK_ROWS), 1, 1)
    assert len(args) == 11
    q2d, out2d, sink_arg, lse2d, scale_arg, rows_arg = args[:6]
    assert q2d.shape == (num_rows, head_dim) and q2d.is_contiguous()
    assert out2d.shape == (num_rows, head_dim) and out2d.is_contiguous()
    assert q2d.data_ptr() == query.data_ptr()
    assert out2d.data_ptr() == attn_output.data_ptr()
    assert sink_arg is sink_key
    assert lse2d.shape == (num_tokens, num_heads) and lse2d.is_contiguous()
    assert lse2d.data_ptr() == lse.data_ptr()
    assert scale_arg == scale and rows_arg == num_rows
    assert args[6:] == (
        num_heads,
        num_heads // num_kv_heads,
        head_dim,
        fast._SINK_BLOCK_ROWS,
        num_kv_heads == 1,
    )

    # Second call runs through the cached CompiledKernel runner only.
    assert launcher.apply(
        query, attn_output, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim
    )
    assert len(sink_kernel.normal_launches) == 1
    assert len(sink_kernel.runner_launches) == 1
    assert sink_kernel.runner_launches[0][2] == 8080


@pytest.mark.parametrize(
    "case",
    [
        "non_contiguous_query",
        "non_contiguous_output",
        "non_contiguous_lse",
        "non_contiguous_sink",
        "dtype_mismatch",
        "lse_dtype",
        "kv_not_divisor",
        "lse_shape",
        "zero_tokens",
    ],
)
def test_fast_sink_launcher_rejects_unsupported_inputs(monkeypatch, case):
    sink_kernel, query, attn_output, lse, sink_key = _setup_sink(monkeypatch)
    num_tokens, num_heads, head_dim = query.shape
    num_kv_heads = 2
    scale = 0.125
    if case == "non_contiguous_query":
        query = torch.randn(num_tokens, num_heads, head_dim * 2, dtype=torch.bfloat16)[..., ::2]
    elif case == "non_contiguous_output":
        attn_output = torch.randn(num_tokens, num_heads, head_dim * 2, dtype=torch.bfloat16)[..., ::2]
    elif case == "non_contiguous_lse":
        lse = torch.randn(num_tokens, num_heads, 2, dtype=torch.float32)[..., :1]
    elif case == "non_contiguous_sink":
        sink_key = torch.randn(num_kv_heads, head_dim * 2, dtype=torch.float32)[..., ::2]
    elif case == "dtype_mismatch":
        attn_output = attn_output.to(torch.float16)
    elif case == "lse_dtype":
        lse = lse.to(torch.bfloat16)
    elif case == "kv_not_divisor":
        num_kv_heads = 5
        sink_key = torch.randn(num_kv_heads, head_dim, dtype=torch.float32)
    elif case == "lse_shape":
        lse = torch.randn(num_tokens, num_heads + 1, 1, dtype=torch.float32)
    elif case == "zero_tokens":
        query = torch.empty(0, num_heads, head_dim, dtype=torch.bfloat16)
        attn_output = torch.empty(0, num_heads, head_dim, dtype=torch.bfloat16)
        lse = torch.empty(0, num_heads, 1, dtype=torch.float32)
        num_tokens = 0

    launcher = fast.FastSinkApply()
    assert not launcher.apply(
        query, attn_output, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim
    )
    assert sink_kernel.normal_launches == []
    assert sink_kernel.runner_launches == []


def test_fast_sink_rejects_cpu_tensors_without_patching(monkeypatch):
    monkeypatch.setattr(fast, "_current_raw_stream", lambda device: None)
    sink_kernel = _RecordingJIT()
    monkeypatch.setattr(fast, "_triton_sink_apply", sink_kernel)
    query = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    attn_output = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    lse = torch.randn(2, 4, 1, dtype=torch.float32)
    sink_key = torch.randn(2, 8, dtype=torch.float32)
    launcher = fast.FastSinkApply()
    assert not launcher.apply(query, attn_output, lse, sink_key, 0.5, 2, 4, 2, 8)
    assert sink_kernel.normal_launches == []


def test_fast_sink_eligibility_cached_per_signature(monkeypatch):
    sink_kernel, query, attn_output, lse, sink_key = _setup_sink(monkeypatch)
    launcher = fast.FastSinkApply()
    calls = []
    original = launcher.is_eligible

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    launcher.is_eligible = counting
    assert launcher.apply(query, attn_output, lse, sink_key, 0.125, 2, 12, 2, 128)
    assert launcher.apply(query, attn_output, lse, sink_key, 0.125, 2, 12, 2, 128)
    assert len(calls) == 1

    # Shape change invalidates the cached eligibility.
    _, q2, o2, l2, s2 = _setup_sink(monkeypatch, num_tokens=1)
    assert launcher.apply(q2, o2, l2, s2, 0.125, 1, 12, 2, 128)
    assert len(calls) == 2

    # Ineligible input is also cached and never launches.
    bad = query.float()
    assert not launcher.apply(bad, attn_output, lse, sink_key, 0.125, 2, 12, 2, 128)
    assert not launcher.apply(bad, attn_output, lse, sink_key, 0.125, 2, 12, 2, 128)
    assert len(calls) == 3


def test_fast_sink_view_cache_small_rows_retained_and_large_rows_cleared(monkeypatch):
    sink_kernel, query, attn_output, lse, sink_key = _setup_sink(monkeypatch)
    launcher = fast.FastSinkApply()
    num_tokens, num_heads, head_dim = query.shape
    assert fast._SINK_VIEW_CACHE_MAX_ROWS == 4096
    assert launcher.apply(query, attn_output, lse, sink_key, 0.125, num_tokens, num_heads, 2, head_dim)
    assert launcher._query_source is query and launcher._q2d.shape == (24, 128)
    assert launcher._out_source is attn_output and launcher._out2d.shape == (24, 128)
    assert launcher._lse_source is lse and launcher._lse2d.shape == (2, 12)

    # Small rows reuse the cached views.
    assert launcher.apply(query, attn_output, lse, sink_key, 0.125, num_tokens, num_heads, 2, head_dim)
    assert len(sink_kernel.normal_launches) == 1
    assert len(sink_kernel.runner_launches) == 1

    # Large prefill rows (> cap) must drop every cached view/source reference.
    big_tokens = fast._SINK_VIEW_CACHE_MAX_ROWS // num_heads + 1
    assert big_tokens * num_heads > fast._SINK_VIEW_CACHE_MAX_ROWS
    big_q = torch.randn(big_tokens, num_heads, head_dim, dtype=torch.bfloat16)
    big_out = torch.randn(big_tokens, num_heads, head_dim, dtype=torch.bfloat16)
    big_lse = torch.randn(big_tokens, num_heads, 1, dtype=torch.float32)
    assert launcher.apply(big_q, big_out, big_lse, sink_key, 0.125, big_tokens, num_heads, 2, head_dim)
    assert launcher._query_source is None and launcher._q2d is None
    assert launcher._out_source is None and launcher._out2d is None
    assert launcher._lse_source is None and launcher._lse2d is None
    grid, args = sink_kernel.normal_launches[-1]
    assert args[0].shape == (big_tokens * num_heads, head_dim)
    assert args[0].data_ptr() == big_q.data_ptr()
    assert args[1].data_ptr() == big_out.data_ptr()
    assert args[3].data_ptr() == big_lse.data_ptr()

    # A subsequent small call repopulates the view cache normally.
    assert launcher.apply(query, attn_output, lse, sink_key, 0.125, num_tokens, num_heads, 2, head_dim)
    assert launcher._query_source is query
    assert launcher._out_source is attn_output
    assert launcher._lse_source is lse


# ---------------------------------------------------------------------------
# Round-3: direct-write workspace, prepacked merge and prepared sink
# ---------------------------------------------------------------------------


def test_direct_views_layout_alignment_and_eligibility(monkeypatch):
    helper, pcp_group, pack_kernel, combine_kernel, attn_output, lse = _setup_merge(monkeypatch)
    monkeypatch.setattr(fast.dist, "all_gather_into_tensor", lambda *a, **k: _FakeWork())
    num_tokens, num_heads, head_dim = attn_output.shape
    query = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16)
    sink_key = torch.randn(2, head_dim, dtype=torch.float32)
    sink = (query, sink_key, 0.125, 2)

    ws = helper.prepare_attention_destination(
        num_tokens,
        num_heads,
        head_dim,
        torch.bfloat16,
        torch.float32,
        attn_output.device,
        capturing=False,
        compiling=False,
        sink=sink,
    )
    assert ws is not None
    assert ws.direct_views_ok is True
    assert pack_kernel.normal_launches == []
    assert ws.send_out_view.shape == (num_tokens, num_heads, head_dim)
    assert ws.send_out_view.is_contiguous()
    assert ws.send_out_view.data_ptr() == ws.send.data_ptr()
    assert ws.send_lse_view.shape == (num_tokens, num_heads, 1)
    assert ws.send_lse_view.is_contiguous()
    lse_bytes = fast._send_lse_offset(num_tokens, num_heads, head_dim) * ws.send_f32.element_size()
    assert lse_bytes % fast._DIRECT_LSE_OFFSET_ALIGNMENT == 0
    assert ws.send_lse_view.data_ptr() == ws.send.data_ptr() + lse_bytes
    # prepare_attention_destination resolved the sink but launched no pack.
    assert ws.pending_active is True
    assert ws.pending_sink_fused is True
    assert ws.pending_query is query and ws.pending_sink_key is sink_key
    assert ws.pending_scale == 0.125 and ws.pending_num_kv_heads == 2

    # Second call reuses the same workspace and cached eligibility.
    again = helper.prepare_attention_destination(
        num_tokens,
        num_heads,
        head_dim,
        torch.bfloat16,
        torch.float32,
        attn_output.device,
        capturing=False,
        compiling=False,
        sink=sink,
    )
    assert again is ws
    assert len(helper._workspaces) == 1

    # A shape whose LSE block is not 32-byte aligned falls back to no direct
    # destination (the pack path still works for that shape).
    tiny_out, tiny_lse = _make_fast_inputs(1, 1, 2)
    assert helper.is_eligible(tiny_out, tiny_lse)
    tiny_ws = helper.prepare_attention_destination(
        1, 1, 2, torch.bfloat16, torch.float32, tiny_out.device, capturing=False, compiling=False
    )
    assert tiny_ws is None
    assert helper.merge(tiny_out, tiny_lse, scatter_size=1, capturing=False, compiling=False) is not None


@pytest.mark.parametrize(
    ("case", "value"),
    [
        ("capturing", True),
        ("compiling", True),
        ("num_tokens", 0),
        ("num_tokens", fast._MAX_FAST_DECODE_TOKENS + 1),
        ("head_dim", 127),
        ("head_dim", fast._MAX_FAST_HEAD_DIM + 1),
        ("dtype", torch.float16),
        ("lse_dtype", torch.float16),
        ("world_size", 1),
        ("dcp_size", 2),
        ("device_group", None),
        ("a5", False),
        ("npu_device", False),
    ],
)
def test_prepare_attention_destination_eligibility_matrix(monkeypatch, case, value):
    _patch_fast_environment(
        monkeypatch,
        a5=(value if case == "a5" else True),
    )
    if case == "npu_device":
        monkeypatch.setattr(fast, "_is_npu_device", lambda device: False)
    world_size = value if case == "world_size" else 2
    pcp_group = _make_pcp_group(world_size=world_size)
    device_group = value if case == "device_group" else pcp_group.device_group
    dcp_size = value if case == "dcp_size" else 1
    helper = fast.FastDcpDecodeMerge(pcp_group, dcp_size, device_group)
    tokens = 2 if case != "num_tokens" else value
    head_dim = 128 if case != "head_dim" else value
    dtype = torch.bfloat16 if case != "dtype" else value
    lse_dtype = torch.float32 if case != "lse_dtype" else value
    gather = Mock(side_effect=AssertionError("prepare_attention_destination must not launch a collective"))
    monkeypatch.setattr(fast.dist, "all_gather_into_tensor", gather)
    assert (
        helper.prepare_attention_destination(
            tokens,
            12,
            head_dim,
            dtype,
            lse_dtype,
            torch.device("cpu"),
            capturing=(value if case == "capturing" else False),
            compiling=(value if case == "compiling" else False),
        )
        is None
    )
    gather.assert_not_called()


def test_fast_decode_merge_static_and_sink_eligibility_cached(monkeypatch):
    _patch_fast_environment(monkeypatch)
    monkeypatch.setattr(fast, "_current_raw_stream", lambda device: 7070)
    a5_calls = []
    monkeypatch.setattr(fast, "is_950", lambda: a5_calls.append(1) or True)
    pcp_group = _make_pcp_group(world_size=2)
    helper = fast.FastDcpDecodeMerge(pcp_group, 1, pcp_group.device_group)
    attn_output, lse = _make_fast_inputs(2, 12, 128)
    for _ in range(3):
        assert helper.is_eligible(attn_output, lse)
    assert len(a5_calls) == 1

    sink_calls = []
    original = fast.FastDcpDecodeMerge.fused_sink_eligible

    def counting(*args, **kwargs):
        sink_calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(fast.FastDcpDecodeMerge, "fused_sink_eligible", staticmethod(counting))
    query, sink_key, scale, nkv = _sink_bundle(2, 12, 2, 128)
    # Same layout with fresh tensor instances shares the cached decision.
    q2 = torch.randn_like(query)
    sk2 = torch.randn_like(sink_key)
    assert helper._resolve_sink_for_device(attn_output.device, 12, 2, (query, sink_key, scale, nkv))[0] is True
    assert helper._resolve_sink_for_device(attn_output.device, 12, 2, (q2, sk2, scale, nkv))[0] is True
    assert len(sink_calls) == 1
    # A scale change is a new layout and recomputes.
    assert helper._resolve_sink_for_device(attn_output.device, 12, 2, (q2, sk2, scale + 0.25, nkv))[0] is True
    assert len(sink_calls) == 2
    # Repeated ineligible layouts are cached too.
    bad = (query.float(), sink_key, scale, nkv)
    assert helper._resolve_sink_for_device(attn_output.device, 12, 2, bad)[0] is False
    assert helper._resolve_sink_for_device(attn_output.device, 12, 2, (query.float(), sk2, scale, nkv))[0] is False
    assert len(sink_calls) == 3


def test_merge_prepacked_skips_pack_and_uses_workspace_views(monkeypatch):
    helper, pcp_group, pack_kernel, combine_kernel, _ignored_out, _ignored_lse = _setup_merge(monkeypatch)
    gathers = []

    def fake_gather(recv, send, group=None, async_op=False):
        work = _FakeWork("gather")
        gathers.append((recv, send, group, async_op, work))
        return work

    monkeypatch.setattr(fast.dist, "all_gather_into_tensor", fake_gather)
    num_tokens, num_heads, head_dim = 2, 12, 128
    sender_output = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16)
    sender_lse = torch.randn(num_tokens, num_heads, 1, dtype=torch.float32)
    query, sink_key, scale, nkv = _sink_bundle(num_tokens, num_heads, 2, head_dim)
    sink = (query, sink_key, scale, nkv)
    ws = helper.prepare_attention_destination(
        num_tokens,
        num_heads,
        head_dim,
        torch.bfloat16,
        torch.float32,
        sender_output.device,
        capturing=False,
        compiling=False,
        sink=sink,
    )
    assert ws is not None
    # Simulate FIA writing output + exact FP32 LSE straight into the flat send
    # payload via the workspace views.
    ws.send_out_view.copy_(sender_output)
    ws.send_lse_view.copy_(sender_lse)
    lse_off = fast._send_lse_offset(num_tokens, num_heads, head_dim)
    assert torch.equal(ws.send[0, : num_tokens * num_heads * head_dim].view(num_tokens, num_heads, head_dim), sender_output)
    assert torch.equal(ws.send_f32[0, lse_off : lse_off + num_tokens * num_heads].view(num_tokens, num_heads, 1), sender_lse)

    out_dest = torch.empty(num_tokens, num_heads, head_dim, dtype=torch.bfloat16)
    result = helper.merge_prepacked(ws, query=query, sink=sink, out=out_dest)
    assert result is not None
    output, lse_out, sink_fused = result
    assert output is out_dest
    assert sink_fused is True
    assert lse_out is ws.lse
    assert len(gathers) == 1
    recv, send, group, async_op, work = gathers[0]
    assert recv is ws.recv and send is ws.send and group is pcp_group.device_group
    assert async_op is True and work.wait_calls == 1
    # No pack kernel was launched in either normal or cached-runner form.
    assert pack_kernel.normal_launches == []
    assert pack_kernel.runner_launches == []
    assert len(combine_kernel.normal_launches) == 1
    combine_args = combine_kernel.normal_launches[0][1]
    assert combine_args[0] is ws.recv and combine_args[2] is out_dest
    assert combine_args[4] is query and combine_args[5] is sink_key
    assert combine_args[21:] == (True, False, num_heads // nkv)

    # Second layer reuses workspace and cached combine runner; still no pack.
    ws2 = helper.prepare_attention_destination(
        num_tokens,
        num_heads,
        head_dim,
        torch.bfloat16,
        torch.float32,
        sender_output.device,
        capturing=False,
        compiling=False,
        sink=sink,
    )
    assert ws2 is ws
    ws.send_out_view.copy_(sender_output)
    ws.send_lse_view.copy_(sender_lse)
    output2, _, sink_fused2 = helper.merge_prepacked(ws, query=query, sink=sink, out=None)
    assert output2 is ws.output and sink_fused2 is True
    assert pack_kernel.normal_launches == []
    assert len(combine_kernel.normal_launches) == 1
    assert len(combine_kernel.runner_launches) == 1

    # merge_prepacked also resolves a sink lazily if prepare did not set one.
    ws_nosink = helper.prepare_attention_destination(
        num_tokens,
        num_heads,
        head_dim,
        torch.bfloat16,
        torch.float32,
        sender_output.device,
        capturing=False,
        compiling=False,
        sink=None,
    )
    assert ws_nosink is ws and ws.pending_active is True
    ws_nosink.pending_active = False
    ws.pending_sink_fused = False
    ws.pending_query = None
    ws.pending_sink_key = None
    ws.send_out_view.copy_(sender_output)
    ws.send_lse_view.copy_(sender_lse)
    _, _, sink_fused3 = helper.merge_prepacked(ws, query=query, sink=sink, out=None)
    assert sink_fused3 is True


def test_fast_sink_prepare_and_apply_prepared_parity_reuse_and_fallback(monkeypatch):
    sink_kernel, query, attn_output, lse, sink_key = _setup_sink(monkeypatch)
    launcher = fast.FastSinkApply()
    num_tokens, num_heads, head_dim = query.shape
    num_kv_heads = 2
    scale = 0.125
    prepared = launcher.prepare(
        query, attn_output, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim
    )
    assert isinstance(prepared, fast._PreparedSinkLayout)
    assert prepared.num_tokens == num_tokens and prepared.num_rows == num_tokens * num_heads
    assert prepared.grid == (fast.triton.cdiv(prepared.num_rows, fast._SINK_BLOCK_ROWS), 1, 1)
    assert prepared.stream_id == 8080

    # apply_prepared launches the exact same kernel args/specialization.
    assert launcher.apply_prepared(
        query, attn_output, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim, prepared
    )
    assert len(sink_kernel.normal_launches) == 1
    grid, args = sink_kernel.normal_launches[0]
    assert grid == prepared.grid
    assert args[0].data_ptr() == query.data_ptr() and args[1].data_ptr() == attn_output.data_ptr()
    assert args[2] is sink_key and args[3].data_ptr() == lse.data_ptr()
    assert args[4:] == prepared.args_tail

    # Second call uses the cached direct runner (one cached launch, no normal).
    assert launcher.apply_prepared(
        query, attn_output, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim, prepared
    )
    assert len(sink_kernel.normal_launches) == 1
    assert len(sink_kernel.runner_launches) == 1
    assert sink_kernel.runner_launches[0][2] == 8080

    # A different layout triggers fallback to apply() instead of reusing the
    # prepared specialization.
    q1, o1, l1 = (
        torch.randn(1, num_heads, head_dim, dtype=torch.bfloat16),
        torch.randn(1, num_heads, head_dim, dtype=torch.bfloat16),
        torch.randn(1, num_heads, 1, dtype=torch.float32),
    )
    before = len(sink_kernel.normal_launches)
    assert launcher.apply_prepared(q1, o1, l1, sink_key, scale, 1, num_heads, num_kv_heads, head_dim, prepared)
    assert len(sink_kernel.normal_launches) == before + 1

    # scale mismatch also delegates to apply (new static key).
    before = len(sink_kernel.normal_launches)
    assert launcher.apply_prepared(
        query, attn_output, lse, sink_key, 0.5, num_tokens, num_heads, num_kv_heads, head_dim, prepared
    )
    assert len(sink_kernel.normal_launches) == before + 1

    # None / ineligible prepared state falls back to apply and returns False.
    bad_query = query.float()
    assert not launcher.apply_prepared(
        bad_query, attn_output, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim, None
    )
