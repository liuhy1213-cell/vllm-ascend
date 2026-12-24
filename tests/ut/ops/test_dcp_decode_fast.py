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


def _make_pcp_group(world_size=2):
    group = SimpleNamespace(
        world_size=world_size,
        unique_name="pcp_test",
        device_group=object(),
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
# FastDcpDecodeMerge merge flow
# ---------------------------------------------------------------------------


def _setup_merge(monkeypatch, *, world_size=2, num_tokens=2, num_heads=12, head_dim=128):
    _patch_fast_environment(monkeypatch)
    monkeypatch.setattr(fast, "_current_raw_stream", lambda device: 7070)
    pack_kernel = _RecordingJIT()
    combine_kernel = _RecordingJIT()
    monkeypatch.setattr(fast, "_pack_dcp_output_lse_kernel", pack_kernel)
    monkeypatch.setattr(fast, "_fused_dcp_lse_combine_bf16_lse_kernel", combine_kernel)
    pcp_group = _make_pcp_group(world_size=world_size)
    helper = fast.FastDcpDecodeMerge(pcp_group, 1, pcp_group.device_group)
    attn_output, lse = _make_fast_inputs(num_tokens, num_heads, head_dim)
    return helper, pcp_group, pack_kernel, combine_kernel, attn_output, lse


def test_fast_decode_merge_direct_all_gather_layout_and_workspace_reuse(monkeypatch):
    helper, pcp_group, pack_kernel, combine_kernel, attn_output, lse = _setup_merge(monkeypatch)
    gather_calls = []

    def fake_gather(recv, send, group=None, async_op=False):
        gather_calls.append((recv, send, group, async_op))

    monkeypatch.setattr(fast.dist, "all_gather_into_tensor", fake_gather)

    num_tokens, num_heads, head_dim = attn_output.shape
    result = helper.merge(attn_output, lse, scatter_size=1, capturing=False, compiling=False)
    assert result is not None
    output1, lse1 = result

    workspace = next(iter(helper._workspaces.values()))
    assert workspace.output is output1
    assert workspace.lse is lse1
    assert output1.shape == (num_tokens, num_heads, head_dim)
    assert output1.dtype == torch.bfloat16
    assert lse1.shape == (num_tokens, num_heads, 1)
    assert lse1.dtype == torch.float32
    assert workspace.send.shape == (1, num_heads, num_tokens, head_dim + 4)
    assert workspace.send.dtype == torch.bfloat16
    assert workspace.recv.shape == (2, num_heads, num_tokens, head_dim + 4)
    assert workspace.recv.dtype == torch.bfloat16
    assert workspace.send.is_contiguous() and workspace.recv.is_contiguous()

    assert len(gather_calls) == 1
    recv, send, group, async_op = gather_calls[0]
    assert recv is workspace.recv
    assert send is workspace.send
    assert group is pcp_group.device_group
    assert async_op is False
    pcp_group.all_gather.assert_not_called()

    # Pack kernel positional argument order and constexprs.
    assert len(pack_kernel.normal_launches) == 1
    pack_grid, pack_args = pack_kernel.normal_launches[0]
    assert pack_grid == (min(num_tokens * num_heads, 64), 1, 1)
    expected_pack = (
        attn_output,
        lse,
        workspace.send,
        *attn_output.stride(),
        lse.stride(0),
        lse.stride(1),
        *workspace.send.stride(),
        num_heads,
        head_dim,
        num_heads,
        num_tokens * num_heads,
        False,
        4,
        fast._next_power_of_2(head_dim),
    )
    assert len(pack_args) == len(expected_pack)
    for actual, expected in zip(pack_args, expected_pack):
        if isinstance(expected, torch.Tensor):
            assert actual is expected
        else:
            assert actual == expected

    # Combine kernel positional argument order and constexprs.
    assert len(combine_kernel.normal_launches) == 1
    combine_grid, combine_args = combine_kernel.normal_launches[0]
    assert combine_grid == (min(num_tokens * num_heads, 64), 1, 1)
    expected_combine = (
        workspace.recv,
        workspace.output,
        workspace.lse,
        *workspace.recv.stride(),
        *workspace.output.stride(),
        workspace.lse.stride(0),
        workspace.lse.stride(1),
        head_dim,
        num_heads,
        num_tokens * num_heads,
        2,
        fast._next_power_of_2(head_dim),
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
    output2, lse2 = result2
    assert output2 is output1 and lse2 is lse1
    assert len(helper._workspaces) == 1
    assert len(pack_kernel.normal_launches) == 1
    assert len(combine_kernel.normal_launches) == 1
    assert len(pack_kernel.runner_launches) == 1
    assert len(combine_kernel.runner_launches) == 1
    assert pack_kernel.runner_launches[0][2] == 7070
    assert combine_kernel.runner_launches[0][2] == 7070
    assert len(gather_calls) == 2
    assert gather_calls[1][0] is workspace.recv
    assert gather_calls[1][1] is workspace.send

    # A new token count gets a separate workspace and specialization.
    larger_output, larger_lse = _make_fast_inputs(num_tokens + 1, num_heads, head_dim)
    result3 = helper.merge(larger_output, larger_lse, scatter_size=1, capturing=False, compiling=False)
    assert result3 is not None
    assert result3[0] is not output1
    assert len(helper._workspaces) == 2
    assert len(pack_kernel.normal_launches) == 2
    assert len(combine_kernel.normal_launches) == 2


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
