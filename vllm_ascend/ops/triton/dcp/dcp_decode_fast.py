# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Eager fast path for the IQuest-Q1 decode DCP output merge.

The generic ``torch.ops.vllm.dcp_a2a_fused`` path packs and merges FP32
output/LSE tensors through Triton's Python launch binder, a vLLM operator
wrapper and several cast/slice copies. At decode batch sizes that host-side
dispatch dominates the actual 6 KB PCP exchange. This module keeps the same
math and communication layout while removing those host costs:

* cached ``CompiledKernel`` runners bypass Triton's per-call bind/specialize
  step for the pack, combine and sink kernels;
* per-layer, per-stream workspaces hold BF16 pack/recv/output and FP32 LSE
  buffers, so no tensor allocation or cast/slice copies happen per step;
* the PCP all-gather calls ``torch.distributed.all_gather_into_tensor``
  directly on the cached send/recv buffers (send dim 0 is 1, which makes the
  rank-major layout identical to the legacy ``pcp_group.all_gather(dim=0)``);
* a BF16/LSE4 combine kernel writes contiguous BF16 output and a separate
  FP32 merged LSE in one pass.

Only the eager, non-compiling, A5 BF16 decode-merge shape takes this path.
Anything else returns ``None`` before any collective and leaves the legacy
``dcp_a2a_fused`` path (or the existing sink launcher) in charge.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.dcp.dcp_a2a import _pack_dcp_output_lse_kernel
from vllm_ascend.ops.triton.sink import _SINK_BLOCK_ROWS, _triton_sink_apply
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

# BF16 pack stores the FP32 LSE in four integer-valued base-256 slots.
_BF16_LSE_PACK_DIM = 4
# Decode batches in this path are bounded by max_num_seqs; larger batches
# fall back to the generic path instead of growing workspaces without limit.
_MAX_FAST_DECODE_TOKENS = 16
_MAX_FAST_HEAD_DIM = 2048
# Pointer alignment used by Triton specialization checks.
_POINTER_ALIGNMENT = 16


def is_torch_compiling() -> bool:
    """Return whether torch.compile is tracing the current call."""
    try:
        return bool(torch.compiler.is_compiling())
    except AttributeError:
        return False


def is_graph_capturing() -> bool:
    """Return whether vLLM is capturing an ACL graph in this call."""
    try:
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        return bool(getattr(_EXTRA_CTX, "capturing", False))
    except Exception:
        return False


def _is_npu_device(device: torch.device) -> bool:
    return device.type == "npu"


def _current_raw_stream(device: torch.device | None) -> int | None:
    """Return the current raw NPU stream handle, or None if unavailable."""
    if device is None or not _is_npu_device(device):
        return None
    try:
        import torch_npu
    except Exception:
        return None
    try:
        index = device.index
        if index is None:
            index = int(torch_npu.npu.current_device())
        return int(torch_npu._C._npu_getCurrentRawStreamNoWait(index))
    except Exception:
        return None


def _normalize_grid(grid) -> tuple[int, int, int]:
    if isinstance(grid, int):
        return (int(grid), 1, 1)
    if type(grid) is tuple and len(grid) == 3:
        return grid
    values = tuple(int(value) for value in grid)
    if not values or len(values) > 3:
        raise ValueError(f"Triton grid must have 1 to 3 dimensions, got {grid!r}.")
    return values + (1,) * (3 - len(values))


def _next_power_of_2(value: int) -> int:
    value = int(value)
    if value <= 0:
        raise ValueError(f"Expected a positive dimension, got {value}.")
    return 1 << (value - 1).bit_length()


def _arg_key_part(arg):
    """Build a hashable Triton-specialization fingerprint for one argument."""
    if isinstance(arg, torch.Tensor):
        return (
            "tensor",
            arg.dtype,
            tuple(arg.shape),
            tuple(arg.stride()),
            arg.device,
            arg.data_ptr() % _POINTER_ALIGNMENT,
        )
    if isinstance(arg, (bool, int, float)):
        value = arg if arg == arg else "nan"
        return (type(arg).__name__, value)
    if arg is None:
        return ("none",)
    raise TypeError(f"Unsupported Triton launch argument type: {type(arg).__name__}")


def _device_from_args(args):
    for arg in args:
        if isinstance(arg, torch.Tensor):
            return arg.device
    return None


class _StaticKey:
    """Hashable wrapper that caches the hash of a static fingerprint."""

    __slots__ = ("value", "_hash")

    def __init__(self, value) -> None:
        self.value = value
        self._hash = hash(value)

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        return isinstance(other, _StaticKey) and self._hash == other._hash and self.value == other.value


def _tensor_fingerprint(tensor: torch.Tensor):
    return (
        tensor.dtype,
        tensor.shape,
        tensor.stride(),
        tensor.device,
        tensor.data_ptr() % _POINTER_ALIGNMENT,
    )


def _pack_static_fingerprint(attn_output, softmax_lse, send, pack_tail):
    return _StaticKey(
        (
            attn_output.dtype,
            attn_output.shape,
            attn_output.stride(),
            attn_output.device,
            softmax_lse.dtype,
            softmax_lse.shape,
            softmax_lse.stride(),
            softmax_lse.device,
            _tensor_fingerprint(send),
            pack_tail,
        )
    )


def _pack_cache_key(attn_output, softmax_lse, send, args):
    return _pack_static_fingerprint(attn_output, softmax_lse, send, args[3:])


def _combine_static_fingerprint(recv, output, lse, combine_args):
    return _StaticKey(
        (
            _tensor_fingerprint(recv),
            _tensor_fingerprint(output),
            _tensor_fingerprint(lse),
            combine_args[3:],
        )
    )


def _combine_cache_key(recv, output, lse, args):
    return _combine_static_fingerprint(recv, output, lse, args)


def _sink_static_fingerprint(q2d, out2d, sink_key, lse2d, static_args):
    return _StaticKey(
        (
            q2d.dtype,
            q2d.shape,
            q2d.stride(),
            q2d.device,
            out2d.dtype,
            out2d.shape,
            out2d.stride(),
            out2d.device,
            sink_key.dtype,
            sink_key.shape,
            sink_key.stride(),
            sink_key.device,
            lse2d.dtype,
            lse2d.shape,
            lse2d.stride(),
            lse2d.device,
            static_args,
        )
    )


def _sink_cache_key(q2d, out2d, sink_key, lse2d, args):
    return _sink_static_fingerprint(q2d, out2d, sink_key, lse2d, args[4:])


def _launch_cached_runner(runner, args, stream_id) -> None:
    if stream_id is None:
        runner(*args)
    else:
        runner(*args, stream=stream_id)


def _pack_tensor_alignments(attn_output, softmax_lse):
    return (
        attn_output.data_ptr() % _POINTER_ALIGNMENT,
        softmax_lse.data_ptr() % _POINTER_ALIGNMENT,
    )


def _sink_tensor_alignments(q2d, out2d, sink_key, lse2d):
    return (
        q2d.data_ptr() % _POINTER_ALIGNMENT,
        out2d.data_ptr() % _POINTER_ALIGNMENT,
        sink_key.data_ptr() % _POINTER_ALIGNMENT,
        lse2d.data_ptr() % _POINTER_ALIGNMENT,
    )


class CachedTritonRunner:
    """Run a Triton JITFunction through its cached CompiledKernel launcher.

    The first call for a given launch signature goes through the normal
    ``jit_fn[grid](*args)`` path once (which also compiles and launches) and
    caches ``compiled[(g0, g1, g2)]``. Subsequent matching calls invoke that
    runner directly with the current raw NPU stream, bypassing Triton's
    Python binder. The signature fingerprint covers device, grid, every
    tensor's dtype/shape/strides/alignment and every scalar/constexpr value.

    ``args`` must be the complete positional argument list in the kernel's
    exact parameter order, including constexpr parameters.
    """

    def __init__(self, jit_fn, grid=None) -> None:
        if grid is not None:
            grid = _normalize_grid(grid)
        self.jit_fn = jit_fn
        self.grid = grid
        self._runners: dict[tuple, object] = {}
        self._disabled_keys: set[tuple] = set()
        self.cache_hits = 0
        self.cache_misses = 0
        self.fallback_launches = 0

    def _launch_normal(self, grid: tuple[int, int, int], args: tuple) -> object:
        result = self.jit_fn[grid](*args)
        if hasattr(result, "result"):
            result = result.result()
        if result is None:
            raise RuntimeError("Triton kernel launch returned no compiled kernel.")
        return result

    def _try_cached_key(self, key: tuple, args: tuple) -> bool:
        runner = self._runners.get(key)
        if runner is None:
            return False
        first = args[0] if args else None
        device = first.device if isinstance(first, torch.Tensor) else _device_from_args(args)
        stream = _current_raw_stream(device)
        try:
            if stream is None:
                runner(*args)
            else:
                runner(*args, stream=stream)
        except Exception:
            # Never leave a failing specialization in the cache; the normal
            # JIT launch can re-validate or select another specialization.
            self._runners.pop(key, None)
            self._disabled_keys.add(key)
            self.fallback_launches += 1
            return False
        self.cache_hits += 1
        return True

    def cached_runner(self, *, grid=None, cache_key=None):
        """Return the cached launcher for a signature without launching."""
        if cache_key is None:
            return None
        effective_grid = self.grid if grid is None else _normalize_grid(grid)
        if effective_grid is None:
            return None
        return self._runners.get((effective_grid, cache_key))

    def run_cached(self, *args, grid=None, cache_key=None) -> bool:
        """Launch via a cached runner if present; return False on a miss."""
        if cache_key is None:
            return False
        effective_grid = self.grid if grid is None else _normalize_grid(grid)
        if effective_grid is None:
            return False
        return self._try_cached_key((effective_grid, cache_key), args)

    def __call__(self, *args, grid=None, cache_key=None) -> None:
        effective_grid = self.grid if grid is None else _normalize_grid(grid)
        if effective_grid is None:
            raise ValueError("CachedTritonRunner requires a grid.")
        if cache_key is None:
            try:
                key = (effective_grid, *(_arg_key_part(arg) for arg in args))
            except TypeError:
                key = None
        else:
            key = (effective_grid, cache_key)

        if key is not None and self._try_cached_key(key, args):
            return

        self.cache_misses += 1
        compiled = self._launch_normal(effective_grid, args)
        runner = compiled[(effective_grid[0], effective_grid[1], effective_grid[2])]
        if key is not None and not (self._disabled_keys and key in self._disabled_keys):
            self._runners[key] = runner


@triton.jit
def _fused_dcp_lse_combine_bf16_lse_kernel(
    recv_ptr,
    output_ptr,
    lse_out_ptr,
    recv_stride_rank,
    recv_stride_head,
    recv_stride_token,
    recv_stride_d,
    output_stride_t,
    output_stride_h,
    output_stride_d,
    lse_out_stride_t,
    lse_out_stride_h,
    head_dim,
    num_heads,
    total_rows,
    DCP_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """BF16/LSE4 row-scalar merge for post-All2All DCP with no local input.

    ``recv`` is rank-major ``[DCP_SIZE, H, T, D + 4]`` where the four trailing
    BF16 slots encode the FP32 LSE exactly as ``_pack_dcp_output_lse_kernel``
    writes them. Output is contiguous BF16 ``[T, H, D]``; merged LSE is
    written separately as FP32 ``[T, H, 1]``.
    """
    program_idx = tl.program_id(0)
    num_programs = tl.num_programs(0)
    d_offsets = tl.arange(0, BLOCK_D)
    d_mask = d_offsets < head_dim

    for linear_idx in range(program_idx, total_rows, num_programs):
        token_idx = (linear_idx // num_heads).to(tl.int64)
        head_idx = (linear_idx % num_heads).to(tl.int64)
        # scatter_dim == 1, SCATTER_TOKENS == False: heads are the scatter
        # dimension and tokens are replicated across ranks.
        recv_base_common = head_idx * recv_stride_head + token_idx * recv_stride_token

        lse_max = -float("inf")
        for rank_idx in tl.static_range(DCP_SIZE):
            recv_base = rank_idx * recv_stride_rank + recv_base_common
            exponent_code = tl.load(recv_ptr + recv_base + head_dim * recv_stride_d).to(tl.float32)
            significand_hi = tl.load(recv_ptr + recv_base + (head_dim + 1) * recv_stride_d).to(tl.float32)
            significand_mid = tl.load(recv_ptr + recv_base + (head_dim + 2) * recv_stride_d).to(tl.float32)
            significand_lo = tl.load(recv_ptr + recv_base + (head_dim + 3) * recv_stride_d).to(tl.float32)
            packed_valid = exponent_code != 0.0
            sign = tl.where(exponent_code < 0.0, -1.0, 1.0)
            exponent_magnitude = tl.where(exponent_code < 0.0, -exponent_code, exponent_code)
            safe_exponent = exponent_magnitude - 128.0
            significand = significand_hi * 65536.0 + significand_mid * 256.0 + significand_lo
            lse = sign * significand * tl.exp2(safe_exponent - 23.0)
            valid_lse = packed_valid & (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
            lse_max = tl.maximum(lse_max, tl.where(valid_lse, lse, -float("inf")))

        any_valid_lse = lse_max != -float("inf")
        safe_lse_max = tl.where(any_valid_lse, lse_max, 0.0)
        weight_sum = 0.0
        merged = tl.zeros([BLOCK_D], dtype=tl.float32)
        for rank_idx in tl.static_range(DCP_SIZE):
            recv_base = rank_idx * recv_stride_rank + recv_base_common
            exponent_code = tl.load(recv_ptr + recv_base + head_dim * recv_stride_d).to(tl.float32)
            significand_hi = tl.load(recv_ptr + recv_base + (head_dim + 1) * recv_stride_d).to(tl.float32)
            significand_mid = tl.load(recv_ptr + recv_base + (head_dim + 2) * recv_stride_d).to(tl.float32)
            significand_lo = tl.load(recv_ptr + recv_base + (head_dim + 3) * recv_stride_d).to(tl.float32)
            packed_valid = exponent_code != 0.0
            sign = tl.where(exponent_code < 0.0, -1.0, 1.0)
            exponent_magnitude = tl.where(exponent_code < 0.0, -exponent_code, exponent_code)
            safe_exponent = exponent_magnitude - 128.0
            significand = significand_hi * 65536.0 + significand_mid * 256.0 + significand_lo
            lse = sign * significand * tl.exp2(safe_exponent - 23.0)
            valid_lse = packed_valid & (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
            weight = tl.where(valid_lse, tl.exp(lse - safe_lse_max), 0.0)
            partial_output = tl.load(
                recv_ptr + recv_base + d_offsets * recv_stride_d,
                mask=d_mask,
                other=0.0,
            ).to(tl.float32)
            # Select before multiplication so a zero weight cannot turn a NaN
            # from an invalid rank into a NaN contribution.
            partial_output = tl.where(valid_lse, partial_output, 0.0)
            merged += partial_output * weight
            weight_sum += weight

        denominator = tl.where(weight_sum > 0.0, weight_sum, 1.0)
        merged /= denominator
        output_offsets = token_idx * output_stride_t + head_idx * output_stride_h + d_offsets * output_stride_d
        tl.store(output_ptr + output_offsets, merged, mask=d_mask)
        merged_lse = tl.where(any_valid_lse, safe_lse_max + tl.log(denominator), -float("inf"))
        tl.store(lse_out_ptr + token_idx * lse_out_stride_t + head_idx * lse_out_stride_h, merged_lse)


class _DecodeWorkspace:
    __slots__ = (
        "send",
        "recv",
        "output",
        "lse",
        "stream_id",
        "pack_tail",
        "pack_static_key",
        "combine_args",
        "combine_static_key",
        "pack_runner",
        "pack_aligns",
        "combine_runner",
        "combine_grid",
    )

    def __init__(
        self,
        send,
        recv,
        output,
        lse,
        stream_id,
        pack_tail,
        pack_static_key,
        combine_args,
        combine_static_key,
    ) -> None:
        self.send = send
        self.recv = recv
        self.output = output
        self.lse = lse
        self.stream_id = stream_id
        self.pack_tail = pack_tail
        self.pack_static_key = pack_static_key
        self.combine_args = combine_args
        self.combine_static_key = combine_static_key
        self.pack_runner = None
        self.pack_aligns = None
        self.combine_runner = None
        self.combine_grid = None


def _workspace_key(device, stream_id, num_tokens, num_heads, head_dim, dtype, world_size):
    return (device, stream_id, num_tokens, num_heads, head_dim, dtype, world_size)


def _pack_decode_args(attn_output: torch.Tensor, softmax_lse: torch.Tensor, send: torch.Tensor) -> tuple:
    num_tokens, num_heads, head_dim = attn_output.shape
    # The fast path runs with scatter_size == 1, so the local scatter size is
    # the full local head count. send layout is [1, H, T, D + 4].
    return (
        attn_output,
        softmax_lse,
        send,
        attn_output.stride(0),
        attn_output.stride(1),
        attn_output.stride(2),
        softmax_lse.stride(0),
        softmax_lse.stride(1),
        send.stride(0),
        send.stride(1),
        send.stride(2),
        send.stride(3),
        num_heads,
        head_dim,
        num_heads,
        num_tokens * num_heads,
        False,
        _BF16_LSE_PACK_DIM,
        _next_power_of_2(head_dim),
    )


def _combine_decode_args(recv: torch.Tensor, output: torch.Tensor, lse: torch.Tensor) -> tuple:
    num_tokens, num_heads, head_dim = output.shape
    return (
        recv,
        output,
        lse,
        recv.stride(0),
        recv.stride(1),
        recv.stride(2),
        recv.stride(3),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        lse.stride(0),
        lse.stride(1),
        head_dim,
        num_heads,
        num_tokens * num_heads,
        recv.shape[0],
        _next_power_of_2(head_dim),
    )


class FastDcpDecodeMerge:
    """Eager DCP decode merge for BF16 output with PCP-supplied rank shards.

    ``dcp_size`` is the All2All scatter group size from
    ``_dcp_merge_groups()``: the fast path requires it to be 1, meaning the
    PCP group alone gathers all rank contributions. Workspaces are allocated
    lazily per (device, stream, token/head/dim, world_size) and reused.
    """

    def __init__(self, pcp_group, dcp_size, device_group, enabled: bool = True) -> None:
        self.pcp_group = pcp_group
        self.dcp_size = dcp_size
        self.device_group = device_group
        self.enabled = bool(enabled)
        self._workspaces: dict[tuple, _DecodeWorkspace] = {}
        self._pack_runner: CachedTritonRunner | None = None
        self._combine_runner: CachedTritonRunner | None = None

    def is_eligible(
        self,
        attn_output,
        softmax_lse,
        *,
        scatter_size: int | None = None,
        capturing: bool | None = None,
        compiling: bool | None = None,
    ) -> bool:
        if not self.enabled:
            return False
        effective_scatter = self.dcp_size if scatter_size is None else scatter_size
        if self.dcp_size != 1 or effective_scatter != 1:
            return False
        if self.pcp_group is None or getattr(self.pcp_group, "world_size", 0) <= 1:
            return False
        if self.device_group is None:
            return False
        if not is_950():
            return False
        if capturing is None:
            capturing = is_graph_capturing()
        if capturing:
            return False
        if compiling is None:
            compiling = is_torch_compiling()
        if compiling:
            return False
        if not isinstance(attn_output, torch.Tensor) or not isinstance(softmax_lse, torch.Tensor):
            return False
        if attn_output.ndim != 3 or softmax_lse.ndim != 3:
            return False
        num_tokens, num_heads, head_dim = attn_output.shape
        if num_tokens <= 0 or num_tokens > _MAX_FAST_DECODE_TOKENS or num_heads <= 0:
            return False
        if head_dim <= 0 or head_dim > _MAX_FAST_HEAD_DIM:
            return False
        if attn_output.dtype != torch.bfloat16 or softmax_lse.dtype != torch.float32:
            return False
        if softmax_lse.shape != (num_tokens, num_heads, 1):
            return False
        if not attn_output.is_contiguous() or not softmax_lse.is_contiguous():
            return False
        if attn_output.device != softmax_lse.device or not _is_npu_device(attn_output.device):
            return False
        return True

    def _get_workspace(
        self,
        attn_output: torch.Tensor,
        softmax_lse: torch.Tensor,
        world_size: int,
    ) -> _DecodeWorkspace:
        num_tokens, num_heads, head_dim = attn_output.shape
        device = attn_output.device
        stream_id = _current_raw_stream(device)
        key = _workspace_key(
            device,
            stream_id,
            num_tokens,
            num_heads,
            head_dim,
            attn_output.dtype,
            world_size,
        )
        workspace = self._workspaces.get(key)
        if workspace is None:
            send = torch.empty(
                (1, num_heads, num_tokens, head_dim + _BF16_LSE_PACK_DIM),
                dtype=torch.bfloat16,
                device=device,
            )
            recv = torch.empty(
                (world_size, num_heads, num_tokens, head_dim + _BF16_LSE_PACK_DIM),
                dtype=torch.bfloat16,
                device=device,
            )
            output = torch.empty(
                (num_tokens, num_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            lse = torch.empty(
                (num_tokens, num_heads, 1),
                dtype=torch.float32,
                device=device,
            )
            # Everything except the input tensors' pointers is fixed for this
            # workspace, so precompute the kernel argument tail and hashed
            # fingerprints once instead of rebuilding them every layer/step.
            pack_args = _pack_decode_args(attn_output, softmax_lse, send)
            pack_tail = pack_args[3:]
            combine_args = _combine_decode_args(recv, output, lse)
            workspace = _DecodeWorkspace(
                send=send,
                recv=recv,
                output=output,
                lse=lse,
                stream_id=stream_id,
                pack_tail=pack_tail,
                pack_static_key=_pack_static_fingerprint(attn_output, softmax_lse, send, pack_tail),
                combine_args=combine_args,
                combine_static_key=_combine_static_fingerprint(recv, output, lse, combine_args),
            )
            self._workspaces[key] = workspace
        return workspace

    def merge(
        self,
        attn_output: torch.Tensor,
        softmax_lse: torch.Tensor,
        *,
        scatter_size: int | None = None,
        capturing: bool | None = None,
        compiling: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return ``(merged_bf16_output, merged_fp32_lse)`` or None.

        None is returned only before any collective starts, so every rank
        makes the same fast/legacy decision for a symmetric configuration.
        """
        if not self.is_eligible(
            attn_output,
            softmax_lse,
            scatter_size=scatter_size,
            capturing=capturing,
            compiling=compiling,
        ):
            return None

        world_size = int(self.pcp_group.world_size)
        workspace = self._get_workspace(attn_output, softmax_lse, world_size)
        init_device_properties_triton()
        total_rows = attn_output.shape[0] * attn_output.shape[1]
        grid = (min(total_rows, int(get_vectorcore_num())), 1, 1)

        if self._pack_runner is None:
            self._pack_runner = CachedTritonRunner(_pack_dcp_output_lse_kernel)
        pack_args = (attn_output, softmax_lse, workspace.send, *workspace.pack_tail)
        pack_aligns = _pack_tensor_alignments(attn_output, softmax_lse)
        pack_launched = False
        if workspace.pack_runner is not None and workspace.pack_aligns == pack_aligns:
            try:
                _launch_cached_runner(workspace.pack_runner, pack_args, workspace.stream_id)
                pack_launched = True
            except Exception:
                workspace.pack_runner = None
                workspace.pack_aligns = None
        if not pack_launched:
            pack_key = (workspace.pack_static_key, *pack_aligns)
            self._pack_runner(*pack_args, grid=grid, cache_key=pack_key)
            runner = self._pack_runner.cached_runner(grid=grid, cache_key=pack_key)
            if runner is not None:
                workspace.pack_runner = runner
                workspace.pack_aligns = pack_aligns

        # send.shape[0] == 1, so the rank-major all-gather result is exactly
        # the contiguous layout legacy pcp_group.all_gather(..., dim=0) built.
        dist.all_gather_into_tensor(workspace.recv, workspace.send, group=self.device_group)

        if self._combine_runner is None:
            self._combine_runner = CachedTritonRunner(_fused_dcp_lse_combine_bf16_lse_kernel)
        combine_launched = False
        if workspace.combine_runner is not None and workspace.combine_grid == grid:
            try:
                _launch_cached_runner(workspace.combine_runner, workspace.combine_args, workspace.stream_id)
                combine_launched = True
            except Exception:
                workspace.combine_runner = None
                workspace.combine_grid = None
        if not combine_launched:
            self._combine_runner(
                *workspace.combine_args,
                grid=grid,
                cache_key=workspace.combine_static_key,
            )
            runner = self._combine_runner.cached_runner(grid=grid, cache_key=workspace.combine_static_key)
            if runner is not None:
                workspace.combine_runner = runner
                workspace.combine_grid = grid
        return workspace.output, workspace.lse


class FastSinkApply:
    """Cached-runner launcher for the existing ``_triton_sink_apply`` kernel.

    It invokes the identical kernel and arguments as ``sink_apply_triton`` and
    only removes the Triton binder overhead on the DCP fast path. Unsupported
    layouts return False so the caller keeps the existing ``_apply_sink_key``.
    """

    def __init__(self) -> None:
        self._runner: CachedTritonRunner | None = None
        self._layout_sig = None
        self._sink_static_key = None
        self._query_source = None
        self._q2d = None
        self._out_source = None
        self._out2d = None
        self._lse_source = None
        self._lse2d = None
        self._direct_runner = None
        self._direct_key = None

    @staticmethod
    def is_eligible(
        query,
        attn_output,
        lse,
        sink_key,
        scale,
        num_tokens,
        num_heads,
        num_kv_heads,
        head_dim,
    ) -> bool:
        if num_tokens <= 0 or num_heads <= 0 or num_kv_heads <= 0 or head_dim <= 0:
            return False
        if num_heads % num_kv_heads != 0:
            return False
        if not all(isinstance(t, torch.Tensor) for t in (query, attn_output, lse, sink_key)):
            return False
        expected = (num_tokens, num_heads, head_dim)
        if query.shape != expected or attn_output.shape != expected:
            return False
        if query.dtype != attn_output.dtype or query.dtype not in (torch.bfloat16, torch.float16):
            return False
        if lse.dtype != torch.float32:
            return False
        if sink_key.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            return False
        if tuple(sink_key.shape) != (num_kv_heads, head_dim):
            return False
        if lse.shape not in ((num_tokens, num_heads, 1), (num_tokens, num_heads)):
            return False
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            return False
        if not (
            query.is_contiguous()
            and attn_output.is_contiguous()
            and lse.is_contiguous()
            and sink_key.is_contiguous()
        ):
            return False
        if query.device != attn_output.device or query.device != lse.device or query.device != sink_key.device:
            return False
        if not _is_npu_device(query.device):
            return False
        return True

    def apply(
        self,
        query,
        attn_output,
        lse,
        sink_key,
        scale,
        num_tokens,
        num_heads,
        num_kv_heads,
        head_dim,
    ) -> bool:
        if not self.is_eligible(
            query,
            attn_output,
            lse,
            sink_key,
            scale,
            num_tokens,
            num_heads,
            num_kv_heads,
            head_dim,
        ):
            return False
        num_rows = num_tokens * num_heads
        if self._runner is None:
            self._runner = CachedTritonRunner(_triton_sink_apply)
        expected_2d = (num_rows, head_dim)
        if query is self._query_source and self._q2d is not None and self._q2d.shape == expected_2d:
            q2d = self._q2d
        else:
            q2d = query.view(num_rows, head_dim)
            self._query_source = query
            self._q2d = q2d
        if attn_output is self._out_source and self._out2d is not None and self._out2d.shape == expected_2d:
            out2d = self._out2d
        else:
            out2d = attn_output.view(num_rows, head_dim)
            self._out_source = attn_output
            self._out2d = out2d
        expected_lse_shape = (num_tokens, num_heads)
        if lse is self._lse_source and self._lse2d is not None and self._lse2d.shape == expected_lse_shape:
            lse2d = self._lse2d
        else:
            lse2d = lse.view(num_tokens, num_heads)
            self._lse_source = lse
            self._lse2d = lse2d
        grid = (triton.cdiv(num_rows, _SINK_BLOCK_ROWS), 1, 1)
        args_tail = (
            float(scale),
            num_rows,
            num_heads,
            num_heads // num_kv_heads,
            head_dim,
            _SINK_BLOCK_ROWS,
            num_kv_heads == 1,
        )
        layout_sig = (
            query.shape,
            query.dtype,
            query.device,
            lse.shape,
            lse.dtype,
            sink_key.shape,
            sink_key.dtype,
            args_tail,
            grid,
        )
        if self._layout_sig != layout_sig:
            self._layout_sig = layout_sig
            self._sink_static_key = _sink_static_fingerprint(q2d, out2d, sink_key, lse2d, args_tail)
        args = (q2d, out2d, sink_key, lse2d, *args_tail)
        cache_key = (
            self._sink_static_key,
            *_sink_tensor_alignments(q2d, out2d, sink_key, lse2d),
        )
        if self._direct_runner is not None and self._direct_key == cache_key:
            stream_id = _current_raw_stream(query.device)
            try:
                _launch_cached_runner(self._direct_runner, args, stream_id)
                return True
            except Exception:
                self._direct_runner = None
                self._direct_key = None
        if not self._runner.run_cached(*args, grid=grid, cache_key=cache_key):
            self._runner(*args, grid=grid, cache_key=cache_key)
        runner = self._runner.cached_runner(grid=grid, cache_key=cache_key)
        if runner is not None:
            self._direct_runner = runner
            self._direct_key = cache_key
        return True
