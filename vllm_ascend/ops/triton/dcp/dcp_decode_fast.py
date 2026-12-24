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
* per-layer, per-stream workspaces hold flat BF16 send/recv payloads whose
  trailing block carries the exact FP32 LSE, so no cast/slice copies happen;
* the PCP all-gather calls a cached ``device_group._allgather_base`` with a
  reused ``AllgatherOptions(asyncOp=True)`` and falls back to
  ``torch.distributed.all_gather_into_tensor`` on unsupported backends;
* a BF16 combine kernel reads the raw FP32 LSE per rank and reproduces the
  legacy ``_fused_dcp_lse_combine_kernel`` math exactly, optionally folding
  the learned sink in the same launch with the same roundings as
  ``_triton_sink_apply``.

Only the eager, non-compiling, A5 BF16 decode-merge shape takes this path.
Anything else returns ``None`` before any collective and leaves the legacy
``dcp_a2a_fused`` path (or the existing sink launcher) in charge.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.sink import _SINK_BLOCK_ROWS, _triton_sink_apply
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

# Decode batches in this path are bounded by max_num_seqs; larger batches
# fall back to the generic path instead of growing workspaces without limit.
_MAX_FAST_DECODE_TOKENS = 16
_MAX_FAST_HEAD_DIM = 2048
# Pointer alignment used by Triton specialization checks.
_POINTER_ALIGNMENT = 16
# Static combine-key cache entries kept per workspace (no-out / out / sink).
_COMBINE_STATIC_KEY_LIMIT = 8
# Prefill PCP K/V gather kernel tile and eligibility bounds. Large prefills
# (32K prompt -> 40,960 local rows, 167.8 MB for K+V) fall back to two
# ``torch.index_select`` calls so the transient gather buffer stays small
# while prefill MoE runs.
_MAX_FAST_PREFILL_ROWS = 1 << 20
_MAX_FAST_PREFILL_ROWS_SMALL = 4096
_MAX_FAST_PREFILL_KV_BYTES = 32 * 1024 * 1024
_MAX_FAST_KV_ELEMS = 2048
_MAX_FAST_KV_TOTAL_ELEMS = 1 << 30
# Rows up to this bound may keep the 2D view/source cache in FastSinkApply;
# larger prefills rebuild views locally so layer query/output/LSE tensors are
# never pinned across MoE.
_SINK_VIEW_CACHE_MAX_ROWS = 4096
# Decode FIA .out direct write needs the FP32 LSE block aligned inside the flat
# send payload. Torch/NPU allocations are at least 512-byte aligned; require
# 16-byte view alignment and a 32-byte aligned LSE offset so the FIA output
# buffers satisfy the same alignment as standalone tensors.
_DIRECT_VIEW_ALIGNMENT = 16
_DIRECT_LSE_OFFSET_ALIGNMENT = 32
# Layout-keyed fused-sink eligibility cache bound on FastDcpDecodeMerge.
_SINK_ELIG_CACHE_LIMIT = 8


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


def _stable_tensor_fingerprint(tensor: torch.Tensor):
    """Fingerprint excluding the pointer address/alignment."""
    return (
        tensor.dtype,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.device,
    )


def _row_elems(num_tokens: int, num_heads: int, head_dim: int) -> int:
    """BF16 elements in one rank's flat ``[output | fp32 LSE]`` payload."""
    return num_tokens * num_heads * (head_dim + 2)


def _send_lse_offset(num_tokens: int, num_heads: int, head_dim: int) -> int:
    """Int32 offset of the FP32 LSE block inside the flat BF16 payload."""
    return (num_tokens * num_heads * head_dim) // 2


def _pack_static_fingerprint(attn_output, softmax_lse, send, send_f32, pack_tail):
    return _StaticKey(
        (
            _stable_tensor_fingerprint(attn_output),
            _stable_tensor_fingerprint(softmax_lse),
            _tensor_fingerprint(send),
            _tensor_fingerprint(send_f32),
            pack_tail,
        )
    )


def _pack_tensor_alignments(attn_output, softmax_lse):
    return (
        attn_output.data_ptr() % _POINTER_ALIGNMENT,
        softmax_lse.data_ptr() % _POINTER_ALIGNMENT,
    )


def _combine_static_fingerprint(recv, recv_f32, output, lse, combine_args):
    return _StaticKey(
        (
            _tensor_fingerprint(recv),
            _tensor_fingerprint(recv_f32),
            _stable_tensor_fingerprint(output),
            _stable_tensor_fingerprint(lse),
            _stable_tensor_fingerprint(combine_args[4]),  # query or dummy recv
            _stable_tensor_fingerprint(combine_args[5]),  # sink or dummy recv
            combine_args[6:],
        )
    )


def _combine_tensor_alignments(output, query_arg, sink_arg):
    return (
        output.data_ptr() % _POINTER_ALIGNMENT,
        query_arg.data_ptr() % _POINTER_ALIGNMENT,
        sink_arg.data_ptr() % _POINTER_ALIGNMENT,
    )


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
def _pack_dcp_output_fp32_lse_kernel(
    output_ptr,
    lse_ptr,
    send_ptr,
    send_lse_ptr,
    output_stride_t,
    output_stride_h,
    output_stride_d,
    lse_stride_t,
    lse_stride_h,
    send_lse_offset,
    head_dim,
    num_heads,
    total_rows,
    BLOCK_D: tl.constexpr,
):
    """Copy BF16 rows into the flat send payload and append raw FP32 LSE.

    ``send`` is one rank's ``[T*H*D bf16 output][T*H fp32 LSE]`` block; the
    FP32 LSE is stored verbatim at ``send_lse_ptr + send_lse_offset + row``
    where ``row = t * H + h`` matches the flat FIA output/LSE order.
    """
    program_idx = tl.program_id(0)
    num_programs = tl.num_programs(0)
    d_offsets = tl.arange(0, BLOCK_D)
    d_mask = d_offsets < head_dim

    for linear_idx in range(program_idx, total_rows, num_programs):
        token_idx = (linear_idx // num_heads).to(tl.int64)
        head_idx = (linear_idx % num_heads).to(tl.int64)
        row = linear_idx.to(tl.int64)
        output_offsets = token_idx * output_stride_t + head_idx * output_stride_h + d_offsets * output_stride_d
        output_row = tl.load(output_ptr + output_offsets, mask=d_mask, other=0.0)
        tl.store(send_ptr + row * head_dim + d_offsets, output_row, mask=d_mask)
        lse = tl.load(lse_ptr + token_idx * lse_stride_t + head_idx * lse_stride_h).to(tl.float32)
        tl.store(send_lse_ptr + send_lse_offset + row, lse)


@triton.jit
def _rtne_bf16_fp32(x):
    """Round FP32 to BF16 (round-to-nearest-even) and widen back exactly.

    Triton's optimizer folds ``x.to(tl.bfloat16).to(tl.float32)`` away, which
    breaks bitwise parity with the separate ``_triton_sink_apply`` kernel. The
    explicit integer round-to-nearest-even on the raw IEEE bits preserves the
    intermediate BF16 rounding the reference kernel performs.
    """
    bits = x.to(tl.int32, bitcast=True)
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & -65536
    return rounded.to(tl.float32, bitcast=True)


@triton.jit
def _fused_dcp_lse_combine_fp32_lse_kernel(
    recv_ptr,
    recv_lse_ptr,
    output_ptr,
    lse_out_ptr,
    query_ptr,
    sink_ptr,
    scale,
    recv_stride_rank,
    recv_lse_stride_rank,
    recv_lse_offset,
    output_stride_t,
    output_stride_h,
    output_stride_d,
    lse_out_stride_t,
    lse_out_stride_h,
    head_dim,
    num_heads,
    num_kv_heads,
    total_rows,
    DCP_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SINK: tl.constexpr,
    SINK_1D: tl.constexpr,
    GROUP: tl.constexpr,
):
    """Merge exact FP32 LSE rank contributions; optionally fold the sink.

    ``recv`` holds ``DCP_SIZE`` flat ``[T*H*D bf16 output][T*H fp32 LSE]``
    blocks. Output is BF16 ``[T, H, D]`` and merged LSE is separate FP32.
    The merge reproduces ``_fused_dcp_lse_combine_kernel`` (LSE_PACK_DIM=1,
    SCATTER_TOKENS=False, HAS_LOCAL=False, RETURN_LSE=True) exactly; the
    optional sink block reproduces ``_triton_sink_apply``'s BF16 roundings.
    """
    program_idx = tl.program_id(0)
    num_programs = tl.num_programs(0)
    d_offsets = tl.arange(0, BLOCK_D)
    d_mask = d_offsets < head_dim

    for linear_idx in range(program_idx, total_rows, num_programs):
        token_idx = (linear_idx // num_heads).to(tl.int64)
        head_idx = (linear_idx % num_heads).to(tl.int64)
        row = linear_idx.to(tl.int64)

        lse_max = -float("inf")
        for rank_idx in tl.static_range(DCP_SIZE):
            lse = tl.load(
                recv_lse_ptr + rank_idx * recv_lse_stride_rank + recv_lse_offset + row
            ).to(tl.float32)
            valid_lse = (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
            lse_max = tl.maximum(lse_max, tl.where(valid_lse, lse, -float("inf")))

        any_valid_lse = lse_max != -float("inf")
        safe_lse_max = tl.where(any_valid_lse, lse_max, 0.0)
        weight_sum = 0.0
        merged = tl.zeros([BLOCK_D], dtype=tl.float32)
        for rank_idx in tl.static_range(DCP_SIZE):
            recv_base = rank_idx * recv_stride_rank + row * head_dim
            lse = tl.load(
                recv_lse_ptr + rank_idx * recv_lse_stride_rank + recv_lse_offset + row
            ).to(tl.float32)
            valid_lse = (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
            weight = tl.where(valid_lse, tl.exp(lse - safe_lse_max), 0.0)
            partial_output = tl.load(
                recv_ptr + recv_base + d_offsets,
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
        merged_lse = tl.where(any_valid_lse, safe_lse_max + tl.log(denominator), -float("inf"))

        if HAS_SINK:
            if SINK_1D:
                sink_row = tl.load(sink_ptr + d_offsets, mask=d_mask, other=0.0).to(tl.bfloat16).to(tl.float32)
            else:
                kv_head = head_idx // GROUP
                sink_row = tl.load(
                    sink_ptr + kv_head * head_dim + d_offsets,
                    mask=d_mask,
                    other=0.0,
                ).to(tl.bfloat16).to(tl.float32)
            q_row = tl.load(query_ptr + row * head_dim + d_offsets, mask=d_mask, other=0.0).to(tl.float32)
            logit = tl.sum(q_row * sink_row, axis=0)
            # replicate the torch path's bf16 bmm output / factor / output
            # roundings bit-for-bit (see _triton_sink_apply)
            logit = _rtne_bf16_fp32(logit)
            factor = tl.sigmoid(merged_lse - logit * scale)
            factor = _rtne_bf16_fp32(factor)
            merged = _rtne_bf16_fp32(merged) * factor

        output_offsets = token_idx * output_stride_t + head_idx * output_stride_h + d_offsets * output_stride_d
        tl.store(output_ptr + output_offsets, merged, mask=d_mask)
        tl.store(lse_out_ptr + token_idx * lse_out_stride_t + head_idx * lse_out_stride_h, merged_lse)


@triton.jit
def _gather_kv_rows_kernel(
    k_ptr,
    v_ptr,
    k_out_ptr,
    v_out_ptr,
    idx_ptr,
    num_rows,
    kv_elems,
    BLOCK_ELEMS: tl.constexpr,
):
    """Gather K/V rows by index, copying both operands bit-identically."""
    program_idx = tl.program_id(0)
    num_programs = tl.num_programs(0)
    offsets = tl.arange(0, BLOCK_ELEMS)
    mask = offsets < kv_elems
    for row in range(program_idx, num_rows, num_programs):
        src_row = tl.load(idx_ptr + row).to(tl.int64)
        src_base = src_row * kv_elems
        dst_base = row.to(tl.int64) * kv_elems
        k_val = tl.load(k_ptr + src_base + offsets, mask=mask, other=0.0)
        v_val = tl.load(v_ptr + src_base + offsets, mask=mask, other=0.0)
        tl.store(k_out_ptr + dst_base + offsets, k_val, mask=mask)
        tl.store(v_out_ptr + dst_base + offsets, v_val, mask=mask)


class _DecodeWorkspace:
    __slots__ = (
        "send",
        "recv",
        "send_f32",
        "recv_f32",
        "send_out_view",
        "send_lse_view",
        "direct_views_ok",
        "output",
        "lse",
        "stream_id",
        "grid",
        "num_tokens",
        "num_heads",
        "head_dim",
        "world_size",
        "pack_tail",
        "pack_input_sig",
        "pack_static_key",
        "pack_runner",
        "pack_aligns",
        "combine_static_keys",
        "combine_runner",
        "combine_key",
        "combine_grid",
        "combine_sink_runner",
        "combine_sink_key",
        "combine_sink_grid",
        "pending_active",
        "pending_sink_fused",
        "pending_query",
        "pending_sink_key",
        "pending_scale",
        "pending_num_kv_heads",
        "pending_work",
    )

    def __init__(
        self,
        send,
        recv,
        send_f32,
        recv_f32,
        output,
        lse,
        stream_id,
        grid,
        num_tokens,
        num_heads,
        head_dim,
        world_size,
    ) -> None:
        self.send = send
        self.recv = recv
        self.send_f32 = send_f32
        self.recv_f32 = recv_f32
        # FIA .out direct-write destinations inside the flat payload:
        # [T*H*D bf16 output][T*H fp32 LSE].
        total_rows = int(num_tokens) * int(num_heads)
        lse_offset = _send_lse_offset(num_tokens, num_heads, head_dim)
        self.send_out_view = send[0, : total_rows * head_dim].view(num_tokens, num_heads, head_dim)
        self.send_lse_view = send_f32[0, lse_offset : lse_offset + total_rows].view(num_tokens, num_heads, 1)
        self.direct_views_ok = False
        self.output = output
        self.lse = lse
        self.stream_id = stream_id
        self.grid = grid
        self.num_tokens = num_tokens
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.world_size = world_size
        self.pack_tail = None
        self.pack_input_sig = None
        self.pack_static_key = None
        self.pack_runner = None
        self.pack_aligns = None
        self.combine_static_keys: dict[tuple, _StaticKey] = {}
        self.combine_runner = None
        self.combine_key = None
        self.combine_grid = None
        self.combine_sink_runner = None
        self.combine_sink_key = None
        self.combine_sink_grid = None
        self.pending_active = False
        self.pending_sink_fused = False
        self.pending_query = None
        self.pending_sink_key = None
        self.pending_scale = 0.0
        self.pending_num_kv_heads = 1
        self.pending_work = None


def _workspace_key(device, stream_id, num_tokens, num_heads, head_dim, dtype, world_size):
    return (device, stream_id, num_tokens, num_heads, head_dim, dtype, world_size)


def _direct_views_valid(ws: _DecodeWorkspace) -> bool:
    """Validate the flat workspace views used as FIA ``.out`` destinations.

    ``send_out_view`` must be the exact BF16 output block and
    ``send_lse_view`` the FP32 LSE block immediately after it, both contiguous
    with the alignment a standalone FIA output/LSE tensor would have.
    """
    out_view = ws.send_out_view
    lse_view = ws.send_lse_view
    if not isinstance(out_view, torch.Tensor) or not isinstance(lse_view, torch.Tensor):
        return False
    if tuple(out_view.shape) != (ws.num_tokens, ws.num_heads, ws.head_dim):
        return False
    if tuple(lse_view.shape) != (ws.num_tokens, ws.num_heads, 1):
        return False
    if not (
        ws.send.is_contiguous()
        and ws.send_f32.is_contiguous()
        and out_view.is_contiguous()
        and lse_view.is_contiguous()
    ):
        return False
    if ws.send_f32.data_ptr() != ws.send.data_ptr():
        return False
    if out_view.data_ptr() != ws.send.data_ptr():
        return False
    lse_bytes = _send_lse_offset(ws.num_tokens, ws.num_heads, ws.head_dim) * ws.send_f32.element_size()
    if lse_bytes % _DIRECT_LSE_OFFSET_ALIGNMENT != 0:
        return False
    if lse_view.data_ptr() != ws.send.data_ptr() + lse_bytes:
        return False
    if out_view.data_ptr() % _DIRECT_VIEW_ALIGNMENT != 0:
        return False
    if lse_view.data_ptr() % _DIRECT_VIEW_ALIGNMENT != 0:
        return False
    return True


def _pack_decode_args(attn_output: torch.Tensor, softmax_lse: torch.Tensor, send: torch.Tensor, send_f32=None) -> tuple:
    num_tokens, num_heads, head_dim = attn_output.shape
    total_rows = num_tokens * num_heads
    if send_f32 is None:
        send_f32 = send.view(torch.float32)
    # Flat layout: [T*H*D bf16 output][T*H fp32 LSE].
    return (
        attn_output,
        softmax_lse,
        send,
        send_f32,
        attn_output.stride(0),
        attn_output.stride(1),
        attn_output.stride(2),
        softmax_lse.stride(0),
        softmax_lse.stride(1),
        _send_lse_offset(num_tokens, num_heads, head_dim),
        head_dim,
        num_heads,
        total_rows,
        _next_power_of_2(head_dim),
    )


def _combine_decode_args(
    recv: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
    recv_f32=None,
    *,
    query: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
    scale: float = 0.0,
    num_kv_heads: int = 1,
) -> tuple:
    num_tokens, num_heads, head_dim = output.shape
    total_rows = num_tokens * num_heads
    dcp_size = recv.shape[0]
    if recv_f32 is None:
        recv_f32 = recv.view(torch.float32)
    has_sink = query is not None and sink is not None
    query_arg = query if has_sink else recv
    sink_arg = sink if has_sink else recv
    scale_arg = float(scale) if has_sink else 0.0
    nkv_arg = int(num_kv_heads) if has_sink else 1
    return (
        recv,
        recv_f32,
        output,
        lse,
        query_arg,
        sink_arg,
        scale_arg,
        recv.stride(0),
        recv_f32.stride(0),
        _send_lse_offset(num_tokens, num_heads, head_dim),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        lse.stride(0),
        lse.stride(1),
        head_dim,
        num_heads,
        nkv_arg,
        total_rows,
        dcp_size,
        _next_power_of_2(head_dim),
        has_sink,
        bool(has_sink and nkv_arg == 1),
        num_heads // nkv_arg if has_sink else 1,
    )


class _CachedAllGather:
    """Cached ``device_group._allgather_base`` launcher with async work.

    ``start`` returns the Work handle without waiting so callers can overlap
    the collective with independent work; ``finish`` waits on it. Any missing
    attribute or synchronous exception falls back to
    ``torch.distributed.all_gather_into_tensor(async_op=True)``.
    """

    def __init__(self, device_group) -> None:
        self.device_group = device_group
        self._options = None
        self._options_ready = False
        self._base_resolved = False
        self._base = None
        self.fallback_calls = 0

    def _resolve_base(self):
        if not self._base_resolved:
            self._base_resolved = True
            try:
                base = getattr(self.device_group, "_allgather_base", None)
                self._base = base if callable(base) else None
            except Exception:
                self._base = None
        return self._base

    def _get_options(self):
        if not self._options_ready:
            self._options_ready = True
            try:
                from torch.distributed.distributed_c10d import AllgatherOptions

                options = AllgatherOptions()
                options.asyncOp = True
                self._options = options
            except Exception:
                self._options = None
        return self._options

    def _fallback_start(self, recv, send):
        self.fallback_calls += 1
        if self.device_group is None:
            return dist.all_gather_into_tensor(recv, send, async_op=True)
        return dist.all_gather_into_tensor(recv, send, group=self.device_group, async_op=True)

    def start(self, recv, send):
        base = self._resolve_base()
        options = self._get_options()
        if base is not None:
            try:
                if options is not None:
                    return base(recv, send, options)
                return base(recv, send)
            except Exception:
                # Invalidate the private entrypoint and fall back once.
                self._base = None
        return self._fallback_start(recv, send)

    def finish(self, work) -> None:
        if work is not None:
            work.wait()

    def run(self, recv, send) -> None:
        self.finish(self.start(recv, send))


class PrefillKVGather:
    """Cached Triton K/V row gather for PCP prefill prefix selection.

    Allocates one transient ``(2, num_rows, kv_heads, head_dim)`` buffer per
    call (the caching allocator reuses it across layers) instead of two
    ``torch.index_select`` calls, and returns ``None`` for unsupported inputs
    so the caller keeps the legacy ``index_select`` path.
    """

    def __init__(self) -> None:
        self._runner = None
        self._device_props_ready = False
        self._vector_cores = 0
        self._layout_sig = None
        self._static_key = None

    @staticmethod
    def is_eligible(key, value, indices) -> bool:
        if not all(isinstance(t, torch.Tensor) for t in (key, value, indices)):
            return False
        if key.ndim != 3 or value.ndim != 3 or indices.ndim != 1:
            return False
        if key.shape != value.shape or key.dtype != value.dtype:
            return False
        if indices.dtype not in (torch.int32, torch.int64):
            return False
        if key.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        if key.device != value.device or key.device != indices.device:
            return False
        if not _is_npu_device(key.device):
            return False
        if not (key.is_contiguous() and value.is_contiguous() and indices.is_contiguous()):
            return False
        if not is_950():
            return False
        num_rows = int(indices.numel())
        src_rows, kv_heads, head_dim = key.shape
        kv_elems = int(kv_heads) * int(head_dim)
        if num_rows <= 0 or num_rows > _MAX_FAST_PREFILL_ROWS:
            return False
        if num_rows > _MAX_FAST_PREFILL_ROWS_SMALL:
            return False
        if src_rows <= 0 or kv_elems <= 0 or kv_elems > _MAX_FAST_KV_ELEMS:
            return False
        if num_rows * kv_elems > _MAX_FAST_KV_TOTAL_ELEMS:
            return False
        kv_bytes = num_rows * kv_elems * int(key.element_size()) * 2
        if kv_bytes > _MAX_FAST_PREFILL_KV_BYTES:
            return False
        return True

    def _ensure_device_props(self) -> int:
        if not self._device_props_ready:
            init_device_properties_triton()
            self._vector_cores = int(get_vectorcore_num())
            self._device_props_ready = True
        return self._vector_cores

    def run(self, key, value, indices):
        if not self.is_eligible(key, value, indices):
            return None
        num_rows = int(indices.numel())
        kv_heads, head_dim = int(key.shape[1]), int(key.shape[2])
        kv_elems = kv_heads * head_dim
        block_elems = _next_power_of_2(kv_elems)
        vector_cores = self._ensure_device_props()
        kv_out = torch.empty((2, num_rows, kv_heads, head_dim), dtype=key.dtype, device=key.device)
        k_out, v_out = kv_out[0], kv_out[1]
        grid = (min(num_rows, vector_cores) if vector_cores > 0 else num_rows, 1, 1)
        if self._runner is None:
            self._runner = CachedTritonRunner(_gather_kv_rows_kernel)
        args = (key, value, k_out, v_out, indices, num_rows, kv_elems, block_elems)
        layout_sig = (
            key.dtype,
            key.shape,
            k_out.shape,
            indices.dtype,
            indices.shape,
            key.device,
            grid,
        )
        if self._layout_sig != layout_sig:
            self._layout_sig = layout_sig
            self._static_key = _StaticKey(
                (
                    key.dtype,
                    tuple(key.shape),
                    tuple(key.stride()),
                    tuple(k_out.shape),
                    tuple(k_out.stride()),
                    indices.dtype,
                    tuple(indices.shape),
                    tuple(indices.stride()),
                    key.device,
                    num_rows,
                    kv_elems,
                    block_elems,
                    grid,
                )
            )
        cache_key = (
            self._static_key,
            key.data_ptr() % _POINTER_ALIGNMENT,
            value.data_ptr() % _POINTER_ALIGNMENT,
            k_out.data_ptr() % _POINTER_ALIGNMENT,
            v_out.data_ptr() % _POINTER_ALIGNMENT,
            indices.data_ptr() % _POINTER_ALIGNMENT,
        )
        self._runner(*args, grid=grid, cache_key=cache_key)
        return k_out, v_out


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
        self._sink_combine_runner: CachedTritonRunner | None = None
        self._all_gather = _CachedAllGather(device_group)
        self._device_props_ready = False
        self._vector_cores = 0
        # Steady-state fast-path caches. Static topology eligibility never
        # changes for a helper instance; the last workspace and fused-sink
        # layout decisions are reused across layers without re-running the
        # full checks on every decode step.
        self._static_eligible: bool | None = None
        self._last_workspace: _DecodeWorkspace | None = None
        self._last_workspace_key: tuple | None = None
        self._sink_elig_cache: dict[tuple, bool] = {}

    @staticmethod
    def shape_is_eligible(
        num_tokens: int,
        num_heads: int,
        head_dim: int,
        output_dtype: torch.dtype = torch.bfloat16,
        lse_dtype: torch.dtype = torch.float32,
    ) -> bool:
        if num_tokens <= 0 or num_tokens > _MAX_FAST_DECODE_TOKENS or num_heads <= 0:
            return False
        if head_dim <= 0 or head_dim > _MAX_FAST_HEAD_DIM or head_dim % 2 != 0:
            return False
        return output_dtype == torch.bfloat16 and lse_dtype == torch.float32

    def _static_eligible_ok(self) -> bool:
        """Cache the topology/target half of eligibility once per helper."""
        cached = self._static_eligible
        if cached is None:
            pcp_world = getattr(self.pcp_group, "world_size", 0) if self.pcp_group is not None else 0
            cached = bool(
                self.enabled
                and self.dcp_size == 1
                and self.pcp_group is not None
                and pcp_world > 1
                and self.device_group is not None
                and is_950()
            )
            self._static_eligible = cached
        return cached

    def is_eligible(
        self,
        attn_output,
        softmax_lse,
        *,
        scatter_size: int | None = None,
        capturing: bool | None = None,
        compiling: bool | None = None,
    ) -> bool:
        if not self._static_eligible_ok():
            return False
        effective_scatter = self.dcp_size if scatter_size is None else scatter_size
        if effective_scatter != 1:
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
        if not self.shape_is_eligible(num_tokens, num_heads, head_dim, attn_output.dtype, softmax_lse.dtype):
            return False
        if softmax_lse.shape != (num_tokens, num_heads, 1):
            return False
        if not attn_output.is_contiguous() or not softmax_lse.is_contiguous():
            return False
        if attn_output.device != softmax_lse.device or not _is_npu_device(attn_output.device):
            return False
        return True

    @staticmethod
    def fused_sink_eligible(query, sink_key, scale, num_heads, num_kv_heads, num_tokens) -> bool:
        if num_tokens <= 0 or num_heads <= 0 or num_kv_heads <= 0:
            return False
        if isinstance(num_kv_heads, bool) or not isinstance(num_kv_heads, int):
            return False
        if num_heads % num_kv_heads != 0:
            return False
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            return False
        if not isinstance(query, torch.Tensor) or not isinstance(sink_key, torch.Tensor):
            return False
        if query.ndim != 3 or sink_key.ndim != 2:
            return False
        tokens, heads, head_dim = query.shape
        if tokens != num_tokens or heads != num_heads:
            return False
        if not FastDcpDecodeMerge.shape_is_eligible(num_tokens, num_heads, head_dim, query.dtype):
            return False
        if query.dtype != torch.bfloat16:
            return False
        if sink_key.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            return False
        if tuple(sink_key.shape) != (num_kv_heads, head_dim):
            return False
        if not (query.is_contiguous() and sink_key.is_contiguous()):
            return False
        if query.device != sink_key.device or not _is_npu_device(query.device):
            return False
        return True

    @staticmethod
    def _unpack_sink(sink):
        if sink is None:
            return None
        if not isinstance(sink, (tuple, list)) or len(sink) != 4:
            return None
        return tuple(sink)

    def _resolve_sink_for_device(self, device, num_heads, num_tokens, sink):
        bundle = self._unpack_sink(sink)
        if bundle is None:
            return False, None, None, 0.0, 1
        query, sink_key, scale, num_kv_heads = bundle
        if not isinstance(query, torch.Tensor) or not isinstance(sink_key, torch.Tensor):
            return False, None, None, 0.0, 1
        if isinstance(num_kv_heads, bool) or not isinstance(num_kv_heads, int):
            return False, None, None, 0.0, 1
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            return False, None, None, 0.0, 1
        layout_key = (
            int(num_tokens),
            int(num_heads),
            int(num_kv_heads),
            query.dtype,
            query.device,
            tuple(query.shape),
            tuple(query.stride()),
            bool(query.is_contiguous()),
            sink_key.dtype,
            sink_key.device,
            tuple(sink_key.shape),
            tuple(sink_key.stride()),
            bool(sink_key.is_contiguous()),
            device,
            type(scale).__name__,
            float(scale),
        )
        eligible = self._sink_elig_cache.get(layout_key)
        if eligible is None:
            eligible = bool(
                query.device == device
                and self.fused_sink_eligible(query, sink_key, scale, num_heads, num_kv_heads, num_tokens)
            )
            if len(self._sink_elig_cache) >= _SINK_ELIG_CACHE_LIMIT:
                self._sink_elig_cache.clear()
            self._sink_elig_cache[layout_key] = eligible
        if not eligible:
            return False, None, None, 0.0, 1
        return True, query, sink_key, float(scale), int(num_kv_heads)

    def _resolve_sink(self, attn_output, num_heads, num_tokens, sink):
        return self._resolve_sink_for_device(attn_output.device, num_heads, num_tokens, sink)

    def _ensure_device_props(self) -> int:
        if not self._device_props_ready:
            init_device_properties_triton()
            self._vector_cores = int(get_vectorcore_num())
            self._device_props_ready = True
        return self._vector_cores

    def _workspace_for_shape(
        self,
        device,
        num_tokens: int,
        num_heads: int,
        head_dim: int,
        dtype,
        world_size: int,
    ) -> _DecodeWorkspace:
        stream_id = _current_raw_stream(device)
        key = _workspace_key(device, stream_id, num_tokens, num_heads, head_dim, dtype, world_size)
        if key == self._last_workspace_key and self._last_workspace is not None:
            return self._last_workspace
        workspace = self._workspaces.get(key)
        if workspace is None:
            vector_cores = self._ensure_device_props()
            total_rows = int(num_tokens) * int(num_heads)
            cores = vector_cores if vector_cores > 0 else total_rows
            grid = (min(total_rows, cores), 1, 1)
            row_elems = _row_elems(num_tokens, num_heads, head_dim)
            send = torch.empty((1, row_elems), dtype=torch.bfloat16, device=device)
            recv = torch.empty((world_size, row_elems), dtype=torch.bfloat16, device=device)
            send_f32 = send.view(torch.float32)
            recv_f32 = recv.view(torch.float32)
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
            workspace = _DecodeWorkspace(
                send=send,
                recv=recv,
                send_f32=send_f32,
                recv_f32=recv_f32,
                output=output,
                lse=lse,
                stream_id=stream_id,
                grid=grid,
                num_tokens=num_tokens,
                num_heads=num_heads,
                head_dim=head_dim,
                world_size=world_size,
            )
            workspace.direct_views_ok = _direct_views_valid(workspace)
            self._workspaces[key] = workspace
        self._last_workspace_key = key
        self._last_workspace = workspace
        return workspace

    def _get_workspace(
        self,
        attn_output: torch.Tensor,
        softmax_lse: torch.Tensor,
        world_size: int,
    ) -> _DecodeWorkspace:
        num_tokens, num_heads, head_dim = attn_output.shape
        return self._workspace_for_shape(
            attn_output.device,
            int(num_tokens),
            int(num_heads),
            int(head_dim),
            attn_output.dtype,
            world_size,
        )

    def prepare_attention_destination(
        self,
        num_tokens: int,
        num_heads: int,
        head_dim: int,
        dtype=torch.bfloat16,
        lse_dtype=torch.float32,
        device=None,
        *,
        capturing: bool | None = None,
        compiling: bool | None = None,
        sink=None,
        out=None,
    ) -> _DecodeWorkspace | None:
        """Resolve a direct-write FIA destination workspace or return None.

        Runs the same pre-collective eligibility as :meth:`is_eligible`
        without needing attention output tensors: the caller asks FIA to write
        output/LSE straight into ``ws.send_out_view`` / ``ws.send_lse_view``.
        No pack kernel and no collective are launched here.
        """
        if not self._static_eligible_ok():
            return None
        if capturing is None:
            capturing = is_graph_capturing()
        if capturing:
            return None
        if compiling is None:
            compiling = is_torch_compiling()
        if compiling:
            return None
        if device is None or not _is_npu_device(device):
            return None
        if not self.shape_is_eligible(num_tokens, num_heads, head_dim, dtype, lse_dtype):
            return None
        world_size = int(self.pcp_group.world_size)
        ws = self._workspace_for_shape(device, num_tokens, num_heads, head_dim, dtype, world_size)
        if ws is None or not ws.direct_views_ok:
            return None
        sink_fused, query, sink_key, scale, num_kv_heads = self._resolve_sink_for_device(
            device, num_heads, num_tokens, sink
        )
        ws.pending_active = True
        ws.pending_sink_fused = sink_fused
        ws.pending_query = query
        ws.pending_sink_key = sink_key
        ws.pending_scale = scale
        ws.pending_num_kv_heads = num_kv_heads
        ws.pending_work = None
        return ws

    def _launch_pack(self, ws: _DecodeWorkspace, attn_output: torch.Tensor, softmax_lse: torch.Tensor) -> None:
        if self._pack_runner is None:
            self._pack_runner = CachedTritonRunner(_pack_dcp_output_fp32_lse_kernel)
        input_sig = (
            attn_output.dtype,
            attn_output.shape,
            attn_output.stride(),
            attn_output.device,
            softmax_lse.dtype,
            softmax_lse.shape,
            softmax_lse.stride(),
            softmax_lse.device,
        )
        if ws.pack_tail is None or ws.pack_input_sig != input_sig:
            full_args = _pack_decode_args(attn_output, softmax_lse, ws.send, ws.send_f32)
            ws.pack_tail = full_args[4:]
            ws.pack_input_sig = input_sig
            ws.pack_static_key = _pack_static_fingerprint(
                attn_output, softmax_lse, ws.send, ws.send_f32, ws.pack_tail
            )
        pack_args = (attn_output, softmax_lse, ws.send, ws.send_f32, *ws.pack_tail)
        pack_aligns = _pack_tensor_alignments(attn_output, softmax_lse)
        if ws.pack_runner is not None and ws.pack_aligns == pack_aligns:
            try:
                _launch_cached_runner(ws.pack_runner, pack_args, ws.stream_id)
                return
            except Exception:
                ws.pack_runner = None
                ws.pack_aligns = None
        cache_key = (ws.pack_static_key, *pack_aligns)
        self._pack_runner(*pack_args, grid=ws.grid, cache_key=cache_key)
        runner = self._pack_runner.cached_runner(grid=ws.grid, cache_key=cache_key)
        if runner is not None:
            ws.pack_runner = runner
            ws.pack_aligns = pack_aligns

    def _launch_combine(self, ws: _DecodeWorkspace, args: tuple, cache_key, sink_fused: bool) -> None:
        if sink_fused:
            owner = self._sink_combine_runner
            if owner is None:
                owner = CachedTritonRunner(_fused_dcp_lse_combine_fp32_lse_kernel)
                self._sink_combine_runner = owner
            direct_runner = ws.combine_sink_runner
            direct_key = ws.combine_sink_key
            direct_grid = ws.combine_sink_grid
        else:
            owner = self._combine_runner
            if owner is None:
                owner = CachedTritonRunner(_fused_dcp_lse_combine_fp32_lse_kernel)
                self._combine_runner = owner
            direct_runner = ws.combine_runner
            direct_key = ws.combine_key
            direct_grid = ws.combine_grid
        if direct_runner is not None and direct_key == cache_key and direct_grid == ws.grid:
            try:
                _launch_cached_runner(direct_runner, args, ws.stream_id)
                return
            except Exception:
                if sink_fused:
                    ws.combine_sink_runner = None
                    ws.combine_sink_key = None
                    ws.combine_sink_grid = None
                else:
                    ws.combine_runner = None
                    ws.combine_key = None
                    ws.combine_grid = None
        owner(*args, grid=ws.grid, cache_key=cache_key)
        runner = owner.cached_runner(grid=ws.grid, cache_key=cache_key)
        if runner is not None:
            if sink_fused:
                ws.combine_sink_runner = runner
                ws.combine_sink_key = cache_key
                ws.combine_sink_grid = ws.grid
            else:
                ws.combine_runner = runner
                ws.combine_key = cache_key
                ws.combine_grid = ws.grid

    def _resolve_out(self, ws: _DecodeWorkspace, out) -> torch.Tensor:
        if (
            isinstance(out, torch.Tensor)
            and out.dtype == torch.bfloat16
            and out.device == ws.output.device
            and out.shape == ws.output.shape
            and out.is_contiguous()
        ):
            return out
        return ws.output

    def _prepare_eligible(self, attn_output, softmax_lse, sink) -> _DecodeWorkspace:
        num_tokens, num_heads, head_dim = attn_output.shape
        world_size = int(self.pcp_group.world_size)
        sink_fused, query, sink_key, scale, num_kv_heads = self._resolve_sink(
            attn_output, num_heads, num_tokens, sink
        )
        ws = self._get_workspace(attn_output, softmax_lse, world_size)
        self._launch_pack(ws, attn_output, softmax_lse)
        ws.pending_active = True
        ws.pending_sink_fused = sink_fused
        ws.pending_query = query
        ws.pending_sink_key = sink_key
        ws.pending_scale = scale
        ws.pending_num_kv_heads = num_kv_heads
        ws.pending_work = None
        return ws

    def prepare(self, attn_output: torch.Tensor, softmax_lse: torch.Tensor, sink=None):
        """Eligibility, workspace selection and pack; returns workspace or None."""
        if not self.is_eligible(attn_output, softmax_lse):
            return None
        return self._prepare_eligible(attn_output, softmax_lse, sink)

    def launch_all_gather_workspace(self, ws: _DecodeWorkspace):
        """Enqueue the PCP all-gather on the current stream; returns Work."""
        if ws is None:
            raise ValueError("FastDcpDecodeMerge.launch_all_gather_workspace requires a workspace.")
        gather = getattr(self, "_all_gather", None)
        if gather is None:
            gather = _CachedAllGather(self.device_group)
            self._all_gather = gather
        work = gather.start(ws.recv, ws.send)
        ws.pending_work = work
        return work

    def finish_workspace(self, ws: _DecodeWorkspace, sink=None, out=None):
        """Wait for the all-gather, run the combine (optionally fused sink)."""
        if ws is None:
            raise ValueError("FastDcpDecodeMerge.finish_workspace requires a workspace.")
        # The sink decision was made in prepare() before any collective started;
        # ``sink`` is accepted for API symmetry and must match that decision.
        sink_fused = bool(ws.pending_sink_fused)
        query = ws.pending_query if sink_fused else None
        sink_key = ws.pending_sink_key if sink_fused else None
        scale = ws.pending_scale if sink_fused else 0.0
        num_kv_heads = ws.pending_num_kv_heads if sink_fused else 1
        ws.pending_active = False
        ws.pending_sink_fused = False
        ws.pending_query = None
        ws.pending_sink_key = None
        ws.pending_scale = 0.0
        ws.pending_num_kv_heads = 1
        work = ws.pending_work
        ws.pending_work = None
        if work is not None:
            gather = getattr(self, "_all_gather", None)
            if gather is not None:
                gather.finish(work)
        output = self._resolve_out(ws, out)
        args = _combine_decode_args(
            ws.recv,
            output,
            ws.lse,
            ws.recv_f32,
            query=query,
            sink=sink_key,
            scale=scale,
            num_kv_heads=num_kv_heads,
        )
        layout_sig = (
            output.dtype,
            output.shape,
            output.stride(),
            output.device,
            sink_fused,
            (query.dtype, query.shape, query.stride(), query.device) if sink_fused else None,
            (sink_key.dtype, sink_key.shape, sink_key.stride(), sink_key.device) if sink_fused else None,
            scale,
            num_kv_heads,
        )
        static_key = ws.combine_static_keys.get(layout_sig)
        if static_key is None:
            static_key = _combine_static_fingerprint(ws.recv, ws.recv_f32, output, ws.lse, args)
            if len(ws.combine_static_keys) >= _COMBINE_STATIC_KEY_LIMIT:
                ws.combine_static_keys.clear()
            ws.combine_static_keys[layout_sig] = static_key
        query_arg = args[4]
        sink_arg = args[5]
        aligns = _combine_tensor_alignments(output, query_arg, sink_arg)
        cache_key = (static_key, *aligns)
        self._launch_combine(ws, args, cache_key, sink_fused)
        return output, ws.lse, sink_fused

    def merge(
        self,
        attn_output: torch.Tensor,
        softmax_lse: torch.Tensor,
        *,
        scatter_size: int | None = None,
        capturing: bool | None = None,
        compiling: bool | None = None,
        sink=None,
        out=None,
    ) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
        """Return ``(merged_bf16_output, merged_fp32_lse, sink_fused)`` or None.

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
        ws = self._prepare_eligible(attn_output, softmax_lse, sink)
        self.launch_all_gather_workspace(ws)
        return self.finish_workspace(ws, sink=sink, out=out)

    def merge_prepacked(
        self,
        ws: _DecodeWorkspace,
        query: torch.Tensor | None = None,
        sink=None,
        out=None,
    ):
        """Merge a workspace whose send buffer was filled directly by FIA.

        The caller first called :meth:`prepare_attention_destination` (which
        selected the workspace and sink layout before any collective) and then
        wrote BF16 output + FP32 LSE into ``ws.send_out_view`` /
        ``ws.send_lse_view``. This launches the same PCP all-gather and combine
        (+fused sink) as :meth:`merge`, without the pack launch.
        """
        if ws is None:
            raise ValueError("FastDcpDecodeMerge.merge_prepacked requires a workspace.")
        if not ws.pending_active:
            sink_fused, sink_query, sink_key, scale, num_kv_heads = self._resolve_sink_for_device(
                ws.output.device, ws.num_heads, ws.num_tokens, sink
            )
            ws.pending_active = True
            ws.pending_sink_fused = sink_fused
            ws.pending_query = sink_query
            ws.pending_sink_key = sink_key
            ws.pending_scale = scale
            ws.pending_num_kv_heads = num_kv_heads
            ws.pending_work = None
        self.launch_all_gather_workspace(ws)
        return self.finish_workspace(ws, sink=sink, out=out)


class _PreparedSinkLayout:
    """Static sink layout validated once per prefill step.

    Holds everything that does not depend on the per-layer tensor addresses:
    launch grid, constexpr tail args, the layout signature used for mismatch
    detection and the Triton static specialization key (dtype/shape/stride/
    device + static args, excluding pointer alignments).
    """

    __slots__ = (
        "num_tokens",
        "num_heads",
        "num_kv_heads",
        "head_dim",
        "num_rows",
        "grid",
        "args_tail",
        "layout_sig",
        "static_key",
        "stream_id",
    )

    def __init__(
        self,
        num_tokens: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        num_rows: int,
        grid: tuple[int, int, int],
        args_tail: tuple,
        layout_sig: tuple,
        static_key,
        stream_id,
    ) -> None:
        self.num_tokens = num_tokens
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_rows = num_rows
        self.grid = grid
        self.args_tail = args_tail
        self.layout_sig = layout_sig
        self.static_key = static_key
        self.stream_id = stream_id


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
        self._elig_sig = None
        self._elig_result = False
        self._query_source = None
        self._q2d = None
        self._out_source = None
        self._out2d = None
        self._lse_source = None
        self._lse2d = None
        self._direct_runner = None
        self._direct_key = None

    def _clear_view_cache(self) -> None:
        """Drop cached views and their source tensor references."""
        self._query_source = None
        self._q2d = None
        self._out_source = None
        self._out2d = None
        self._lse_source = None
        self._lse2d = None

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
        def _fingerprint(tensor):
            return _stable_tensor_fingerprint(tensor) if isinstance(tensor, torch.Tensor) else None

        elig_sig = (
            _fingerprint(query),
            _fingerprint(attn_output),
            _fingerprint(lse),
            _fingerprint(sink_key),
            num_tokens,
            num_heads,
            num_kv_heads,
            head_dim,
            (type(scale).__name__, scale) if isinstance(scale, (bool, int, float)) else (type(scale).__name__, repr(scale)),
        )
        if self._elig_sig == elig_sig:
            eligible = self._elig_result
        else:
            eligible = self.is_eligible(
                query,
                attn_output,
                lse,
                sink_key,
                scale,
                num_tokens,
                num_heads,
                num_kv_heads,
                head_dim,
            )
            self._elig_sig = elig_sig
            self._elig_result = eligible
        if not eligible:
            return False
        num_rows = num_tokens * num_heads
        if self._runner is None:
            self._runner = CachedTritonRunner(_triton_sink_apply)
        expected_2d = (num_rows, head_dim)
        expected_lse_shape = (num_tokens, num_heads)
        if num_rows <= _SINK_VIEW_CACHE_MAX_ROWS:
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
            if lse is self._lse_source and self._lse2d is not None and self._lse2d.shape == expected_lse_shape:
                lse2d = self._lse2d
            else:
                lse2d = lse.view(num_tokens, num_heads)
                self._lse_source = lse
                self._lse2d = lse2d
        else:
            # Large prefill: never retain views/sources across layers/MoE.
            q2d = query.view(num_rows, head_dim)
            out2d = attn_output.view(num_rows, head_dim)
            lse2d = lse.view(num_tokens, num_heads)
            self._clear_view_cache()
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

    def prepare(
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
    ) -> _PreparedSinkLayout | None:
        """Validate a sink layout once and build a reusable prepared state."""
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
            return None
        num_rows = num_tokens * num_heads
        q2d = query.view(num_rows, head_dim)
        out2d = attn_output.view(num_rows, head_dim)
        lse2d = lse.view(num_tokens, num_heads)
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
            attn_output.shape,
            attn_output.dtype,
            attn_output.device,
            lse.shape,
            lse.dtype,
            lse.device,
            sink_key.shape,
            sink_key.dtype,
            sink_key.device,
            args_tail,
            grid,
        )
        static_key = _sink_static_fingerprint(q2d, out2d, sink_key, lse2d, args_tail)
        return _PreparedSinkLayout(
            num_tokens=num_tokens,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_rows=num_rows,
            grid=grid,
            args_tail=args_tail,
            layout_sig=layout_sig,
            static_key=static_key,
            stream_id=_current_raw_stream(query.device),
        )

    def apply_prepared(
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
        prepared_state: _PreparedSinkLayout | None,
    ) -> bool:
        """Launch the sink kernel using a layout validated in ``prepare``.

        Rebuilds only per-layer 2D views and pointer alignments. Any layout
        mismatch or validation failure delegates to the full ``apply`` path.
        """
        if not isinstance(prepared_state, _PreparedSinkLayout):
            return self.apply(
                query, attn_output, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim
            )
        if not all(isinstance(t, torch.Tensor) for t in (query, attn_output, lse, sink_key)):
            return self.apply(
                query, attn_output, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim
            )
        prep = prepared_state
        if (
            num_tokens != prep.num_tokens
            or num_heads != prep.num_heads
            or num_kv_heads != prep.num_kv_heads
            or head_dim != prep.head_dim
            or scale != prep.args_tail[0]
        ):
            return self.apply(
                query, attn_output, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim
            )
        try:
            layout_sig = (
                query.shape,
                query.dtype,
                query.device,
                attn_output.shape,
                attn_output.dtype,
                attn_output.device,
                lse.shape,
                lse.dtype,
                lse.device,
                sink_key.shape,
                sink_key.dtype,
                sink_key.device,
                prep.args_tail,
                prep.grid,
            )
        except Exception:
            return self.apply(
                query, attn_output, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim
            )
        if layout_sig != prep.layout_sig or not (
            query.is_contiguous()
            and attn_output.is_contiguous()
            and lse.is_contiguous()
            and sink_key.is_contiguous()
        ):
            return self.apply(
                query, attn_output, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim
            )
        try:
            q2d = query.view(prep.num_rows, prep.head_dim)
            out2d = attn_output.view(prep.num_rows, prep.head_dim)
            lse2d = lse.view(prep.num_tokens, prep.num_heads)
        except Exception:
            return self.apply(
                query, attn_output, lse, sink_key, scale, num_tokens, num_heads, num_kv_heads, head_dim
            )
        if self._runner is None:
            self._runner = CachedTritonRunner(_triton_sink_apply)
        args = (q2d, out2d, sink_key, lse2d, *prep.args_tail)
        cache_key = (
            prep.static_key,
            *_sink_tensor_alignments(q2d, out2d, sink_key, lse2d),
        )
        if self._direct_runner is not None and self._direct_key == cache_key:
            try:
                _launch_cached_runner(self._direct_runner, args, prep.stream_id)
                return True
            except Exception:
                self._direct_runner = None
                self._direct_key = None
        if not self._runner.run_cached(*args, grid=prep.grid, cache_key=cache_key):
            self._runner(*args, grid=prep.grid, cache_key=cache_key)
        runner = self._runner.cached_runner(grid=prep.grid, cache_key=cache_key)
        if runner is not None:
            self._direct_runner = runner
            self._direct_key = cache_key
        return True
