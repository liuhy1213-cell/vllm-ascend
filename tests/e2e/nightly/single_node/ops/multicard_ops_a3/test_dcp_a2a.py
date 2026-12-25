# SPDX-License-Identifier: Apache-2.0

import random
import time
import traceback
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    init_distributed_environment,
    init_model_parallel_group,
)

from vllm_ascend.ops.triton.dcp import dcp_a2a, dcp_decode_fast
from vllm_ascend.ops.triton.sink import sink_apply_triton
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.utils import enable_custom_op

enable_custom_op()


def _reference_merge(output: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(lse)
    safe_lse = lse.masked_fill(~finite, float("-inf"))
    weights = torch.nan_to_num(torch.softmax(safe_lse, dim=0), nan=0.0)
    safe_output = torch.where(finite.unsqueeze(-1), output.float(), 0.0)
    return (safe_output * weights.unsqueeze(-1)).sum(0).to(output.dtype)


def _reference_lse(lse: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(lse)
    return torch.logsumexp(lse.masked_fill(~finite, float("-inf")), dim=0)


def _assert_exact(actual: torch.Tensor, expected: torch.Tensor, what: str) -> None:
    if not torch.equal(actual, expected):
        diff = (actual.float() - expected.float()).abs()
        finite = torch.isfinite(diff)
        max_diff = float(diff[finite].max().item()) if finite.any() else float("nan")
        mismatch = int((actual != expected).sum().item())
        raise AssertionError(f"{what}: {mismatch} mismatches, max abs diff {max_diff}")


@torch.inference_mode()
def _worker(rank: int, world_size: int, port: int, result_queue: mp.SimpleQueue) -> None:
    dcp_group = None
    decisions = {}
    try:
        torch_npu.npu.set_device(rank)
        init_device_properties_triton()
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            local_rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            backend="hccl",
        )
        dcp_group = init_model_parallel_group(
            [list(range(world_size))],
            local_rank=rank,
            backend="hccl",
            group_name="dcp_a2a_test",
            use_device_communicator=True,
        )

        for scatter_dim in (0, 1):
            torch.manual_seed(2026 + scatter_dim)
            num_tokens, num_heads, head_dim = (4, 4, 96) if scatter_dim == 0 else (3, 8, 128)
            sender_outputs = torch.randn(
                world_size,
                num_tokens,
                num_heads,
                head_dim,
                dtype=torch.bfloat16,
                device="npu",
            )
            sender_lses = torch.randn(
                world_size,
                num_tokens,
                num_heads,
                1,
                dtype=torch.float32,
                device="npu",
            )
            sender_lses += torch.arange(world_size, dtype=torch.float32, device="npu").view(-1, 1, 1, 1)

            actual = torch.ops.vllm.dcp_a2a_fused(
                sender_outputs[rank].contiguous(),
                sender_lses[rank].contiguous(),
                world_size,
                scatter_dim,
                dcp_group.unique_name,
            )

            if scatter_dim == 0:
                local_tokens = num_tokens // world_size
                token_slice = slice(rank * local_tokens, (rank + 1) * local_tokens)
                expected = _reference_merge(
                    sender_outputs[:, token_slice],
                    sender_lses[:, token_slice, :, 0],
                )
            else:
                local_heads = num_heads // world_size
                head_slice = slice(rank * local_heads, (rank + 1) * local_heads)
                expected = _reference_merge(
                    sender_outputs[:, :, head_slice],
                    sender_lses[:, :, head_slice, 0],
                )

            torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
            # Deferred communication returns all history shards; current KV
            # is supplied once after the stream join.
            recv = torch.ops.vllm.dcp_a2a_fused(
                sender_outputs[rank].float(),
                sender_lses[rank].contiguous(),
                world_size,
                scatter_dim,
                dcp_group.unique_name,
                defer_combine=True,
            )
            local = torch.full_like(expected, 2.0, dtype=torch.float32)
            local_lse = torch.zeros((*expected.shape[:2], 1), device="npu")
            combined = dcp_a2a.fused_dcp_lse_combine(
                recv,
                head_dim,
                scatter_dim,
                local_output=local,
                local_lse=local_lse,
            )
            history = sender_outputs[:, token_slice] if scatter_dim == 0 else sender_outputs[:, :, head_slice]
            history_lse = sender_lses[:, token_slice] if scatter_dim == 0 else sender_lses[:, :, head_slice]
            expected_combined = _reference_merge(
                torch.cat((history.float(), local.unsqueeze(0))),
                torch.cat((history_lse, local_lse.unsqueeze(0)))[..., 0],
            )
            torch.testing.assert_close(combined, expected_combined, atol=1e-4, rtol=1e-4)
            torch.distributed.barrier(group=dcp_group.device_group)

        # Eager fast exact-FP32-LSE merge over the real 2-rank HCCL group,
        # compared with the legacy FP32 PCP path and an independent reference.
        for num_tokens in (1, 4, 16):
            torch.manual_seed(9_000 + num_tokens)
            num_heads, head_dim = 12, 128
            sender_outputs = torch.randn(
                world_size,
                num_tokens,
                num_heads,
                head_dim,
                dtype=torch.bfloat16,
                device="npu",
            )
            sender_lses = (
                torch.randn(
                    world_size,
                    num_tokens,
                    num_heads,
                    1,
                    dtype=torch.float32,
                    device="npu",
                )
                * 3.0
            )
            if num_tokens == 4:
                # Exercise invalid-LSE masking through a real collective too.
                sender_lses[0, 0, 0, 0] = float("nan")
                sender_outputs[0, 0, 0] = float("nan")
                sender_lses[:, 1, 1, 0] = float("-inf")
                sender_outputs[:, 1, 1] = float("nan")

            legacy = torch.ops.vllm.dcp_a2a_fused(
                sender_outputs[rank].float(),
                sender_lses[rank].contiguous(),
                1,
                1,
                dcp_group.unique_name,
                dcp_group.unique_name,
                return_lse=True,
            )

            helper = dcp_decode_fast.FastDcpDecodeMerge(
                dcp_group,
                1,
                dcp_group.device_group,
            )
            if not dcp_decode_fast.is_950():
                assert helper.merge(sender_outputs[rank], sender_lses[rank], scatter_size=1) is None
                torch.distributed.barrier(group=dcp_group.device_group)
                continue
            # Capturing/compile fallback must return None before any collective.
            assert (
                helper.merge(
                    sender_outputs[rank],
                    sender_lses[rank],
                    scatter_size=1,
                    capturing=True,
                    compiling=False,
                )
                is None
            )
            fast_result = helper.merge(
                sender_outputs[rank],
                sender_lses[rank],
                scatter_size=1,
                capturing=False,
                compiling=False,
            )
            assert fast_result is not None
            actual, actual_lse, sink_fused = fast_result
            assert sink_fused is False
            assert actual.shape == (num_tokens, num_heads, head_dim)
            assert actual.dtype == torch.bfloat16 and actual.is_contiguous()
            assert actual_lse.shape == (num_tokens, num_heads, 1)
            assert actual_lse.dtype == torch.float32 and actual_lse.is_contiguous()

            expected = _reference_merge(sender_outputs, sender_lses[..., 0])
            expected_lse = _reference_lse(sender_lses[..., 0])
            torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(actual_lse[..., 0], expected_lse, atol=2e-2, rtol=2e-2)
            # Exact transport vs legacy FP32 pack/combine: BF16 output and
            # FP32 merged LSE must be bit-identical, including invalid rows.
            _assert_exact(actual, legacy[..., :head_dim].to(torch.bfloat16), "fast bf16 output vs legacy")
            _assert_exact(actual_lse[..., 0], legacy[..., head_dim], "fast fp32 lse vs legacy")

            # Second merge reuses workspaces and cached launchers.
            pack_runner = helper._pack_runner
            combine_runner = helper._combine_runner
            assert pack_runner is not None and combine_runner is not None
            fast_result2 = helper.merge(
                sender_outputs[rank],
                sender_lses[rank],
                scatter_size=1,
                capturing=False,
                compiling=False,
            )
            assert fast_result2 is not None
            torch.testing.assert_close(fast_result2[0], actual, atol=0, rtol=0)
            torch.testing.assert_close(fast_result2[1], actual_lse, atol=0, rtol=0)
            assert helper._pack_runner is pack_runner
            assert helper._combine_runner is combine_runner
            assert len(helper._workspaces) == 1
            torch.distributed.barrier(group=dcp_group.device_group)

        # Fused-sink vs separate sink parity, and symmetric sink decisions on
        # both ranks (eligible -> fuse; ineligible -> both fall back).
        torch.manual_seed(9_600)
        num_tokens, num_heads, num_kv_heads, head_dim = 4, 12, 2, 128
        scale = 0.125
        sender_outputs = torch.randn(
            world_size, num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device="npu"
        )
        sender_lses = torch.randn(world_size, num_tokens, num_heads, 1, dtype=torch.float32, device="npu") * 3.0
        query = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device="npu")
        for sink_dtype in (torch.float32, torch.bfloat16):
            torch.manual_seed(9_700 + (0 if sink_dtype == torch.float32 else 1))
            sink_key = torch.randn(num_kv_heads, head_dim, dtype=sink_dtype, device="npu")
            helper_sink = dcp_decode_fast.FastDcpDecodeMerge(dcp_group, 1, dcp_group.device_group)
            fused_out, fused_lse, fused_flag = helper_sink.merge(
                sender_outputs[rank],
                sender_lses[rank],
                scatter_size=1,
                capturing=False,
                compiling=False,
                sink=(query, sink_key, scale, num_kv_heads),
            )
            decisions[f"fused_{sink_dtype}"] = fused_flag
            assert fused_flag is True

            helper_sep = dcp_decode_fast.FastDcpDecodeMerge(dcp_group, 1, dcp_group.device_group)
            sep_out, sep_lse, sep_flag = helper_sep.merge(
                sender_outputs[rank],
                sender_lses[rank],
                scatter_size=1,
                capturing=False,
                compiling=False,
            )
            assert sep_flag is False
            assert torch.equal(fused_lse, sep_lse)
            separate = sep_out.clone()
            sink_apply_triton(
                query,
                separate,
                sep_lse,
                sink_key,
                scale,
                num_tokens,
                num_heads,
                num_kv_heads,
                head_dim,
            )
            _assert_exact(fused_out, separate, f"fused sink vs separate sink ({sink_dtype})")
            # Sink output should also match the torch reference closely.
            factor = torch.sigmoid(sep_lse.squeeze(-1) - (query * sink_key.float().repeat_interleave(
                num_heads // num_kv_heads, dim=0
            )).sum(-1) * scale)
            ref = (sep_out.float() * factor.unsqueeze(-1)).to(torch.bfloat16)
            torch.testing.assert_close(fused_out, ref, atol=5e-2, rtol=5e-2)
            assert helper_sink._combine_runner is None
            assert helper_sink._sink_combine_runner is not None
            torch.distributed.barrier(group=dcp_group.device_group)

        # Ineligible sink layout must fall back identically on both ranks.
        helper_bad = dcp_decode_fast.FastDcpDecodeMerge(dcp_group, 1, dcp_group.device_group)
        bad_out, bad_lse, bad_flag = helper_bad.merge(
            sender_outputs[rank],
            sender_lses[rank],
            scatter_size=1,
            capturing=False,
            compiling=False,
            sink=(query.float(), sink_key, scale, num_kv_heads),
        )
        decisions["ineligible_sink"] = bad_flag
        assert bad_flag is False
        assert bad_out.shape == (num_tokens, num_heads, head_dim)
        torch.distributed.barrier(group=dcp_group.device_group)

        # Direct-write workspace API: FIA fills send views directly, then
        # merge_prepacked runs the same HCCL all-gather + combine(+sink) as
        # merge() without any pack launch, and must match it bit-for-bit.
        for num_tokens in (1, 4):
            torch.manual_seed(9_900 + num_tokens)
            num_heads, head_dim = 12, 128
            sender_outputs = torch.randn(
                world_size, num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device="npu"
            )
            sender_lses = torch.randn(world_size, num_tokens, num_heads, 1, dtype=torch.float32, device="npu") * 3.0
            query_direct = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device="npu")
            sink_key_direct = torch.randn(2, head_dim, dtype=torch.float32, device="npu")
            sink_direct = (query_direct, sink_key_direct, 0.125, 2)
            helper_direct = dcp_decode_fast.FastDcpDecodeMerge(dcp_group, 1, dcp_group.device_group)
            ws_direct = helper_direct.prepare_attention_destination(
                num_tokens,
                num_heads,
                head_dim,
                torch.bfloat16,
                torch.float32,
                sender_outputs[rank].device,
                capturing=False,
                compiling=False,
                sink=sink_direct,
            )
            assert ws_direct is not None and ws_direct.direct_views_ok
            # Emulate FIA .out writing directly into the flat send payload.
            ws_direct.send_out_view.copy_(sender_outputs[rank])
            ws_direct.send_lse_view.copy_(sender_lses[rank])
            direct_out, direct_lse, direct_fused = helper_direct.merge_prepacked(
                ws_direct, query=query_direct, sink=sink_direct, out=None
            )
            assert direct_fused is True
            helper_pack = dcp_decode_fast.FastDcpDecodeMerge(dcp_group, 1, dcp_group.device_group)
            pack_out, pack_lse, pack_fused = helper_pack.merge(
                sender_outputs[rank],
                sender_lses[rank],
                scatter_size=1,
                capturing=False,
                compiling=False,
                sink=sink_direct,
            )
            assert pack_fused is True
            _assert_exact(direct_out, pack_out, f"direct-write out parity T={num_tokens}")
            _assert_exact(direct_lse, pack_lse, f"direct-write lse parity T={num_tokens}")
            assert helper_direct._pack_runner is None
            assert helper_pack._pack_runner is not None
            decisions[f"direct_write_{num_tokens}"] = True
            torch.distributed.barrier(group=dcp_group.device_group)

        # _CachedAllGather parity with dist.all_gather_into_tensor, including
        # the fallback path (no device_group -> default process group).
        row_elems = num_tokens * num_heads * (head_dim + 2)
        send = torch.randn(1, row_elems, dtype=torch.bfloat16, device="npu")
        recv_cached = torch.empty(world_size, row_elems, dtype=torch.bfloat16, device="npu")
        recv_dist = torch.empty_like(recv_cached)
        cached_gather = dcp_decode_fast._CachedAllGather(dcp_group.device_group)
        cached_gather.run(recv_cached, send)
        dist.all_gather_into_tensor(recv_dist, send, group=dcp_group.device_group)
        torch.npu.synchronize()
        _assert_exact(recv_cached, recv_dist, "cached allgather vs dist")

        recv_fallback = torch.empty_like(recv_cached)
        fallback_gather = dcp_decode_fast._CachedAllGather(None)
        fallback_gather.run(recv_fallback, send)
        torch.npu.synchronize()
        _assert_exact(recv_fallback, recv_dist, "fallback allgather vs dist")
        torch.distributed.barrier(group=dcp_group.device_group)

        # Overlap API prepare/launch/finish on a second stream with events must
        # match the serial merge exactly.
        torch.manual_seed(9_800)
        helper_overlap = dcp_decode_fast.FastDcpDecodeMerge(dcp_group, 1, dcp_group.device_group)
        serial_out, serial_lse, _ = helper_overlap.merge(
            sender_outputs[rank],
            sender_lses[rank],
            scatter_size=1,
            capturing=False,
            compiling=False,
        )
        assert serial_out is not None
        main_stream = torch.npu.current_stream()
        side_stream = torch.npu.Stream()
        ready_main = main_stream.record_event()
        with torch.npu.stream(side_stream):
            side_stream.wait_event(ready_main)
            ws = helper_overlap.prepare(sender_outputs[rank], sender_lses[rank], None)
            assert ws is not None
            work = helper_overlap.launch_all_gather_workspace(ws)
            assert work is not None
            overlap_out, overlap_lse, overlap_fused = helper_overlap.finish_workspace(ws, out=None)
            side_done = side_stream.record_event()
        main_stream.wait_event(side_done)
        torch.npu.synchronize()
        assert overlap_fused is False
        _assert_exact(overlap_out, serial_out, "overlap api output vs serial")
        _assert_exact(overlap_lse, serial_lse, "overlap api lse vs serial")
        # Per-stream workspace separation: main and side streams each own one.
        assert len(helper_overlap._workspaces) == 2
        torch.distributed.barrier(group=dcp_group.device_group)

        # Reordered overlap: decode prepare + launch_all_gather on the main
        # stream, independent device compute on a second stream while the
        # collective is in flight, then finish back on main. Must match the
        # serial merge bit-for-bit.
        torch.manual_seed(9_900)
        helper_reorder = dcp_decode_fast.FastDcpDecodeMerge(dcp_group, 1, dcp_group.device_group)
        reorder_out_in = sender_outputs[rank].clone()
        reorder_lse_in = sender_lses[rank].clone()
        serial_out2, serial_lse2, _ = helper_reorder.merge(
            reorder_out_in,
            reorder_lse_in,
            scatter_size=1,
            capturing=False,
            compiling=False,
        )
        assert serial_out2 is not None
        serial_out2_clone = serial_out2.clone()
        serial_lse2_clone = serial_lse2.clone()
        main_stream2 = torch.npu.current_stream()
        work_stream = torch.npu.Stream()
        ready_main2 = main_stream2.record_event()
        ws2 = helper_reorder.prepare(reorder_out_in, reorder_lse_in, None)
        assert ws2 is not None
        work2 = helper_reorder.launch_all_gather_workspace(ws2)
        assert work2 is not None
        with torch.npu.stream(work_stream):
            work_stream.wait_event(ready_main2)
            independent = torch.randn(1024, 1024, dtype=torch.bfloat16, device="npu")
            independent_sum = (independent * 2.0).sum()
            work_done = work_stream.record_event()
        overlap2_out, overlap2_lse, overlap2_fused = helper_reorder.finish_workspace(ws2, out=None)
        main_stream2.wait_event(work_done)
        torch.npu.synchronize()
        assert overlap2_fused is False
        assert bool(torch.isfinite(independent_sum).item())
        _assert_exact(overlap2_out, serial_out2_clone, "reordered overlap output vs serial")
        _assert_exact(overlap2_lse, serial_lse2_clone, "reordered overlap lse vs serial")
        torch.distributed.barrier(group=dcp_group.device_group)

        # Async start/finish must not block the host on HCCL; the device
        # collective is ordered on the current stream, so a stream-ordered
        # consumer after finish observes the delayed peer's data.
        row_elems_delay = 16 * 12 * (128 + 2)
        send_delay = torch.randn(1, row_elems_delay, dtype=torch.bfloat16, device="npu")
        recv_delay = torch.empty(world_size, row_elems_delay, dtype=torch.bfloat16, device="npu")
        expected_delay = torch.empty_like(recv_delay)
        gather_delay = dcp_decode_fast._CachedAllGather(dcp_group.device_group)
        # Warm up the collective and drain the device before creating skew.
        gather_delay.run(recv_delay, send_delay)
        torch.npu.synchronize()
        send_delay.copy_(torch.randn_like(send_delay) * 3.0 + 1.0)
        torch.npu.synchronize()
        torch.distributed.barrier(group=dcp_group.device_group)
        if rank == 1:
            time.sleep(0.5)
        t0 = time.perf_counter()
        work_delay = gather_delay.start(recv_delay, send_delay)
        start_elapsed = time.perf_counter() - t0
        t1 = time.perf_counter()
        gather_delay.finish(work_delay)
        finish_elapsed = time.perf_counter() - t1
        stream_sum = recv_delay.float().sum()
        torch.npu.synchronize()
        consumer_elapsed = time.perf_counter() - t0
        torch.distributed.all_gather_into_tensor(expected_delay, send_delay, group=dcp_group.device_group)
        torch.npu.synchronize()
        _assert_exact(recv_delay, expected_delay, "delayed cached allgather vs dist")
        assert torch.equal(stream_sum, expected_delay.float().sum())
        torch.distributed.barrier(group=dcp_group.device_group)
        print(
            f"[dcp_a2a rank{rank}] start={start_elapsed * 1e3:.3f}ms "
            f"finish={finish_elapsed * 1e3:.3f}ms consumer={consumer_elapsed * 1e3:.1f}ms",
            flush=True,
        )
        assert start_elapsed < 0.2, f"async start blocked host for {start_elapsed:.3f}s"
        assert finish_elapsed < 0.2, f"async finish blocked host for {finish_elapsed:.3f}s"
        if rank == 0:
            assert consumer_elapsed >= 0.2, f"stream consumer ran before delayed peer: {consumer_elapsed:.3f}s"

        result_queue.put(decisions)
    except Exception:
        trace = traceback.format_exc()
        print(trace, flush=True)
        result_queue.put(trace)
    finally:
        if dcp_group is not None:
            dcp_group.destroy()
        destroy_distributed_environment()


def test_registered_dcp_a2a_fused_multi_rank() -> None:
    world_size = 2
    # The shared e2e conftest initializes NPU device properties in the parent
    # during collection, so forked children cannot re-initialize NPU.
    mp.set_start_method("spawn", force=True)
    result_queue = mp.SimpleQueue()
    port = 29_501 + random.randint(0, 10_000)
    processes = [
        mp.Process(
            target=_worker,
            args=(rank, world_size, port, result_queue),
        )
        for rank in range(world_size)
    ]

    for process in processes:
        process.start()
    results = [result_queue.get() for _ in processes]
    for process in processes:
        process.join()

    assert all(process.exitcode == 0 for process in processes)
    assert all(isinstance(result, dict) for result in results), "\n".join(
        result for result in results if isinstance(result, str)
    )
    assert results[0] == results[1], f"asymmetric fast-path decisions across ranks: {results}"
    assert results[0]["fused_torch.float32"] is True
    assert results[0]["fused_torch.bfloat16"] is True
    assert results[0]["direct_write_1"] is True
    assert results[0]["direct_write_4"] is True
    assert results[0]["ineligible_sink"] is False
