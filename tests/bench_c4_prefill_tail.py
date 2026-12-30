"""Single-NPU differential benchmark for C4 prefill tail attention."""

from itertools import accumulate
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch


def measure(fn):
    torch.npu.synchronize()
    start = perf_counter()
    for _ in range(10):
        fn()
    torch.npu.synchronize()
    return (perf_counter() - start) * 1e5


def compare(impl, lengths, window, sink, size):
    batch = len(lengths)
    ends = list(accumulate(lengths, initial=0))
    seq = [n + (512 if i % 2 else 0) for i, n in enumerate(lengths)]
    n = ends[-1]

    def rand(*shape):
        return torch.randn(shape, device="npu", dtype=torch.bfloat16)

    ring = rand(batch + 1, 2, 2, size, 1, 128)
    q = rand(n, 6, 128)
    ref = torch.full_like(q, torch.nan)
    out = torch.full_like(q, torch.nan)
    cu = torch.tensor(ends, device="npu", dtype=torch.int32)
    seq_gpu = torch.tensor(seq, device="npu", dtype=torch.int32)
    args = dict(
        q_act=q,
        qfa_out_t=rand(*q.shape),
        qfa_lse_t=rand(6, n).float(),
        cur_tslots=torch.arange(batch, 0, -1, device="npu", dtype=torch.int32),
        tail_buf=SimpleNamespace(tail_k=ring[:, 0, 0], tail_v=ring[:, 0, 1]),
        sk_in=rand(1, 128),
        has_sink=sink,
        valid_reqs=batch,
        num_tokens=n,
        win_val=window,
        T=size,
    )

    def serial():
        impl._forward_prefill_tail_cube(out_act=ref, actual_seq_lengths_q=ends[1:], seq_lens_list=seq, **args)

    def batched():
        impl._forward_batched_prefill_tail(out_act=out, cu_q=cu, seq_i32=seq_gpu, max_q=max(lengths), **args)

    serial()
    batched()
    delta = (out.float() - ref.float()).norm() / ref.float().norm()
    assert delta.item() < 0.005, delta
    samples = [(measure(serial), measure(batched)) for _ in range(5)]
    old, new = map(median, zip(*samples))
    print(
        f"B={batch} Q={min(lengths)}..{max(lengths)} T={size} W={window} sink={sink} "
        f"rel={delta.item():.6g} serial={old:.1f}us batch={new:.1f}us speedup={old / new:.2f}"
    )


if __name__ == "__main__":
    import torch_npu  # noqa: F401

    from vllm_ascend.attention.attention_c4_hybrid_mxfp import AscendC4HybridMXFPAttentionBackendImpl as Impl

    torch.manual_seed(42)
    impl = Impl.__new__(Impl)
    impl.num_heads, impl.head_size, impl.scale = 6, 128, 128**-0.5
    for b in (2, 8, 32):
        compare(impl, [256] * b, 0, False, 128)
    compare(impl, [17, 31], 0, True, 96)
    compare(impl, [12, 31, 32, 128, 129, 511, 512, 601], 4096, True, 128)
    compare(impl, [1, 6, 64, 129, 1024, 4097], 4096, True, 128)
