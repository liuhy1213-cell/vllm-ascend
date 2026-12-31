"""Single-card end-to-end integration test for native MXFP4 Hybrid BF16 + PA_NZ MXFP4 backend.

Covers:
  1. Short prefill (L=128 = T) -> 100% BF16 tail
  2. Full prefill (L=512, 1300) Full & SWA-4K with k_center + sink_key
  3. Multi-step Chunked Prefill (0 -> 300 -> 700 -> 1300 -> 2048 -> 2100) Full & SWA-4K
  4. Decode & MTP-6 across 512-token boundary with NPUGraph capture & replay
  5. Mixed Batch (short + decode + chunked prefill + MTP-6) Full & SWA-4K
  6. Prefix Caching (reusing blocks 0..1)
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import scipy.linalg
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.attention_c4_hybrid_mxfp import (
    AscendC4HybridMXFPAttentionBackendImpl,
    mxfp4_hybrid_packet_size_bytes,
    mxfp4_hybrid_paged_cache_views,
)


def _cpu_ref(
    q_tnd: torch.Tensor,
    k_hist: list[torch.Tensor],
    v_hist: list[torch.Tensor],
    q_lens: list[int],
    scale: float,
    sliding_window: int | None,
    sink_key: torch.Tensor | None,
) -> torch.Tensor:
    outs = []
    q_off = 0
    for r, ql in enumerate(q_lens):
        qr = q_tnd[q_off : q_off + ql].cpu().float().transpose(0, 1)  # [Hq, Sq, D]
        q_off += ql
        kr = k_hist[r].cpu().float().transpose(0, 1)  # [Hkv, Skv, D]
        vr = v_hist[r].cpu().float().transpose(0, 1)
        hq, hkv = qr.shape[0], kr.shape[0]
        g = hq // hkv
        kr = kr.repeat_interleave(g, dim=0)
        vr = vr.repeat_interleave(g, dim=0)
        skv = kr.shape[1]
        scores = torch.matmul(qr, kr.transpose(-1, -2)) * scale
        q_pos = torch.arange(ql).unsqueeze(1) + (skv - ql)
        k_pos = torch.arange(skv).unsqueeze(0)
        mask = k_pos > q_pos
        if sliding_window is not None:
            mask = mask | (k_pos < (q_pos - sliding_window + 1))
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        if sink_key is not None:
            sk = sink_key.cpu().float().repeat_interleave(g, dim=0)  # [Hq, D]
            s_logit = torch.einsum("hqd,hd->hq", qr, sk).unsqueeze(-1) * scale
            probs = torch.softmax(torch.cat([scores, s_logit], dim=-1), dim=-1)[..., :-1]
        else:
            probs = torch.softmax(scores, dim=-1)
        out_r = torch.matmul(probs, vr).transpose(0, 1)  # [Sq, Hq, D]
        outs.append(out_r)
    return torch.cat(outs, dim=0)


def _make_impl_and_layer(
    *,
    num_heads: int = 6,
    num_kv_heads: int = 1,
    head_size: int = 128,
    sliding_window: int | None = None,
    use_k_center: bool = True,
    use_sink_key: bool = True,
    tail_cap: int = 32,
    tail_tokens: int = 128,
    device: torch.device,
):
    scale = 1.0 / math.sqrt(head_size)
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        compilation_config=SimpleNamespace(static_forward_context={}),
        additional_config={
            "enable_c4_hybrid_kv": True,
            "c4_hybrid_tail_tokens": tail_tokens,
        },
    )
    impl = AscendC4HybridMXFPAttentionBackendImpl.__new__(AscendC4HybridMXFPAttentionBackendImpl)
    impl.vllm_config = vllm_config
    impl.num_heads = num_heads
    impl.num_kv_heads = num_kv_heads
    impl.head_size = head_size
    impl.head_size_v = head_size
    impl.scale = scale
    impl.sliding_window = sliding_window
    impl.kv_sharing_target_layer_name = None
    impl.enable_kv_center = use_k_center
    impl.enable_mxfp4_kv = True
    impl.c4_hybrid_tail_tokens = tail_tokens
    impl.c8_qk_rotation = "hadamard"
    impl._override_tail_cap = tail_cap
    impl.qfa_v_output_scale = None

    h128 = torch.tensor(scipy.linalg.hadamard(head_size), dtype=torch.float32, device=device) * (1.0 / math.sqrt(head_size))
    layer = SimpleNamespace()
    layer._mxfp4_rot_bf16 = h128.to(torch.bfloat16).contiguous()
    if use_k_center:
        k_center = torch.randn(num_kv_heads, head_size, device=device) * 0.2
        k_center[:, 0] = 10.0
        k_center[:, 17] = -8.0
        layer._c8_k_center = k_center.to(torch.bfloat16).contiguous()
        layer._mxfp4_k_smooth = k_center.to(torch.bfloat16).reshape(-1).contiguous()
    else:
        layer._c8_k_center = None
        layer._mxfp4_k_smooth = None
    if use_sink_key:
        raw_sk = (torch.randn(num_kv_heads, head_size, device=device) * 0.5).to(torch.bfloat16)
        layer.sink_key = raw_sk
        layer._c8_centered_sink_key = raw_sk
    else:
        layer.sink_key = None
        layer._c8_centered_sink_key = None
    return impl, layer, vllm_config


def _alloc_cache(num_blocks: int, block_size: int, hkv: int, d: int, device: torch.device):
    pitch = mxfp4_hybrid_packet_size_bytes(hkv, block_size, d, d)
    assert pitch == 69632 if (hkv == 1 and block_size == 512 and d == 128) else True
    raw = torch.zeros((num_blocks * pitch,), dtype=torch.int8, device=device)
    views = mxfp4_hybrid_paged_cache_views(raw, num_blocks, hkv, d, d, block_size, page_stride_bytes=pitch)
    assert len(views) == 4
    return views


def _make_meta(cu_q_list: list[int], seq_lens_list: list[int], bt_rows: list[list[int]], max_q: int, slots_list: list[int], device: torch.device):
    max_cols = max(len(r) for r in bt_rows)
    bt_pad = [r + [0] * (max_cols - len(r)) for r in bt_rows]
    return SimpleNamespace(
        num_actual_tokens=cu_q_list[-1],
        max_query_len=max_q,
        causal=True,
        query_start_loc_gpu=torch.tensor(cu_q_list, dtype=torch.int32, device=device),
        seq_lens_gpu=torch.tensor(seq_lens_list, dtype=torch.int32, device=device),
        block_tables=torch.tensor(bt_pad, dtype=torch.int32, device=device),
        slot_mapping=torch.tensor(slots_list, dtype=torch.int64, device=device),
        attn_mask=None,
    )


def _check(name: str, out: torch.Tensor, ref: torch.Tensor, min_cos: float):
    o = out.cpu().float().reshape(-1)
    r = ref.cpu().float().reshape(-1)
    assert torch.isfinite(o).all(), f"{name}: non-finite output!"
    cos = torch.nn.functional.cosine_similarity(o, r, dim=0).item()
    rel = (torch.norm(o - r) / (torch.norm(r) + 1e-8)).item()
    print(f"[{'PASS' if cos >= min_cos else 'FAIL'}] {name:46s} cos={cos:.6f} rel={rel*100:.2f}%")
    assert cos >= min_cos, f"{name}: cos={cos:.6f} < {min_cos}"


def _gen_qkv(seed: int, t: int, hq: int, hkv: int, d: int, k_center: torch.Tensor | None, device: torch.device):
    torch.manual_seed(seed)
    q = (torch.randn(t, hq, d, device=device) * 0.5).to(torch.bfloat16)
    k = torch.randn(t, hkv, d, device=device) * 0.5
    if k_center is not None:
        k = k + k_center.float().unsqueeze(0)
    k = k.to(torch.bfloat16)
    v_shared = torch.randn(1, hkv, d, device=device) * 0.4
    v = (v_shared + torch.randn(t, hkv, d, device=device) * 0.2).to(torch.bfloat16)
    return q, k, v


def main():
    import vllm_ascend.attention.attention_c4_hybrid_mxfp as mod
    mod.enable_dcp = lambda: False
    mod.enable_pcp = lambda: False
    device = torch.device("npu")
    bs = 512

    # 1. Short prefill (L=128 = T -> 100% BF16 tail)
    impl, layer, _ = _make_impl_and_layer(sliding_window=None, device=device)
    kv = _alloc_cache(8, bs, 1, 128, device)
    q, k, v = _gen_qkv(1, 128, 6, 1, 128, layer._c8_k_center, device)
    meta = _make_meta([0, 128], [128], [[0]], 128, list(range(128)), device)
    out = torch.empty((128, 6, 128), dtype=torch.bfloat16, device=device)
    impl.forward(layer, q, k, v, kv, meta, output=out)
    kc = [k - layer._c8_k_center]
    ref = _cpu_ref(q, kc, [v], [128], impl.scale, None, layer._c8_centered_sink_key)
    _check("1_short_prefill_L128_bf16_tail", out, ref, 0.9999)

    # 2. Full prefill (L=1300) Full & SWA-4K
    for swa in (None, 4096):
        tag = "swa4k" if swa else "full"
        impl, layer, _ = _make_impl_and_layer(sliding_window=swa, device=device)
        kv = _alloc_cache(16, bs, 1, 128, device)
        q, k, v = _gen_qkv(2, 1300, 6, 1, 128, layer._c8_k_center, device)
        bt = [1, 3, 5]
        slots = [bt[i // bs] * bs + (i % bs) for i in range(1300)]
        meta = _make_meta([0, 1300], [1300], [bt], 1300, slots, device)
        out = torch.empty((1300, 6, 128), dtype=torch.bfloat16, device=device)
        impl.forward(layer, q, k, v, kv, meta, output=out)
        ref = _cpu_ref(q, [k - layer._c8_k_center], [v], [1300], impl.scale, swa, layer._c8_centered_sink_key)
        _check(f"2_prefill_L1300_{tag}", out, ref, 0.996)

    # 3. Multi-step Chunked Prefill crossing 4 unaligned page boundaries
    for swa in (None, 4096):
        tag = "swa4k" if swa else "full"
        impl, layer, _ = _make_impl_and_layer(sliding_window=swa, device=device)
        kv = _alloc_cache(32, bs, 1, 128, device)
        total_L = 4500 if swa else 2100
        q_all, k_all, v_all = _gen_qkv(3, total_L, 6, 1, 128, layer._c8_k_center, device)
        bounds = [0, 300, 700, 1300, 2048, 2100] if not swa else [0, 300, 700, 1500, 3900, 4200, 4500]
        bt = [2, 5, 7, 11, 13, 17, 19, 23, 29]
        for s_idx in range(len(bounds) - 1):
            a, b = bounds[s_idx], bounds[s_idx + 1]
            ql = b - a
            slots = [bt[i // bs] * bs + (i % bs) for i in range(a, b)]
            n_blk = (b + bs - 1) // bs
            meta = _make_meta([0, ql], [b], [bt[:n_blk]], ql, slots, device)
            out = torch.empty((ql, 6, 128), dtype=torch.bfloat16, device=device)
            impl.forward(layer, q_all[a:b], k_all[a:b], v_all[a:b], kv, meta, output=out)
            ref = _cpu_ref(q_all[a:b], [k_all[:b] - layer._c8_k_center], [v_all[:b]], [ql], impl.scale, swa, layer._c8_centered_sink_key)
            _check(f"3_chunked_{tag}_{a}_to_{b}", out, ref, 0.994)

    # 4. Decode & MTP-6 across 512-token boundary with NPUGraph capture & replay
    impl, layer, _ = _make_impl_and_layer(sliding_window=None, device=device)
    kv = _alloc_cache(16, bs, 1, 128, device)
    q_p, k_p, v_p = _gen_qkv(4, 515, 6, 1, 128, layer._c8_k_center, device)
    bt = [1, 4]
    # Prefill 0..509
    slots0 = [bt[i // bs] * bs + (i % bs) for i in range(509)]
    meta0 = _make_meta([0, 509], [509], [bt[:1]], 509, slots0, device)
    out0 = torch.empty((509, 6, 128), dtype=torch.bfloat16, device=device)
    impl.forward(layer, q_p[:509], k_p[:509], v_p[:509], kv, meta0, output=out0)
    # MTP-6 crossing 512 boundary (509..515) in NPUGraph!
    slots1 = [bt[i // bs] * bs + (i % bs) for i in range(509, 515)]
    q1 = q_p[509:515].clone()
    k1 = k_p[509:515].clone()
    v1 = v_p[509:515].clone()
    meta1 = _make_meta([0, 6], [515], [bt], 6, slots1, device)
    out_eager = torch.empty((6, 6, 128), dtype=torch.bfloat16, device=device)
    impl.forward(layer, q1, k1, v1, kv, meta1, output=out_eager)
    ref1 = _cpu_ref(q1, [k_p[:515] - layer._c8_k_center], [v_p[:515]], [6], impl.scale, None, layer._c8_centered_sink_key)
    _check("4_mtp6_cross_512_eager", out_eager, ref1, 0.996)

    # Capture decode graph at L=515 -> step to 516..517 and verify replay!
    q_d = torch.empty((1, 6, 128), dtype=torch.bfloat16, device=device)
    k_d = torch.empty((1, 1, 128), dtype=torch.bfloat16, device=device)
    v_d = torch.empty((1, 1, 128), dtype=torch.bfloat16, device=device)
    cu_d = torch.tensor([0, 1], dtype=torch.int32, device=device)
    seq_d = torch.tensor([516], dtype=torch.int32, device=device)
    bt_d = torch.tensor([bt], dtype=torch.int32, device=device)
    slot_d = torch.tensor([bt[1] * bs + 3], dtype=torch.int64, device=device)
    meta_d = SimpleNamespace(
        num_actual_tokens=1, max_query_len=1, causal=True,
        query_start_loc_gpu=cu_d, seq_lens_gpu=seq_d, block_tables=bt_d, slot_mapping=slot_d, attn_mask=None,
    )
    out_g = torch.empty((1, 6, 128), dtype=torch.bfloat16, device=device)
    qd_src, kd_src, vd_src = _gen_qkv(44, 1, 6, 1, 128, layer._c8_k_center, device)
    q_d.copy_(qd_src); k_d.copy_(kd_src); v_d.copy_(vd_src)
    impl.forward(layer, q_d, k_d, v_d, kv, meta_d, output=out_g)  # warmup
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        impl.forward(layer, q_d, k_d, v_d, kv, meta_d, output=out_g)
    g.replay()
    torch.npu.synchronize()
    ref_d = _cpu_ref(qd_src, [torch.cat([k_p[:515], kd_src], 0) - layer._c8_k_center], [torch.cat([v_p[:515], vd_src], 0)], [1], impl.scale, None, layer._c8_centered_sink_key)
    _check("4b_decode_npugraph_replay", out_g, ref_d, 0.996)

    # 5. Mixed batch: short (L=150,q=150) + decode (L=600,q=1) + chunked (L=1300,q=700) + MTP-6 (L=4500,q=6)
    for swa in (None, 4096):
        tag = "swa4k" if swa else "full"
        impl, layer, _ = _make_impl_and_layer(sliding_window=swa, device=device)
        kv = _alloc_cache(40, bs, 1, 128, device)
        kv_lens = [150, 600, 1300, 4500]
        q_lens = [150, 1, 700, 6]
        bts = [[0], [1, 2], [3, 4, 5], list(range(6, 15))]
        kh, vh, q_parts = [], [], []
        # Pre-populate prefix history for reqs 1, 2, 3
        for r in range(4):
            qr, kr, vr = _gen_qkv(50 + r, kv_lens[r], 6, 1, 128, layer._c8_k_center, device)
            kh.append(kr - layer._c8_k_center)
            vh.append(vr)
            q_parts.append(qr[-q_lens[r]:])
            hist_len = kv_lens[r] - q_lens[r]
            if hist_len > 0:
                slots_h = [bts[r][i // bs] * bs + (i % bs) for i in range(hist_len)]
                mh = _make_meta([0, hist_len], [hist_len], [bts[r][: (hist_len + bs - 1) // bs]], hist_len, slots_h, device)
                oh = torch.empty((hist_len, 6, 128), dtype=torch.bfloat16, device=device)
                impl.forward(layer, qr[:hist_len], kr[:hist_len], vr[:hist_len], kv, mh, output=oh)
        # Now run ONE mixed batch step!
        cu_q = [0]
        slots_m = []
        k_m, v_m = [], []
        for r in range(4):
            cu_q.append(cu_q[-1] + q_lens[r])
            hist_len = kv_lens[r] - q_lens[r]
            slots_m.extend(bts[r][i // bs] * bs + (i % bs) for i in range(hist_len, kv_lens[r]))
            k_m.append(kh[r][hist_len:] + layer._c8_k_center)
            v_m.append(vh[r][hist_len:])
        q_cat = torch.cat(q_parts, 0)
        k_cat = torch.cat(k_m, 0)
        v_cat = torch.cat(v_m, 0)
        mm = _make_meta(cu_q, kv_lens, bts, max(q_lens), slots_m, device)
        mm.actual_seq_lengths_q = cu_q[1:]
        mm.seq_lens_list = kv_lens
        om = torch.empty((cu_q[-1], 6, 128), dtype=torch.bfloat16, device=device)
        impl.forward(layer, q_cat, k_cat, v_cat, kv, mm, output=om)
        ref_m = _cpu_ref(q_cat, kh, vh, q_lens, impl.scale, swa, layer._c8_centered_sink_key)
        _check(f"5_mixed_batch_{tag}", om, ref_m, 0.994)

    # 6. Prefix caching: Request 2 reuses blocks 0..1 (1024 tokens) from Request 1!
    impl, layer, _ = _make_impl_and_layer(sliding_window=None, device=device)
    kv = _alloc_cache(16, bs, 1, 128, device)
    q1, k1, v1 = _gen_qkv(61, 1100, 6, 1, 128, layer._c8_k_center, device)
    bt1 = [1, 3, 5]
    slots1 = [bt1[i // bs] * bs + (i % bs) for i in range(1100)]
    m1 = _make_meta([0, 1100], [1100], [bt1], 1100, slots1, device)
    o1 = torch.empty((1100, 6, 128), dtype=torch.bfloat16, device=device)
    impl.forward(layer, q1, k1, v1, kv, m1, output=o1)
    # Request 2 reuses [1, 3] (1024 tokens) and adds 120 brand-new tokens into block 7
    q2, k2_new, v2_new = _gen_qkv(62, 120, 6, 1, 128, layer._c8_k_center, device)
    bt2 = [1, 3, 7]
    slots2 = [7 * bs + i for i in range(120)]
    m2 = _make_meta([0, 120], [1024 + 120], [bt2], 120, slots2, device)
    o2 = torch.empty((120, 6, 128), dtype=torch.bfloat16, device=device)
    impl.forward(layer, q2, k2_new, v2_new, kv, m2, output=o2)
    ref2 = _cpu_ref(q2, [torch.cat([k1[:1024], k2_new], 0) - layer._c8_k_center], [torch.cat([v1[:1024], v2_new], 0)], [120], impl.scale, None, layer._c8_centered_sink_key)
    _check("6_prefix_caching_reuse_2_pages", o2, ref2, 0.996)

    # 7. Configurable tail_tokens sweep: 32, 64, 96, 128, 256, 512 (prefill + decode step)
    for t_tok in (32, 64, 96, 128, 256, 512):
        impl, layer, _ = _make_impl_and_layer(sliding_window=None, tail_tokens=t_tok, device=device)
        kv = _alloc_cache(8, bs, 1, 128, device)
        q_t, k_t, v_t = _gen_qkv(70 + t_tok, 701, 6, 1, 128, layer._c8_k_center, device)
        bt_t = [1, 3]
        slots_p = [bt_t[i // bs] * bs + (i % bs) for i in range(700)]
        mp = _make_meta([0, 700], [700], [bt_t], 700, slots_p, device)
        op = torch.empty((700, 6, 128), dtype=torch.bfloat16, device=device)
        impl.forward(layer, q_t[:700], k_t[:700], v_t[:700], kv, mp, output=op)
        ref_p = _cpu_ref(q_t[:700], [k_t[:700] - layer._c8_k_center], [v_t[:700]], [700], impl.scale, None, layer._c8_centered_sink_key)
        _check(f"7_tail{t_tok}_prefill_L700", op, ref_p, 0.995)
        slots_d = [bt_t[700 // bs] * bs + (700 % bs)]
        md = _make_meta([0, 1], [701], [bt_t], 1, slots_d, device)
        od = torch.empty((1, 6, 128), dtype=torch.bfloat16, device=device)
        impl.forward(layer, q_t[700:701], k_t[700:701], v_t[700:701], kv, md, output=od)
        ref_d = _cpu_ref(q_t[700:701], [k_t[:701] - layer._c8_k_center], [v_t[:701]], [1], impl.scale, None, layer._c8_centered_sink_key)
        _check(f"7_tail{t_tok}_decode_L701", od, ref_d, 0.995)

    # 8. V group, BF16 tail and page boundaries, with a nonzero physical page.
    boundary_cases = [
        ("8_short_L12", 12, 0.9999),
        ("8_first_group_L32", 32, 0.9999),
        ("8_exact_tail_L128", 128, 0.9999),
        ("8_first_fp4_L129", 129, 0.996),
        ("8_exact_page_L512_T128", 512, 0.996),
        ("8_unaligned_F473_L601_T128", 601, 0.996),
    ]
    for name, L, mcos in boundary_cases:
        impl, layer, _ = _make_impl_and_layer(sliding_window=None, tail_tokens=128, device=device)
        kv = _alloc_cache(8, bs, 1, 128, device)
        qb, kb, vb = _gen_qkv(80 + L, L, 6, 1, 128, layer._c8_k_center, device)
        n_b = (L + bs - 1) // bs
        bt_b = list(range(1, 1 + n_b))
        slots_b = [bt_b[i // bs] * bs + (i % bs) for i in range(L)]
        mb = _make_meta([0, L], [L], [bt_b], L, slots_b, device)
        ob = torch.empty((L, 6, 128), dtype=torch.bfloat16, device=device)
        impl.forward(layer, qb, kb, vb, kv, mb, output=ob)
        if L >= 32:
            # Even while the BF16 ring covers them, the first 16 V rows must be reusable in FP4.
            first_v = kv[1][bt_b[0], :, :, :16, :].cpu()
            assert first_v.ne(0).any(dim=(0, 1, 3)).all(), name
        ref_b = _cpu_ref(qb, [kb - layer._c8_k_center], [vb], [L], impl.scale, None, layer._c8_centered_sink_key)
        _check(name, ob, ref_b, mcos)

    # The last decode token must finalize exactly the same V bytes and scales as one-shot prefill.
    for length in (32, 512):
        impl, layer, _ = _make_impl_and_layer(sliding_window=None, tail_tokens=128, device=device)
        q, k, v = _gen_qkv(901 + length, length, 6, 1, 128, layer._c8_k_center, device)
        one_shot = _alloc_cache(4, bs, 1, 128, device)
        split = _alloc_cache(4, bs, 1, 128, device)
        slots = list(range(bs, bs + length))
        for cache, start, end in ((one_shot, 0, length), (split, 0, length - 1), (split, length - 1, length)):
            count = end - start
            meta = _make_meta([0, count], [end], [[1]], count, slots[start:end], device)
            meta.actual_seq_lengths_q = [count]
            meta.seq_lens_list = [end]
            impl.forward(
                layer, q[start:end], k[start:end], v[start:end], cache, meta, output=torch.empty_like(q[start:end])
            )
        for idx, label in ((1, "V4"), (3, "V scale")):
            assert torch.equal(one_shot[idx][1].cpu(), split[idx][1].cpu()), f"{label} mismatch at {length}"

    # 9. Decode + MTP-6 crossing both 32-token V-group and 512-token page boundaries (510 -> 516 -> ... -> 650) with NPUGraph
    impl, layer, _ = _make_impl_and_layer(sliding_window=None, tail_tokens=128, device=device)
    kv = _alloc_cache(8, bs, 1, 128, device)
    total_9 = 650
    q9, k9, v9 = _gen_qkv(91, total_9, 6, 1, 128, layer._c8_k_center, device)
    bt9 = [2, 5]
    # Prefill 0..510
    s0 = [bt9[i // bs] * bs + (i % bs) for i in range(510)]
    m0 = _make_meta([0, 510], [510], [bt9[:1]], 510, s0, device)
    o0 = torch.empty((510, 6, 128), dtype=torch.bfloat16, device=device)
    impl.forward(layer, q9[:510], k9[:510], v9[:510], kv, m0, output=o0)
    # MTP-6 steps from 510 to 648, plus tail decode to 650
    pos = 510
    while pos < 648:
        nxt = min(pos + 6, 648)
        ql = nxt - pos
        sl = [bt9[i // bs] * bs + (i % bs) for i in range(pos, nxt)]
        ml = _make_meta([0, ql], [nxt], [bt9], ql, sl, device)
        ol = torch.empty((ql, 6, 128), dtype=torch.bfloat16, device=device)
        impl.forward(layer, q9[pos:nxt], k9[pos:nxt], v9[pos:nxt], kv, ml, output=ol)
        if pos in (510, 540, 576, 636, 642):
            rl = _cpu_ref(q9[pos:nxt], [k9[:nxt] - layer._c8_k_center], [v9[:nxt]], [ql], impl.scale, None, layer._c8_centered_sink_key)
            _check(f"9_mtp6_{pos}_to_{nxt}", ol, rl, 0.995)
        pos = nxt
    # Capture & replay decode graph across 649 -> 650
    q_g9 = torch.empty((1, 6, 128), dtype=torch.bfloat16, device=device)
    k_g9 = torch.empty((1, 1, 128), dtype=torch.bfloat16, device=device)
    v_g9 = torch.empty((1, 1, 128), dtype=torch.bfloat16, device=device)
    cu_g9 = torch.tensor([0, 1], dtype=torch.int32, device=device)
    seq_g9 = torch.tensor([649], dtype=torch.int32, device=device)
    bt_g9 = torch.tensor([bt9], dtype=torch.int32, device=device)
    slot_g9 = torch.tensor([bt9[1] * bs + (648 % bs)], dtype=torch.int64, device=device)
    meta_g9 = SimpleNamespace(
        num_actual_tokens=1, max_query_len=1, causal=True,
        query_start_loc_gpu=cu_g9, seq_lens_gpu=seq_g9, block_tables=bt_g9, slot_mapping=slot_g9, attn_mask=None,
    )
    out_g9 = torch.empty((1, 6, 128), dtype=torch.bfloat16, device=device)
    q_g9.copy_(q9[648:649]); k_g9.copy_(k9[648:649]); v_g9.copy_(v9[648:649])
    impl.forward(layer, q_g9, k_g9, v_g9, kv, meta_g9, output=out_g9)
    torch.npu.synchronize()
    g9 = torch.npu.NPUGraph()
    with torch.npu.graph(g9):
        impl.forward(layer, q_g9, k_g9, v_g9, kv, meta_g9, output=out_g9)
    seq_g9.fill_(650)
    slot_g9.fill_(bt9[1] * bs + (649 % bs))
    q_g9.copy_(q9[649:650]); k_g9.copy_(k9[649:650]); v_g9.copy_(v9[649:650])
    g9.replay()
    torch.npu.synchronize()
    ref_g9 = _cpu_ref(q9[649:650], [k9[:650] - layer._c8_k_center], [v9[:650]], [1], impl.scale, None, layer._c8_centered_sink_key)
    _check("9b_decode_npugraph_L650", out_g9, ref_g9, 0.995)

    # 10. Prefix caching backfill paths: Path 1 (resident prev_tslot), Path 2 (evicted prev_tslot -> MXFP4 dequant!), q_len >= T
    # 10a: Path 1 (resident prev_tslot, q_len=16 < T=128)
    impl, layer, _ = _make_impl_and_layer(sliding_window=None, tail_tokens=128, device=device)
    kv = _alloc_cache(16, bs, 1, 128, device)
    qa, ka, va = _gen_qkv(101, 528, 6, 1, 128, layer._c8_k_center, device)
    bta = [1, 3]
    sa0 = [1 * bs + i for i in range(512)]
    impl.forward(layer, qa[:512], ka[:512], va[:512], kv, _make_meta([0, 512], [512], [[1]], 512, sa0, device), output=torch.empty((512, 6, 128), dtype=torch.bfloat16, device=device))
    sa1 = [3 * bs + i for i in range(16)]
    oa1 = torch.empty((16, 6, 128), dtype=torch.bfloat16, device=device)
    impl.forward(layer, qa[512:528], ka[512:528], va[512:528], kv, _make_meta([0, 16], [528], [bta], 16, sa1, device), output=oa1)
    ref_a1 = _cpu_ref(qa[512:528], [ka[:528] - layer._c8_k_center], [va[:528]], [16], impl.scale, None, layer._c8_centered_sink_key)
    _check("10a_prefix_path1_bf16_copy_q16", oa1, ref_a1, 0.996)

    # 10b: Path 2 (simulate evicted prev_tslot by resetting tail blk_to_slot[1] = -1 -> MXFP4 K/V dequant backfill!)
    alloc_store = getattr(impl.vllm_config, "_c4_shared_tail_alloc")
    alloc_10 = next(iter(alloc_store.values()))
    alloc_10.blk_to_slot[1] = -1
    alloc_10.slot_to_blk.masked_fill_(alloc_10.slot_to_blk == 1, -1)
    qb2, kb2, vb2 = _gen_qkv(102, 16, 6, 1, 128, layer._c8_k_center, device)
    sa2 = [5 * bs + i for i in range(16)]
    oa2 = torch.empty((16, 6, 128), dtype=torch.bfloat16, device=device)
    impl.forward(layer, qb2, kb2, vb2, kv, _make_meta([0, 16], [528], [[1, 5]], 16, sa2, device), output=oa2)
    ref_a2 = _cpu_ref(qb2, [torch.cat([ka[:512], kb2], 0) - layer._c8_k_center], [torch.cat([va[:512], vb2], 0)], [16], impl.scale, None, layer._c8_centered_sink_key)
    _check("10b_prefix_path2_mxfp4_backfill_q16", oa2, ref_a2, 0.995)

    # 10c: q_len >= T (q_len=140 >= T=128) reusing [1] (512 tokens)
    qc3, kc3, vc3 = _gen_qkv(103, 140, 6, 1, 128, layer._c8_k_center, device)
    sa3 = [7 * bs + i for i in range(140)]
    oa3 = torch.empty((140, 6, 128), dtype=torch.bfloat16, device=device)
    impl.forward(layer, qc3, kc3, vc3, kv, _make_meta([0, 140], [652], [[1, 7]], 140, sa3, device), output=oa3)
    ref_a3 = _cpu_ref(qc3, [torch.cat([ka[:512], kc3], 0) - layer._c8_k_center], [torch.cat([va[:512], vc3], 0)], [140], impl.scale, None, layer._c8_centered_sink_key)
    _check("10c_prefix_q140_ge_T128", oa3, ref_a3, 0.995)

    # 10d. A left a ring on physical page 1. B reuses page 1 as a
    # non-final page, so only B's page 2 gets a fresh ring. C then hits
    # the first 512 tokens of B and must never consume A's ring.
    impl, layer, cfg = _make_impl_and_layer(sliding_window=None, tail_tokens=128, device=device)
    cfg.kv_transfer_config = SimpleNamespace(kv_role="kv_producer")
    kv = _alloc_cache(16, bs, 1, 128, device)

    def run_pages(q, k, v, pages, start=0):
        n = len(q)
        slots = [pages[i // bs] * bs + i % bs for i in range(start, start + n)]
        meta = _make_meta([0, n], [start + n], [pages], n, slots, device)
        out = torch.empty((n, 6, 128), dtype=torch.bfloat16, device=device)
        impl.forward(layer, q, k, v, kv, meta, output=out)
        return out

    run_pages(*_gen_qkv(201, bs, 6, 1, 128, layer._c8_k_center, device), [1])
    qb, kb, vb = _gen_qkv(202, bs + 64, 6, 1, 128, layer._c8_k_center, device)
    run_pages(qb, kb, vb, [1, 2])
    suffix = _gen_qkv(203, 64, 6, 1, 128, layer._c8_k_center, device)
    actual = run_pages(*suffix, [1, 3], start=bs)
    alloc = next(iter(cfg._c4_shared_tail_alloc.values()))
    assert alloc._step_prev_tslots[0].item() <= 0
    alloc.blk_to_slot[1] = -1
    alloc.slot_to_blk.masked_fill_(alloc.slot_to_blk == 1, -1)
    expected = run_pages(*suffix, [1, 4], start=bs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    print("[PASS] 10d_producer_recycled_prefix_page")

    # 11. Exact BF16 tail isolation probe: corrupt k_fp4/v_fp4 in [L - T, L) at L=512 and L=601 -> ZERO diff!
    for L_iso in (512, 601):
        T_iso = 128
        impl, layer, _ = _make_impl_and_layer(sliding_window=None, tail_tokens=T_iso, device=device)
        kv_iso = _alloc_cache(8, bs, 1, 128, device)
        qi, ki, vi = _gen_qkv(110 + L_iso, L_iso, 6, 1, 128, layer._c8_k_center, device)
        n_b = (L_iso + bs - 1) // bs
        bt_iso = list(range(1, 1 + n_b))
        si = [bt_iso[i // bs] * bs + (i % bs) for i in range(L_iso)]
        mi = _make_meta([0, L_iso], [L_iso], [bt_iso], L_iso, si, device)
        oi_clean = torch.empty((L_iso, 6, 128), dtype=torch.bfloat16, device=device)
        impl.forward(layer, qi, ki, vi, kv_iso, mi, output=oi_clean)
        # Corrupt quantized K/V bytes for positions [L_iso - T_iso, L_iso) in PA_NZ cache
        k_fp4, v_fp4, _, _ = kv_iso
        for pos_c in range(L_iso - T_iso, L_iso):
            pb = bt_iso[pos_c // bs]
            off = pos_c % bs
            k_fp4[pb, :, :, off, :] = 0x77
            v_fp4[pb, :, :, off, :] = 0x77
        # Re-run last-token query ONLY (read-only: skip overwrite by passing kv_sharing? No, pass non-empty slots?
        # Easier: verify single decode step reading from kv_iso with corrupted tail positions [L-T, L-1)!)
        q_chk = qi[-1:].clone()
        # Use kv_sharing_target_layer_name=None but check query-only by running merge over already-written cache via is_kv_owner=False
        # Actually pass a dummy owner with kv_sharing_target_layer_name pointing to layer
        impl_ro, _, _ = _make_impl_and_layer(sliding_window=None, tail_tokens=T_iso, device=device)
        # Direct call using existing cache & allocator: temporarily mark kv_iso clean vs corrupted on a fresh decode query
        # Run a read-only call on impl by copying clean->corrupted in place and running forward with key=None, value=None
        impl_ro.vllm_config = impl.vllm_config
        impl_ro.vllm_config.compilation_config.static_forward_context["__iso_owner"] = SimpleNamespace(impl=impl, _mxfp4_rot_bf16=layer._mxfp4_rot_bf16)
        impl_ro.kv_sharing_target_layer_name = "__iso_owner"
        # Clean run: use fresh kv_clean before corruption!
        kv_clean = _alloc_cache(8, bs, 1, 128, device)
        impl.forward(layer, qi, ki, vi, kv_clean, mi, output=torch.empty((L_iso, 6, 128), dtype=torch.bfloat16, device=device))
        m_chk = _make_meta([0, 1], [L_iso], [bt_iso], 1, [-1], device)
        oc_clean = torch.empty((1, 6, 128), dtype=torch.bfloat16, device=device)
        impl_ro.forward(layer, q_chk, None, None, kv_clean, m_chk, output=oc_clean)
        # Corrupt [L_iso - T_iso, L_iso) in kv_clean (NOTE: same alloc & tail buffer, only FP4 bytes corrupted!)
        k_fp4_c, v_fp4_c, _, _ = kv_clean
        for pos_c in range(L_iso - T_iso, L_iso):
            pb = bt_iso[pos_c // bs]
            off = pos_c % bs
            k_fp4_c[pb, :, :, off, :] = 0x77
            v_fp4_c[pb, :, :, off, :] = 0x77
        oc_corr = torch.empty((1, 6, 128), dtype=torch.bfloat16, device=device)
        impl_ro.forward(layer, q_chk, None, None, kv_clean, m_chk, output=oc_corr)
        diff = (oc_corr.float() - oc_clean.float()).abs().max().item()
        print(f"[{'PASS' if diff == 0.0 else 'FAIL'}] 11_tail_isolation_L{L_iso}_T{T_iso}               max_abs_diff={diff:.6f}")
        assert diff == 0.0, f"tail isolation failed at L={L_iso}: diff={diff}"

    print("\nALL NATIVE HYBRID MXFP4 INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    main()
