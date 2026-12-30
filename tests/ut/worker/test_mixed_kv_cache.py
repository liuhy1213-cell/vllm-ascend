# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.core.kv_cache_utils import (
    _pool_bytes_per_block,
    generate_scheduler_kv_cache_config,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

from vllm_ascend.attention.attention_c8_mxfp import mxfp_cache_spec
from vllm_ascend.core.mixed_kv_cache import group_mixed_attention, plan_mixed_attention
from vllm_ascend.worker.v2.attn_utils import allocate_shared_attention_kv_cache


@pytest.fixture(autouse=True)
def connector_registry(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory

    from vllm_ascend.distributed.kv_transfer import register_connector

    monkeypatch.setattr(KVConnectorFactory, "_registry", {})
    monkeypatch.setattr(OffloadingSpecFactory, "_registry", {})
    register_connector()


def fixture(tp=8):
    cfg = NS(
        model_config=NS(hf_text_config=NS(model_type="iquest_q1")),
        use_v2_model_runner=True,
        parallel_config=NS(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        scheduler_config=NS(disable_hybrid_kv_cache_manager=False),
        cache_config=NS(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            cache_dtype="mxfp8",
            get_resolved_kv_cache_layout=lambda: NS(name="LBNHC", is_layer_compact=True, is_block_compact=True),
        ),
        additional_config={"c8_full_mx_scale_alg": 1, "c8_swa_mx_scale_alg": 1},
        speculative_config=NS(method="eagle"),
        kv_transfer_config=None,
    )
    p = dict(block_size=512, num_kv_heads=8 // tp, head_size=128, dtype=torch.bfloat16)
    draft = FullAttentionSpec(**p)
    mx = mxfp_cache_spec(draft)
    swa = mxfp_cache_spec(SlidingWindowSpec(**p, sliding_window=4096))
    specs = {"draft": draft, **{str(i): mx if i < 25 else swa for i in range(88)}}
    return cfg, specs, mx


@pytest.mark.parametrize(
    "section, key, value",
    [
        ("model_config.hf_text_config", "index_topk", 1024),
        ("model_config.hf_text_config", "index_kpool", 8),
        ("model_config.hf_text_config", "compress_ratios", [4, 128]),
        ("scheduler_config", "disable_hybrid_kv_cache_manager", True),
        ("parallel_config", "pipeline_parallel_size", 2),
        ("parallel_config", "prefill_context_parallel_size", 2),
        ("parallel_config", "decode_context_parallel_size", 2),
        ("cache_config", "cache_dtype", "auto"),
        ("cache_config", "get_resolved_kv_cache_layout", lambda: NS(name="other")),
    ],
)
def test_unsupported_layout_uses_default_planner(section, key, value):
    cfg, specs, _ = fixture()
    groups = group_mixed_attention(cfg, specs)
    target = cfg
    for part in section.split("."):
        target = getattr(target, part)
    setattr(target, key, value)
    assert group_mixed_attention(cfg, specs) is None
    assert plan_mixed_attention(cfg, groups, 2**30) is None


@pytest.mark.parametrize(
    "tp, heads, dim, block, window, full, swa, dense, widths",
    [
        (2, 3, 64, 256, 2048, 4, 9, 1, [5, 3, 3, 3]),
        (1, 4, 128, 128, 1024, 5, 11, 2, [7, 4, 4, 3]),
        (16, 1, 256, 256, 8192, 6, 2, 1, [7, 2]),
        (4, 2, 128, 512, 2048, 3, 12, 1, [4, 3, 3, 3, 3]),
    ],
)
def test_layout_is_derived_from_local_specs(tp, heads, dim, block, window, full, swa, dense, widths):
    cfg, _, _ = fixture()
    cfg.model_config.hf_text_config.model_type = "future_architecture"
    cfg.parallel_config.tensor_parallel_size = tp
    cfg.speculative_config = None
    params = dict(block_size=block, num_kv_heads=heads, head_size=dim, dtype=torch.bfloat16)
    bf = FullAttentionSpec(**params)
    mx = mxfp_cache_spec(bf)
    sw = mxfp_cache_spec(SlidingWindowSpec(**params, sliding_window=window))
    specs = {
        **{f"bf{i}": bf for i in range(dense)},
        **{f"sw{i}": sw for i in range(swa)},
        **{f"mx{i}": mx for i in range(full)},
    }
    groups = group_mixed_attention(cfg, specs)
    assert [len(g.layer_names) for g in groups] == widths
    assert sorted(n for g in groups for n in g.layer_names) == sorted(specs)
    page = full * mx.page_size_bytes + dense * bf.page_size_bytes
    assert _pool_bytes_per_block(groups) == page
    count = len(groups) + 1
    cache = plan_mixed_attention(cfg, groups, count * page + 7)
    assert cache.num_blocks == count
    views = allocate_shared_attention_kv_cache(cache, lambda n: torch.zeros(n, dtype=torch.int8))
    assert views["bf0"].data_ptr() - views["mx0"].data_ptr() == count * full * mx.page_size_bytes
    for i, group in enumerate(groups):
        for name in group.layer_names:
            views[name].view(count, specs[name].page_size_bytes)[i].fill_(i + 1)
    for i, group in enumerate(groups):
        for name in group.layer_names:
            assert torch.all(views[name].view(count, -1)[i] == i + 1)


def test_invalid_packet_or_group_cannot_overlap_dense_storage():
    cfg, specs, mx = fixture()
    invalid = replace(mx, state_content_bytes=mx.state_content_bytes + 1)
    assert group_mixed_attention(cfg, {n: invalid if s == mx else s for n, s in specs.items()}) is None
    assert group_mixed_attention(cfg, dict(specs, extra=replace(specs["25"], sliding_window=2048))) is None
    groups = group_mixed_attention(cfg, specs)
    groups[1].layer_names.extend(groups[2].layer_names[:5])
    del groups[2].layer_names[:5]
    assert plan_mixed_attention(cfg, groups, 2**30) is None
    cfg.additional_config["enable_kvpp"] = True
    assert group_mixed_attention(cfg, specs) is None


def test_pd_connector_guards():
    cfg, specs, _ = fixture()
    extra = {"prefill": {"tp_size": 8}, "decode": {"tp_size": 8}}
    cfg.kv_transfer_config = NS(
        kv_connector_module_path=None,
        engine_id="test",
        kv_connector="MooncakeConnectorV1",
        kv_connector_extra_config=None,
    )
    assert group_mixed_attention(cfg, specs) is None
    cfg.kv_transfer_config.kv_connector_extra_config = dict(extra, use_layerwise=True)
    assert group_mixed_attention(cfg, specs) is None
    cfg.kv_transfer_config = NS(
        kv_connector_module_path=None, engine_id="test", kv_connector="MultiConnector", kv_connector_extra_config={}
    )
    assert group_mixed_attention(cfg, specs) is None
    cfg.kv_transfer_config = NS(
        kv_connector_module_path=None,
        engine_id="test",
        kv_connector="MooncakeConnectorV1",
        kv_connector_extra_config=extra,
    )
    assert group_mixed_attention(cfg, specs) is not None
    cfg.scheduler_config.disable_hybrid_kv_cache_manager = True
    assert group_mixed_attention(cfg, specs) is None


def multi_transfer(dp, role):
    def child(name, **extra):
        return {"kv_connector": name, "kv_role": role, "kv_connector_extra_config": extra}

    children = [
        child("MooncakeConnectorV1", prefill={"tp_size": 8, "dp_size": 1}, decode={"tp_size": 8, "dp_size": dp}),
        child("AscendStoreConnector", backend="mooncake", use_layerwise=False),
    ]
    if role == "kv_consumer":
        children.append(
            child(
                "PreemptOffloadConnector", cpu_bytes_to_use_per_rank=16 * 1024**3, enable_offload_prefix_caching=False
            )
        )
    return KVTransferConfig(
        engine_id="test",
        kv_connector="MultiConnector",
        kv_role=role,
        kv_connector_extra_config={"connectors": children},
    )


@pytest.mark.parametrize(
    "dp,role,rank",
    [(1, "kv_producer", 0), (1, "kv_consumer", 0), (2, "kv_producer", 0), (2, "kv_consumer", 0), (2, "kv_consumer", 1)],
)
def test_multi_connector_pd_layout(dp, role, rank):
    cfg, specs, _ = fixture()
    cfg.kv_transfer_config = multi_transfer(dp, role)
    cfg.parallel_config.data_parallel_size = dp if role == "kv_consumer" else 1
    cfg.parallel_config.data_parallel_rank = rank
    cfg.speculative_config.num_speculative_tokens = 5
    groups = group_mixed_attention(cfg, specs)
    assert [len(g.layer_names) for g in groups] == [26, 21, 21, 21]
    p2p = cfg.kv_transfer_config.kv_connector_extra_config["connectors"][0]
    cfg.kv_transfer_config = KVTransferConfig(**p2p)
    assert group_mixed_attention(cfg, specs) == groups


@pytest.mark.parametrize(
    "change",
    [
        lambda children: children.pop(0),
        lambda children: children.append(children[0]),
        lambda children: children.append(None),
        lambda children: children.append({"kv_connector": "Unknown"}),
        lambda children: children[0].update(kv_connector_extra_config=None),
        lambda children: children[0]["kv_connector_extra_config"].update(decode={"tp_size": 4}),
        lambda children: children[0]["kv_connector_extra_config"].update(prefill=None),
        lambda children: children[0]["kv_connector_extra_config"].update(use_layerwise=True),
        lambda children: children[1]["kv_connector_extra_config"].update(use_layerwise=True),
    ],
)
def test_multi_connector_rejects_incompatible_children(change):
    cfg, specs, _ = fixture()
    cfg.kv_transfer_config = multi_transfer(2, "kv_consumer")
    change(cfg.kv_transfer_config.kv_connector_extra_config["connectors"])
    assert group_mixed_attention(cfg, specs) is None


def test_multi_connector_uses_implementation_capabilities(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA

    cfg, specs, _ = fixture()
    cfg.kv_transfer_config = multi_transfer(1, "kv_producer")
    children = cfg.kv_transfer_config.kv_connector_extra_config["connectors"]
    children[1]["kv_connector"] = "MooncakeConnectorStoreV1"
    children[1]["kv_connector_extra_config"].pop("backend")
    children.reverse()
    assert group_mixed_attention(cfg, specs) is not None
    monkeypatch.setitem(KVConnectorFactory._registry, "OtherStore", lambda: SupportsHMA)
    children[0]["kv_connector"] = "OtherStore"
    assert group_mixed_attention(cfg, specs) is None


def test_preempt_offload_counts_shared_storage_once():
    from vllm_ascend.core.mixed_kv_cache import has_mixed_attention_pool
    from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.manager import PreemptOffloadScheduler
    from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.metadata import offload_cache_bytes

    cfg, specs, _ = fixture()
    cfg.kv_transfer_config = multi_transfer(1, "kv_consumer")
    groups = group_mixed_attention(cfg, specs)
    stride = _pool_bytes_per_block(groups)
    worker = plan_mixed_attention(cfg, groups, stride * 11)
    scheduler = generate_scheduler_kv_cache_config([worker])
    for config in (worker, scheduler):
        assert offload_cache_bytes(config) == 11 * stride
        cpu = PreemptOffloadScheduler._derive_cpu_config(config, 7 * stride + 1)
        assert cpu.num_blocks == 7
        assert has_mixed_attention_pool(cpu)
        assert offload_cache_bytes(cpu) == 7 * stride
        cpu.kv_cache_tensors[-1].offset = 0
        assert not has_mixed_attention_pool(cpu)
        assert offload_cache_bytes(cpu) == len(cpu.kv_cache_tensors) * 7 * stride


@pytest.mark.parametrize("tp", [8, 4])
def test_native_mtp_overlay(monkeypatch, tp):
    cfg, specs, mx = fixture(tp)
    heads = 8 // tp
    groups = group_mixed_attention(cfg, specs)
    assert [len(g.layer_names) for g in groups] == [26, 21, 21, 21]
    size = (25 * 135168 + 262144) * heads
    assert _pool_bytes_per_block(groups) == size
    cache = plan_mixed_attention(cfg, groups, size * 4 + 80)
    assert cache.num_blocks == 4
    views = allocate_shared_attention_kv_cache(cache, lambda n: torch.zeros(n, dtype=torch.int8))
    assert set(views) == set(specs)
    assert views["draft"].numel() == 4 * 262144 * heads
    assert views["draft"].data_ptr() == views["0"].data_ptr() + 25 * 4 * 135168 * heads
    for b, g in enumerate(groups):
        for name in g.layer_names:
            width = specs[name].page_size_bytes
            views[name].view(4, width)[b].fill_(b + 1)
    for b, g in enumerate(groups):
        for name in g.layer_names:
            assert torch.all(views[name].view(4, -1)[b] == b + 1)
    sc = generate_scheduler_kv_cache_config([cache])
    assert sc.kv_cache_groups[0].kv_cache_spec == mx
    assert group_mixed_attention(cfg, dict(specs, draft=mx)) is None
    from vllm_ascend.attention.attention_c8_mxfp import AscendC8MXFPAttentionBackendImpl
    from vllm_ascend.worker import worker as worker_module

    impl = AscendC8MXFPAttentionBackendImpl.__new__(AscendC8MXFPAttentionBackendImpl)
    layer = NS(impl=impl, v_cache_scale=torch.tensor([127]))
    cfg.compilation_config = NS(static_forward_context={"0": layer})
    worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
    worker.vllm_config = cfg
    worker.model_config = cfg.model_config
    worker.use_v2_model_runner = True
    worker.model_runner = NS(supports_standardized_shared_kv_backing=True, use_sparse=False, use_compress=False)
    worker.get_kv_cache_spec = lambda: specs
    monkeypatch.setattr(worker_module, "get_kv_cache_groups", lambda *_: groups)
    available = 12156928 * heads
    assert worker._scale_kv_cache_memory_for_multi_group(available) == available
    layer.v_cache_scale.fill_(125)
    worker.model_runner.get_kv_cache_spec = lambda: specs
    with monkeypatch.context() as mp:
        mp.setattr(cfg.cache_config, "get_resolved_kv_cache_layout", lambda: pytest.fail("layout unresolved"))
        mp.setattr(worker_module.KVPPConfig, "from_vllm_config", lambda *_: NS(size=1))
        mp.setattr(worker_module, "get_ascend_config", lambda: NS(sparse_kv_offload_config=NS(enabled=False)))
        worker_module.NPUWorker.get_kv_cache_spec(worker)
    with pytest.raises(ValueError, match="neutral MXFP8"):
        worker.initialize_from_config(cache)
    assert worker._scale_kv_cache_memory_for_multi_group(available) == size
    cfg.kv_transfer_config = object()
    assert group_mixed_attention(cfg, specs) is None


@pytest.mark.parametrize("tp", [8, 4])
def test_native_transfer_groups(tp):
    import threading

    from vllm_ascend.attention.attention_c8_mxfp import mxfp_cache_views_for_spec
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import (
        GroupPull,
        KVCacheRecvingThread,
        MooncakeConnectorWorker,
        transfer_groups_need_independent_block_ids,
    )

    cfg, orig, _ = fixture(tp)
    heads = 8 // tp
    cfg.model_config.get_total_num_kv_heads = lambda: 8
    cfg.speculative_config.draft_model_config = None
    cfg.kv_transfer_config = NS(
        kv_connector_module_path=None,
        kv_connector="MooncakeConnectorV1",
        kv_connector_extra_config={"prefill": {"tp_size": tp}, "decode": {"tp_size": tp}},
    )
    specs = {("model.mtp.0.attn" if n == "draft" else f"model.layers.{n}.attn"): s for n, s in orig.items()}
    groups = group_mixed_attention(cfg, specs)
    assert groups is not None
    # Without an explicit role, both endpoint sizes must match this worker.
    cfg.kv_transfer_config.kv_connector_extra_config["decode"]["tp_size"] = 12 - tp
    assert group_mixed_attention(cfg, specs) is None
    cfg.kv_transfer_config.kv_connector_extra_config["decode"]["tp_size"] = tp
    page = (25 * 135168 + 262144) * heads
    cache = plan_mixed_attention(cfg, groups, 8 * page)
    w = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    w.vllm_config, w.kv_cache_config, w.total_layers = cfg, cache, 88
    w.block_size, w._mixed_attention_pool = 512, True
    w._layer_specs = specs
    idx = w._build_kv_group2layeridx()
    assert [s["kv_cache_group_id"] for s, _ in idx.values()] == [0, 0, 1, 2, 3]
    assert idx[1][1] == [88]

    def alloc(size):
        align = 2**21
        raw = torch.zeros(size + align, dtype=torch.int8)
        offset = (-raw.data_ptr()) % align
        return raw[offset : offset + size]

    def buffers():
        raw = allocate_shared_attention_kv_cache(cache, alloc)
        out = [None] * 89
        for spec, layers in idx.values():
            for name, i in zip(spec["layer_names"], layers):
                if i == 88:
                    out[i] = raw[name].view(32, 2, -1).unbind(1)
                else:
                    out[i] = mxfp_cache_views_for_spec(raw[name], specs[name], 512)
        views = {n: out[i] for spec, layers in idx.values() for n, i in zip(spec["layer_names"], layers)}
        assert w._get_registered_kv_tensor_buffers(views) == ([out[0][0].data_ptr()], [8 * page])
        return out

    local, remote = buffers(), buffers()

    def attrs(views, fn):
        return [[fn(t) for t in row] for row in views]

    w.block_size_scale = attrs(local, lambda t: t.shape[0] // 8)
    assert transfer_groups_need_independent_block_ids(idx, w.block_size_scale)

    def kernel(meta):
        return [w._get_kernel_block_ids(layers, meta, i, spec) for i, (spec, layers) in idx.items()]

    tables = ([1], [2], [3], [4])
    meta = NS(
        local_block_ids=tables,
        local_full_block_ids=tables,
        num_prompt_blocks=1,
        remote_block_ids=([4], [3], [2], [1]),
        remote_block_size=512,
        num_computed_tokens=0,
    )
    ids = kernel(meta)
    assert ids[1] == ([4, 5, 6, 7], [16, 17, 18, 19])
    r = KVCacheRecvingThread.__new__(KVCacheRecvingThread)
    r.vllm_config, r.kv_group2layeridx, r.block_size_scale = cfg, idx, w.block_size_scale
    r.remote_metadata_lock = threading.Lock()
    r.local_engine_id, r.local_handshake_port, r.tp_rank = "d", 1, 0
    r.pp_layer_indices, r._prefill_pp_size, r.num_draft_layers = [(0, 88)], 1, 1
    r.remote_kv_group2layeridx, r.remote_te_port = {}, {"p": {2: 3}}
    r.kv_caches_base_addr = {
        "d": {1: attrs(local, torch.Tensor.data_ptr)},
        "p": {2: attrs(remote, torch.Tensor.data_ptr)},
    }
    r.block_len_per_addr = attrs(local, lambda t: t[0].numel() * t.element_size())
    r.block_stride_per_addr = attrs(local, lambda t: t.stride(0) * t.element_size())
    r.remote_block_stride_per_addr = {"p": {2: r.block_stride_per_addr}}
    expected = {}
    for g, (_, layers) in idx.items():
        for layer in layers:
            for a, b in zip(local[layer], remote[layer]):
                for x, y in zip(*ids[g]):
                    b[y].view(torch.uint8).fill_(layer + 1)
                    expected[a[x].data_ptr()] = (b[y].data_ptr(), a[x].numel() * a.element_size())

    def copy(session, dst, src, lengths):
        assert len(dst) == len(src) == len(lengths)
        for a, b, n in zip(dst, src, lengths):
            assert expected.pop(a) == (b, n)
            offset_a = a - local[0][0].data_ptr()
            offset_b = b - remote[0][0].data_ptr()
            assert 0 <= offset_a <= page * 8 - n and 0 <= offset_b <= page * 8 - n

            def row(t, offset, n=n):
                return t.view(torch.uint8).as_strided((n,), (1,), t.storage_offset() + offset)

            row(local[0][0], offset_a).copy_(row(remote[0][0], offset_b))
        return 0

    r.engine = NS(batch_transfer_sync_read=copy)
    r._transfer_kv_cache_all_groups(
        dict(
            remote_request_id="r",
            remote_engine_id="p",
            remote_host="localhost",
            remote_handshake_port=2,
            group_pulls=[GroupPull(i, 0, 1) for i in idx],
            local_block_ids=[x for x, y in ids],
            remote_block_ids=[y for x, y in ids],
        )
    )
    assert not expected
    for g, (_, layers) in idx.items():
        for layer in layers:
            for t in local[layer]:
                for x in ids[g][0]:
                    assert (t[x].view(torch.uint8) == layer + 1).all()
    meta.num_prompt_blocks, meta.num_computed_tokens = 128, 126 * 512
    meta.remote_block_ids = (list(range(1, 129)),) + (list(range(301, 310)),) * 3
    meta.local_full_block_ids = ([0] * 126 + [5, 6],) * 4
    meta.local_block_ids = ([5, 6],) * 4
    assert kernel(meta)[2] == ([5, 6], [308, 309])
    meta.local_block_ids = ([0],) * 4
    assert kernel(meta)[2] == ([], [])
    meta.local_block_ids = ([5, 6],) * 4
    meta.local_full_block_ids = ([5, 6],) * 4
    with pytest.raises(ValueError, match="sliding-window block table"):
        kernel(meta)
    meta.remote_block_size = 1024
    with pytest.raises(ValueError, match="equal P/D block sizes"):
        kernel(meta)


@pytest.mark.parametrize("decode_tp", [1, 2, 4, 8])
def test_mixed_peer_layout_and_admission(decode_tp):
    from vllm_ascend.core.mixed_kv_cache import mixed_attention_layout

    signatures = []
    for role, tp in (("kv_producer", 8), ("kv_consumer", decode_tp)):
        cfg, specs, _ = fixture(tp)
        cfg.kv_transfer_config = multi_transfer(16, role)
        children = cfg.kv_transfer_config.kv_connector_extra_config["connectors"]
        peer = children[0]["kv_connector_extra_config"]
        peer["decode"]["tp_size"] = decode_tp
        groups = group_mixed_attention(cfg, specs)
        cache = plan_mixed_attention(cfg, groups, 2**30)
        assert _pool_bytes_per_block(groups) == 3556 * 1024 * (8 // tp)
        signature = mixed_attention_layout(generate_scheduler_kv_cache_config([cache]), tp)
        assert signature is not None
        signatures.append(signature)
        for key in ("pp_size", "pcp_size", "dcp_size"):
            for endpoint in peer.values():
                endpoint[key] = 2
                assert group_mixed_attention(cfg, specs) is None
                del endpoint[key]
        for invalid in (0, -8, True):
            peer["prefill"]["tp_size"] = invalid
            assert group_mixed_attention(cfg, specs) is None
    assert signatures[0] == signatures[1]


@pytest.mark.parametrize("suffix", [65536, 32768, 6656, 8192, 4097, 4096, 4095, 655, 512, 1])
@pytest.mark.parametrize("cached_window_blocks", [0, 3, 8])
def test_swa_pending_blocks_are_independent_of_dense_hit(suffix, cached_window_blocks):
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import MooncakeConnectorWorker

    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker.block_size, worker._mixed_attention_pool = 512, True
    worker.block_size_scale = [[1]]
    spec = {"kv_cache_spec_type": "SlidingWindowSpec", "kv_cache_group_id": 1}
    tail = list(range(120, 129))
    local = [0] * 120 + list(range(1, 9))
    pending = local[120 + cached_window_blocks :]
    meta = NS(
        num_prompt_blocks=128,
        num_computed_tokens=65536 - suffix,
        remote_block_size=512,
        local_block_ids=([], pending + [99]),
        local_full_block_ids=([], local + [99]),
        remote_block_ids=([], tail),
    )
    assert worker._get_kernel_block_ids([0], meta, 1, spec) == (pending, tail[1 + cached_window_blocks :])
    if pending:
        for incomplete in ([], tail[2 + cached_window_blocks :], tail[:-1] + [0]):
            meta.remote_block_ids = ([], incomplete)
            with pytest.raises(ValueError, match="pending sliding-window"):
                worker._get_kernel_block_ids([0], meta, 1, spec)


@pytest.mark.parametrize("decode_tp", [1, 2, 4, 8])
def test_mixed_tp8_head_gather(decode_tp):
    """Use real strided MXFP views and copy the exact byte ranges requested by Mooncake."""
    import threading
    from collections import defaultdict

    from vllm_ascend.attention.attention_c8_mxfp import mxfp_paged_cache_views
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import (
        GroupPull,
        KVCacheRecvingThread,
        transfer_groups_need_independent_block_ids,
    )

    def buffers(heads):
        packet = torch.zeros(2 * heads * 135168, dtype=torch.int8)
        mx = mxfp_paged_cache_views(packet, 2, heads, 128, 128, 512)
        draft = tuple(torch.zeros((2, 512, heads, 128), dtype=torch.bfloat16) for _ in range(2))
        return [mx, draft]

    def attrs(views, fn):
        return [[fn(t) for t in row] for row in views]

    heads = 8 // decode_tp
    local = buffers(heads)
    r = KVCacheRecvingThread.__new__(KVCacheRecvingThread)
    r.vllm_config = NS(speculative_config=NS(), model_config=NS(hf_text_config=NS(model_type="iquest_q1")))
    r.is_hma_required = r._mixed_attention_pool = True
    r.kv_group2layeridx = {
        i: ({"kv_cache_group_id": 0, "kv_cache_spec_type": "FullAttentionSpec"}, [i]) for i in range(2)
    }
    r.block_size_scale = [[1] * 4, [1] * 2]
    assert not transfer_groups_need_independent_block_ids(r.kv_group2layeridx, r.block_size_scale)
    r.kv_caches = {"model.layers.0.attn": local[0], "model.mtp.0.attn": local[1]}
    r.remote_metadata_lock, r.pending_reformat_lock = threading.Lock(), threading.Lock()
    r.pending_reformat = defaultdict(dict)
    r.local_engine_id, r.local_handshake_port, r.tp_rank = "d", 1, 0
    r.pp_layer_indices, r._prefill_pp_size, r.num_draft_layers, r.num_layers = [(0, 1)], 1, 1, 1
    r.remote_kv_group2layeridx, r.remote_te_port = {}, {"p": {2: 3}}
    r.block_len_per_addr = attrs(local, lambda t: t[0].numel() * t.element_size())
    r.block_stride_per_addr = attrs(local, lambda t: t.stride(0) * t.element_size())
    r.kv_caches_base_addr = {"d": {1: attrs(local, torch.Tensor.data_ptr)}, "p": {}}
    expected = {}

    def copy(session, dst, src, lengths):
        assert len(dst) == len(src) == len(lengths) == 6
        for target, source, n in zip(dst, src, lengths):
            dest, origin = expected.pop((target, source))
            assert n == origin.numel() == dest.numel()
            dest.copy_(origin)
        return 0

    r.engine = NS(batch_transfer_sync_read=copy)
    for rank in reversed(range(heads)):
        remote = buffers(1)
        r.kv_caches_base_addr["p"][2] = attrs(remote, torch.Tensor.data_ptr)
        r.remote_block_stride_per_addr = {"p": {2: attrs(remote, lambda t: t.stride(0) * t.element_size())}}
        for i, (a, b) in enumerate(zip(local, remote)):
            for part, (x, y) in enumerate(zip(a, b)):
                if i:
                    y[1].copy_((torch.arange(512) % 16 + rank * 16 + part).view(512, 1, 1))
                else:
                    y[1].view(torch.uint8).fill_(10 * rank + part + 1)
                source = y[1].view(torch.uint8).view(-1)
                target = x[1].view(torch.uint8).view(heads, -1)[rank]
                expected[target.data_ptr(), source.data_ptr()] = (target, source)
        r._transfer_kv_cache_all_groups(
            dict(
                request_id="q",
                remote_request_id="r",
                remote_engine_id="p",
                remote_host="localhost",
                remote_handshake_port=2,
                group_pulls=[GroupPull(i, rank, heads, is_group_transfer_end=rank == heads - 1) for i in range(2)],
                local_block_ids=([1],),
                remote_block_ids=([1],),
            )
        )
        assert not expected
    r._reformat_pending_kv_caches("q")
    for part, x in enumerate(local[0]):
        for rank in range(heads):
            assert torch.all(x[1, rank].view(torch.uint8) == 10 * rank + part + 1)
    for part, x in enumerate(local[1]):
        for rank in range(heads):
            expected_values = (torch.arange(512) % 16 + rank * 16 + part).view(512, 1)
            assert torch.all(x[1, :, rank, :] == expected_values)
    assert all(not torch.any(x[0].view(torch.uint8)) for row in local for x in row)


def test_mixed_handoff_validation():
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import MooncakeConnectorScheduler

    scheduler = MooncakeConnectorScheduler.__new__(MooncakeConnectorScheduler)
    scheduler._mixed_layout = "layout"
    scheduler.block_size = 512
    scheduler.kv_cache_groups = [None] * 4
    scheduler._state_prefill_token_count = lambda n: n
    scheduler.vllm_config = NS(kv_transfer_config=NS(get_from_extra_config={"prefill": {"tp_size": 8}}.get))
    params = dict(
        do_remote_prefill=True,
        mixed_attention_layout="layout",
        remote_ptp_size=8,
        remote_block_size=512,
        remote_block_ids=[[1, 2]] * 4,
    )
    request = NS(prompt_token_ids=[0] * 1024, kv_transfer_params=params)
    assert scheduler.get_num_new_matched_tokens(request, 512) == (512, True)
    for key, bad in dict(
        mixed_attention_layout=None,
        remote_ptp_size=4,
        remote_block_size=256,
        remote_block_ids=[[1]],
        remote_pcp_size=2,
        remote_dcp_size=2,
    ).items():
        request.kv_transfer_params = {**params, key: bad}
        with pytest.raises(ValueError, match="Incompatible mixed attention"):
            scheduler.get_num_new_matched_tokens(request, 512)


@pytest.mark.parametrize("swa_c4", [True, False])
@pytest.mark.parametrize("role", [None, "kv_producer", "kv_consumer"])
def test_c4_hma_shared_budget(monkeypatch, swa_c4, role):
    from vllm_ascend.attention.attention_c4_hybrid_mxfp import (
        AscendC4HybridMXFPAttentionBackendImpl,
        mxfp4_hybrid_cache_spec,
    )
    from vllm_ascend.attention.attention_c8_mxfp import AscendC8MXFPAttentionBackendImpl
    from vllm_ascend.core.mixed_kv_cache import has_mixed_attention_pool
    from vllm_ascend.worker import worker as worker_module

    cfg, _, _ = fixture()
    cfg.additional_config.update(enable_c4_hybrid_kv=True, enable_mxfp4_kv=True)
    if role is not None:
        cfg.kv_transfer_config = multi_transfer(1, role)
        cfg.parallel_config.data_parallel_size = 1
        cfg.parallel_config.data_parallel_rank = 0
        cfg.speculative_config.num_speculative_tokens = 5 if role == "kv_consumer" else 1
    params = dict(block_size=512, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    draft = FullAttentionSpec(**params)
    full = mxfp4_hybrid_cache_spec(draft)
    window = SlidingWindowSpec(**params, sliding_window=4096)
    swa = mxfp4_hybrid_cache_spec(window) if swa_c4 else mxfp_cache_spec(window, force_mxfp8=True)
    specs = {"draft": draft, **{str(i): full if i < 25 else swa for i in range(88)}}
    groups = group_mixed_attention(cfg, specs)
    assert groups is not None
    assert [len(g.layer_names) for g in groups] == [26, 21, 21, 21]
    ratio = 1 if swa_c4 else 2
    assert groups[0].kv_cache_spec.kv_cache_specs["0"].block_size == 512 * ratio
    assert groups[1].kv_cache_spec.block_size == 512
    assert groups[1].kv_cache_spec.page_size_bytes == 69632 * ratio
    assert groups[1].kv_cache_spec.page_size_padded == (None if swa_c4 else 139264)
    size = (25 * 69632 + 262144) * ratio
    assert _pool_bytes_per_block(groups) == size
    cache = plan_mixed_attention(cfg, groups, 4 * size)
    assert cache is not None and cache.num_blocks == 4 and has_mixed_attention_pool(cache)
    views = allocate_shared_attention_kv_cache(cache, lambda n: torch.zeros(n, dtype=torch.int8))
    assert views["0"].data_ptr() == views["25"].data_ptr()
    assert views["draft"].data_ptr() - views["0"].data_ptr() == 25 * 4 * 69632 * ratio

    c4 = AscendC4HybridMXFPAttentionBackendImpl.__new__(AscendC4HybridMXFPAttentionBackendImpl)
    c8 = AscendC8MXFPAttentionBackendImpl.__new__(AscendC8MXFPAttentionBackendImpl)
    c4_layer = NS(impl=c4, v_cache_scale=torch.tensor([119]))
    c8_layer = NS(impl=c8, v_cache_scale=torch.tensor([127]))
    cfg.compilation_config = NS(static_forward_context={"0": c4_layer, "25": c4_layer if swa_c4 else c8_layer})
    worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
    worker.vllm_config = cfg
    worker.model_config = cfg.model_config
    worker.use_v2_model_runner = True
    worker.model_runner = NS(supports_standardized_shared_kv_backing=True, use_sparse=False, use_compress=False)
    worker.get_kv_cache_spec = lambda: specs
    monkeypatch.setattr(worker_module, "get_kv_cache_groups", lambda *_: groups)
    assert worker._scale_kv_cache_memory_for_multi_group(4 * size) == 4 * size
    if not swa_c4:
        c8_layer.v_cache_scale.fill_(125)
        with pytest.raises(ValueError, match="Refusing per-layer budget scaling"):
            worker._scale_kv_cache_memory_for_multi_group(4 * size)

    per_layer = [NS(layer_names=[name], kv_cache_spec=spec) for name, spec in specs.items()]
    monkeypatch.setattr(worker_module, "get_kv_cache_groups", lambda *_: per_layer)
    with pytest.raises(ValueError, match="89 per-layer groups"):
        worker._scale_kv_cache_memory_for_multi_group(4 * size)


def test_iquest_c4_hma_rejects_planner_fallback():
    from vllm_ascend.attention.attention_c4_hybrid_mxfp import mxfp4_hybrid_cache_spec
    from vllm_ascend.patch.platform.patch_kv_cache_utils import _ascend_get_kv_cache_config_from_groups

    cfg, _, _ = fixture()
    cfg.additional_config.update(enable_c4_hybrid_kv=True, enable_mxfp4_kv=True)
    params = dict(block_size=512, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    draft = FullAttentionSpec(**params)
    full = mxfp4_hybrid_cache_spec(draft)
    swa = mxfp4_hybrid_cache_spec(SlidingWindowSpec(**params, sliding_window=4096))
    specs = {"draft": draft, "target": full, "swa": swa}
    groups = group_mixed_attention(cfg, specs)
    assert groups is not None
    # A caller with an explicit memory budget can bypass worker profiling.
    with pytest.raises(ValueError, match="cannot build the shared pool"):
        _ascend_get_kv_cache_config_from_groups(cfg, groups[1:], 2**30)

    cfg.additional_config["c8_swa_mx_scale_alg"] = 0
    with pytest.raises(ValueError, match="c8_swa_mx_scale_alg=1"):
        group_mixed_attention(cfg, specs)
    cfg.scheduler_config.disable_hybrid_kv_cache_manager = True
    assert group_mixed_attention(cfg, specs) is None
    cfg.scheduler_config.disable_hybrid_kv_cache_manager = False
    cfg.model_config.hf_text_config.model_type = "other"
    assert group_mixed_attention(cfg, specs) is None


def test_c4_hma_distinct_page_tables_share_tail(monkeypatch):
    from vllm_ascend.attention import attention_c4_hybrid_mxfp as m

    impl = m.AscendC4HybridMXFPAttentionBackendImpl.__new__(m.AscendC4HybridMXFPAttentionBackendImpl)
    full = torch.tensor([[2, 3]], dtype=torch.int32)
    swa = torch.tensor([[8, 9]], dtype=torch.int32)
    cu_q = torch.tensor([0, 1], dtype=torch.int32)
    seq = torch.tensor([513], dtype=torch.int32)
    shared = {"c4_full_block_table": full, "c4_hybrid_step_lengths": (cu_q, seq)}
    meta = NS(query_start_loc_gpu=cu_q, seq_lens_gpu=seq, qfa_shared_metadata_cache=shared)
    alloc = m._DeviceTailSlotAllocator(16, 4, 512, torch.device("cpu"), 0, 0)
    calls = []

    class CaptureKernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: calls.append(args[2])

    monkeypatch.setattr(m, "_update_tail_alloc_kernel", CaptureKernel())
    monkeypatch.setattr(m, "_is_npu_stream_capturing", lambda: False)
    for table in (swa, full):
        meta.block_tables = table
        cu, lengths, bt, total, valid, _ = impl._get_step_lengths_i32(meta, 1)
        assert bt is table
        impl._run_tail_alloc_once(meta, cu, lengths, bt, total, valid, alloc, 512)
    assert len(calls) == 1 and calls[0] is full


def test_c4_full_c8_swa_hma_overlay():
    from vllm_ascend.attention.attention_c4_hybrid_mxfp import (
        mxfp4_hybrid_cache_spec,
        mxfp4_hybrid_cache_views_for_spec,
        mxfp4_hybrid_packet_size_bytes,
    )
    from vllm_ascend.core.mixed_kv_cache import has_mixed_attention_pool

    cfg, _, _ = fixture(tp=8)
    cfg.additional_config = {
        "c8_full_mx_scale_alg": 1,
        "c8_swa_mx_scale_alg": 1,
        "enable_mxfp4_kv": True,
        "enable_c4_hybrid_kv": True,
    }
    p = dict(block_size=512, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    draft = FullAttentionSpec(**p)
    c4_512 = mxfp4_hybrid_cache_spec(draft)
    c8_swa_512 = mxfp_cache_spec(SlidingWindowSpec(**p, sliding_window=4096), force_mxfp8=True)
    assert c4_512.page_size_bytes == 69632
    assert c8_swa_512.page_size_bytes == 135168

    specs = {"draft": draft, **{str(i): c4_512 if i < 25 else c8_swa_512 for i in range(88)}}
    groups = group_mixed_attention(cfg, specs)
    assert groups is not None
    assert [len(g.layer_names) for g in groups] == [26, 21, 21, 21]
    g0_spec = groups[0].kv_cache_spec
    assert g0_spec.kv_cache_specs["0"].block_size == 1024
    assert g0_spec.kv_cache_specs["0"].page_size_bytes == 139264
    assert g0_spec.kv_cache_specs["draft"].block_size == 1024
    assert g0_spec.kv_cache_specs["draft"].page_size_bytes == 524288
    assert groups[1].kv_cache_spec.block_size == 512
    assert groups[1].kv_cache_spec.page_size_padded == 139264
    assert groups[1].kv_cache_spec.page_size_bytes == 139264

    per_blk = 25 * 139264 + 524288
    assert _pool_bytes_per_block(groups) == per_blk
    cache = plan_mixed_attention(cfg, groups, per_blk * 4 + 123)
    assert cache is not None and cache.num_blocks == 4
    assert has_mixed_attention_pool(cache)
    views = allocate_shared_attention_kv_cache(cache, lambda n: torch.zeros(n, dtype=torch.int8))
    assert views["draft"].numel() == 4 * 524288
    assert views["draft"].data_ptr() == views["0"].data_ptr() + 25 * 4 * 139264
    c4_views = mxfp4_hybrid_cache_views_for_spec(
        views["0"], g0_spec.kv_cache_specs["0"], kernel_block_size=512
    )
    assert len(c4_views) == 4
    assert c4_views[0].shape == (8, 1, 2, 512, 32)
    assert c4_views[0].stride(0) == 69632
    assert mxfp4_hybrid_packet_size_bytes(1, 512, 128, 128) == 69632
    sc = generate_scheduler_kv_cache_config([cache])
    assert sc.kv_cache_groups[0].kv_cache_spec.block_size == 1024
    assert sc.kv_cache_groups[1].kv_cache_spec.block_size == 512


def test_c4_full_c8_swa_hma_overlay_bs256():
    import math

    from vllm_ascend.attention.attention_c4_hybrid_mxfp import (
        mxfp4_hybrid_cache_spec,
        mxfp4_hybrid_cache_views_for_spec,
        mxfp4_hybrid_packet_size_bytes,
    )
    from vllm_ascend.core.mixed_kv_cache import has_mixed_attention_pool

    cfg, _, _ = fixture(tp=8)
    cfg.additional_config = {
        "c8_full_mx_scale_alg": 1,
        "c8_swa_mx_scale_alg": 1,
        "enable_mxfp4_kv": True,
        "enable_c4_hybrid_kv": True,
    }
    p = dict(block_size=256, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    draft = FullAttentionSpec(**p)
    c4_256 = mxfp4_hybrid_cache_spec(draft)
    c8_swa_256 = mxfp_cache_spec(SlidingWindowSpec(**p, sliding_window=4096), force_mxfp8=True)
    assert c4_256.page_size_bytes == 34816
    assert c8_swa_256.page_size_bytes == 67584

    specs = {"draft": draft, **{str(i): c4_256 if i < 25 else c8_swa_256 for i in range(88)}}
    groups = group_mixed_attention(cfg, specs)
    assert groups is not None
    assert [len(g.layer_names) for g in groups] == [26, 21, 21, 21]
    g0_spec = groups[0].kv_cache_spec
    assert g0_spec.kv_cache_specs["0"].block_size == 512
    assert g0_spec.kv_cache_specs["0"].page_size_bytes == 69632
    assert g0_spec.kv_cache_specs["draft"].block_size == 512
    assert g0_spec.kv_cache_specs["draft"].page_size_bytes == 262144
    assert groups[1].kv_cache_spec.block_size == 256
    assert groups[1].kv_cache_spec.unpadded_page_size_bytes == 67584
    assert groups[1].kv_cache_spec.page_size_padded == 69632
    assert groups[1].kv_cache_spec.page_size_bytes == 69632

    group_block_sizes = [
        g0_spec.kv_cache_specs["0"].block_size,
        *[g.kv_cache_spec.block_size for g in groups[1:]],
    ]
    assert group_block_sizes == [512, 256, 256, 256]
    assert math.lcm(*group_block_sizes) == 512

    per_blk = 25 * 69632 + 262144
    assert per_blk == 2002944
    assert _pool_bytes_per_block(groups) == per_blk
    cache = plan_mixed_attention(cfg, groups, per_blk * 4 + 123)
    assert cache is not None and cache.num_blocks == 4
    assert has_mixed_attention_pool(cache)
    views = allocate_shared_attention_kv_cache(cache, lambda n: torch.zeros(n, dtype=torch.int8))
    assert views["draft"].numel() == 4 * 262144
    assert views["draft"].data_ptr() == views["0"].data_ptr() + 25 * 4 * 69632
    c4_views = mxfp4_hybrid_cache_views_for_spec(
        views["0"], g0_spec.kv_cache_specs["0"], kernel_block_size=512
    )
    assert len(c4_views) == 4
    assert c4_views[0].shape == (4, 1, 2, 512, 32)
    assert c4_views[0].stride(0) == 69632
    assert mxfp4_hybrid_packet_size_bytes(1, 512, 128, 128) == 69632
    sc = generate_scheduler_kv_cache_config([cache])
    assert sc.kv_cache_groups[0].kv_cache_spec.block_size == 512
    assert sc.kv_cache_groups[1].kv_cache_spec.block_size == 256


def test_c4_full_c8_swa_hma_pd_transfer_bs256():
    from vllm_ascend.attention.attention_c4_hybrid_mxfp import (
        _PINNED_STAMP_SENTINEL,
        _DeviceTailSlotAllocator,
        mxfp4_hybrid_cache_spec,
        mxfp4_hybrid_cache_views_for_spec,
    )
    from vllm_ascend.attention.attention_c8_mxfp import mxfp_cache_views_for_spec
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import MooncakeConnectorWorker

    cfg, _, _ = fixture(tp=8)
    cfg.model_config.get_total_num_kv_heads = lambda: 8
    cfg.speculative_config.draft_model_config = None
    cfg.additional_config = {
        "c8_full_mx_scale_alg": 1,
        "c8_swa_mx_scale_alg": 1,
        "enable_mxfp4_kv": True,
        "enable_c4_hybrid_kv": True,
    }
    cfg.kv_transfer_config = NS(
        kv_connector_module_path=None,
        kv_connector="MooncakeConnectorV1",
        kv_connector_extra_config={"prefill": {"tp_size": 8}, "decode": {"tp_size": 8}},
    )
    p = dict(block_size=256, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    draft = FullAttentionSpec(**p)
    c4_256 = mxfp4_hybrid_cache_spec(draft)
    c8_swa_256 = mxfp_cache_spec(SlidingWindowSpec(**p, sliding_window=4096), force_mxfp8=True)
    specs = {"model.mtp.0.attn": draft, **{f"model.layers.{i}.attn": c4_256 if i < 25 else c8_swa_256 for i in range(88)}}

    groups_p = group_mixed_attention(cfg, specs)
    groups_d = group_mixed_attention(cfg, specs)
    assert groups_p is not None and groups_d is not None
    per_blk = 25 * 69632 + 262144
    cache_p = plan_mixed_attention(cfg, groups_p, per_blk * 8)
    cache_d = plan_mixed_attention(cfg, groups_d, per_blk * 8)
    assert cache_p is not None and cache_d is not None
    from vllm_ascend.core.mixed_kv_cache import mixed_attention_layout
    assert mixed_attention_layout(cache_p, 8) == mixed_attention_layout(cache_d, 8)

    # Verify _is_immutable_constant_scale filtering in _as_transfer_kv_cache_tuple & registration
    def _aligned_alloc(size):
        align = 2**21
        buf = torch.zeros(size + align, dtype=torch.int8)
        off = (-buf.data_ptr()) % align
        return buf[off : off + size]

    raw = allocate_shared_attention_kv_cache(cache_d, _aligned_alloc)
    shared_vs = torch.full((8, 1, 8, 4, 16, 2), 127, dtype=torch.uint8)
    shared_vs._is_immutable_constant_scale = True
    views = {}
    for g in groups_d:
        for n in g.layer_names:
            if n == "model.mtp.0.attn":
                views[n] = raw[n].view(8, 2, -1).unbind(1)
            elif int(n.split(".")[2]) < 25:
                views[n] = mxfp4_hybrid_cache_views_for_spec(
                    raw[n], g.kv_cache_spec.kv_cache_specs[n], kernel_block_size=512
                )
            else:
                v = mxfp_cache_views_for_spec(raw[n], g.kv_cache_spec, kernel_block_size=256, force_mxfp8=True)
                views[n] = (v[0], v[1], v[2], shared_vs)
    assert len(MooncakeConnectorWorker._as_transfer_kv_cache_tuple(views["model.layers.0.attn"])) == 4
    assert len(MooncakeConnectorWorker._as_transfer_kv_cache_tuple(views["model.layers.25.attn"])) == 3

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

    assert len(KVPoolWorker._as_cache_tuple(views["model.layers.0.attn"])) == 4
    assert len(KVPoolWorker._as_cache_tuple(views["model.layers.25.attn"])) == 3

    w = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    w.vllm_config, w.kv_cache_config, w.block_size, w._mixed_attention_pool = cfg, cache_d, 256, True
    w.total_layers, w._layer_specs = 88, specs
    w.block_size_scale = [[1] * 4 for _ in range(89)]
    idx = w._build_kv_group2layeridx()
    assert w._get_registered_kv_tensor_buffers(views) == ([views["model.layers.0.attn"][0].data_ptr()], [8 * per_blk])

    # Heterogeneous group block_size: num_computed_tokens=1024 skips 2 Full(512) blocks
    meta = NS(
        local_block_ids=([3, 4], [10], [11], [12]),
        local_full_block_ids=([1, 2, 3, 4], [10], [11], [12]),
        num_prompt_blocks=4,
        remote_block_ids=([5, 6, 7, 8], [10], [11], [12]),
        remote_block_size=256,
        num_computed_tokens=1024,
    )
    loc_f, rem_f = w._get_kernel_block_ids(idx[0][1], meta, 0, idx[0][0])
    assert loc_f == [3, 4] and rem_f == [7, 8]

    # Allocator pin/unpin refcounting and eviction protection
    alloc = _DeviceTailSlotAllocator(
        num_blocks=16, tail_cap=4, block_size=512,
        device=torch.device("cpu"), first_layer_id=0, first_cache_ptr=0,
    )
    assert alloc.query_and_pin_for_send(2) == -1
    ts1, ts2 = alloc.alloc_and_pin_for_recv_batch([2, 4])
    assert ts1 > 0 and ts2 > 0 and ts1 != ts2
    assert int(alloc.slot_stamp[ts1].item()) == _PINNED_STAMP_SENTINEL
    assert alloc.query_and_pin_for_send(2) == ts1
    alloc.unpin_after_send(ts1)
    # The receive pin still protects the slot.
    assert int(alloc.slot_stamp[ts1].item()) == _PINNED_STAMP_SENTINEL
    alloc.unpin_after_recv(ts1)
    assert int(alloc.slot_stamp[ts1].item()) < _PINNED_STAMP_SENTINEL
    alloc.unpin_after_recv(ts2)


def test_c4_sliding_tail_config_and_arena():
    import pytest

    from vllm_ascend.ascend_config import AscendConfig
    from vllm_ascend.attention.attention_c4_hybrid_mxfp import (
        AscendC4HybridMXFPAttentionBackendImpl,
        _C4HybridSharedSideArena,
    )

    # Validation helper checks (32..512, multiple of 32)
    impl = AscendC4HybridMXFPAttentionBackendImpl.__new__(AscendC4HybridMXFPAttentionBackendImpl)
    for ok_t in (32, 64, 96, 128, 256, 512):
        impl.c4_hybrid_tail_tokens = ok_t
        assert impl._tail_tokens(512) == ok_t
    for bad_t in (0, 16, 100, 640):
        impl.c4_hybrid_tail_tokens = bad_t
        with pytest.raises(ValueError):
            impl._tail_tokens(512)

    # Defaults must agree with the native backend and PD transport.
    import inspect
    src = inspect.getsource(AscendConfig)
    assert "c4_hybrid_sink_tokens: int = 0" in src
    assert "c4_hybrid_tail_tokens: int = 128" in src
    assert "c4_hybrid_tail_tokens % 32 == 0" in src

    # Shared side arena sizing: 4x smaller than 512-token block tail (6,553,600 -> 1,638,400 B/req)
    layers = [f"model.layers.{i}.attn" for i in range(25)]
    arena = _C4HybridSharedSideArena(
        layer_order=layers,
        tail_cap=4,
        block_size=512,
        num_kv_heads=1,
        head_dim=128,
        device=torch.device("cpu"),
        tail_tokens=128,
    )
    assert arena.tail_tokens == 128
    assert arena.tail_req_slot_bytes == 25 * 2 * 128 * 1 * 128 * 2 == 1_638_400
    assert tuple(arena.tail_arena.shape) == (4, 25, 2, 128, 1, 128)
    assert not hasattr(arena, "sink_base_ptr")
    assert arena.tail_base_ptr % (2 * 1024 * 1024) == 0



def test_c4_tail_blocks():
    import pytest

    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import _c4_tail_blocks

    for length in (1, 12, 16, 31, 32, 128, 511, 512):
        assert _c4_tail_blocks(length, 512, [4, 7], [8, 3], 512) == (4, 8)
    for length in (513, 601, 1024):
        assert _c4_tail_blocks(length, 512, [4, 7], [8, 3], 512) == (7, 3)
    # A Full page split in two must use the same kernel IDs as the attention allocator.
    for length, expected in [(1, (8, 16)), (512, (8, 16)), (513, (9, 17)), (1024, (9, 17)), (1025, (14, 6))]:
        assert _c4_tail_blocks(length, 1024, [4, 7], [8, 3], 512) == expected
    with pytest.raises(ValueError):
        _c4_tail_blocks(512, 512, [4], [8], 384)
    with pytest.raises(ValueError):
        _c4_tail_blocks(513, 512, [4, 7], [8], 512)


def test_c4_tail_rdma_addresses():
    import pytest

    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import _c4_tail_read

    arena = NS(tail_base_ptr=10000, tail_req_slot_bytes=128, tail_cap=4)
    assert _c4_tail_read(arena, 2, 3, (20000, 128)) == (10256, 20384, 128)
    for local, remote, meta in [
        (0, 1, (1, 128)),
        (4, 1, (1, 128)),
        (1, -1, (1, 128)),
        (1, 1, (1, 64)),
        (1, 1, (0, 128)),
    ]:
        with pytest.raises(RuntimeError):
            _c4_tail_read(arena, local, remote, meta)
