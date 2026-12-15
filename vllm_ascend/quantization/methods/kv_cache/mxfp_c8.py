import torch
from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

from vllm_ascend.ascend_config import get_ascend_config

from ..base import AscendAttentionScheme


def _quant_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor):
    if param.numel() == 1 and loaded_weight.numel() == 1:
        param.data.fill_(loaded_weight.item())
    else:
        # ModelSlim exports the per-channel V cache scale as a column vector
        # ([hidden, 1]); flatten it first. The loader delivers the FULL-width
        # scale on every rank (attention-module parameters bypass the
        # ColumnParallelLinear sharding), so slice it here following the same
        # rule vLLM uses to replicate KV heads under GQA TP: with
        # num_kv_heads < tp_size each head is replicated across
        # tp_size // num_kv_heads ranks and rank r owns the slice of
        # head r // (tp_size // num_kv_heads); otherwise a plain narrow.
        # Some recipes store one set of per-channel scales shared by every KV
        # head; tile it out to this rank's head count first.
        if loaded_weight.dim() != 1:
            loaded_weight = loaded_weight.flatten()
        if loaded_weight.numel() < param.numel() and param.numel() % loaded_weight.numel() == 0:
            loaded_weight = loaded_weight.repeat(param.numel() // loaded_weight.numel())
        if loaded_weight.numel() != param.numel():
            tp_rank = get_tensor_model_parallel_rank()
            tp_size = get_tensor_model_parallel_world_size()
            head_dim = param.numel()  # this rank's full (possibly replicated) head width
            total = loaded_weight.numel()
            num_heads_total = total // head_dim if total % head_dim == 0 else None
            if num_heads_total is None or num_heads_total < 1:
                raise AssertionError(
                    "[vllm-ascend/MXFP8_PER_CHANNEL] Cannot map V cache scale of "
                    f"{total} elements onto a per-rank head width of {head_dim} "
                    f"(TP size {tp_size}, TP rank {tp_rank})."
                )
            heads_per_rank_group = max(1, tp_size // num_heads_total)
            src_head = tp_rank // heads_per_rank_group
            loaded_weight = loaded_weight.narrow(0, src_head * head_dim, head_dim)
        assert param.numel() == loaded_weight.numel(), (
            "[vllm-ascend/MXFP8_PER_CHANNEL] V cache scale size mismatch: parameter "
            f"has {param.numel()} elements but the sliced weight has "
            f"{loaded_weight.numel()} (TP size "
            f"{get_tensor_model_parallel_world_size()}, TP rank "
            f"{get_tensor_model_parallel_rank()})."
        )
        param.data.copy_(loaded_weight.view_as(param))


class AscendC8MXFPKVCacheAttentionMethod(AscendAttentionScheme):
    """MXFP8 KV cache storage for dense-attention models.

    K/V are cached as FP8 E4M3 and their E8M0 scales are stored in extra
    cache tensors: K uses dynamic per-token-group scales written at scatter
    time, V uses the static per-channel E8M0 scale stored in the ModelSlim
    checkpoint. Enabled with ``--kv-cache-dtype mxfp8``.
    """

    def __init__(self, quant_description: dict, prefix: str):
        self.quant_description = quant_description
        self.prefix = prefix

    def create_weights(self, layer: torch.nn.Module) -> None:
        layer.kv_cache_torch_dtype = torch.float8_e4m3fn
        if hasattr(layer, "impl"):
            from vllm_ascend.attention.attention_c8_mxfp import (
                AscendC8MXFPAttentionBackend,
                AscendC8MXFPAttentionBackendImpl,
            )

            config = get_ascend_config()
            # create_weights also runs in unit tests without a VllmConfig
            # context; there it must keep the non-DCP class swap.
            vllm_config = get_current_vllm_config_or_none()
            parallel_config = None if vllm_config is None else vllm_config.parallel_config
            dcp_enabled = bool(
                parallel_config is not None and parallel_config.decode_context_parallel_size > 1
            )
            if dcp_enabled and parallel_config.cp_kv_cache_interleave_size != 1:
                raise ValueError(
                    "C8-MXFP8/QFA + DCP requires cp_kv_cache_interleave_size=1: the "
                    "device-side shard lengths and the SWA shard window assume token "
                    f"interleaving, got {parallel_config.cp_kv_cache_interleave_size}."
                )
            rotation = getattr(config, "c8_qk_rotation", "none")
            if rotation == "hadamard" and layer.head_size != 128:
                raise ValueError("c8_qk_rotation=hadamard requires Q/K head dimension 128.")
            layer.attn_backend = AscendC8MXFPAttentionBackend
            if dcp_enabled:
                from vllm_ascend.attention.attention_c8_mxfp_dcp import AscendC8MXFPAttentionDCPImpl

                layer.impl.__class__ = AscendC8MXFPAttentionDCPImpl
            else:
                layer.impl.__class__ = AscendC8MXFPAttentionBackendImpl
            # Changing __class__ does not invoke the new class's __init__, so
            # initialize the state the impl relies on here.
            layer.impl.enable_hamming_sparse = False
            layer.impl.c8_qk_rotation = rotation
            # Replicated-cache PCP: the class swap skipped the impl __init__,
            # so publish the CP flags the forward path reads (a derived impl
            # such as IQuest's sink attention may already have set them).
            layer.impl.pcp_enabled = bool(
                parallel_config is not None and parallel_config.prefill_context_parallel_size > 1
            )
            layer.impl.is_pcp_decode_sharded = bool(
                parallel_config is not None
                and parallel_config.prefill_context_parallel_size > 1
                and parallel_config.decode_context_parallel_size == 1
            )
            layer.impl.enable_kv_center = (
                bool(getattr(config, "enable_kv_center", False)) and getattr(layer, "sliding_window", None) is None
            )
            full_mx_scale_alg = getattr(config, "c8_full_mx_scale_alg", None)
            layer.impl.full_mx_recipe = full_mx_scale_alg is not None and getattr(layer, "sliding_window", None) is None
            layer.impl.mx_scale_alg = full_mx_scale_alg if layer.impl.full_mx_recipe else 0
            if getattr(layer, "sliding_window", None) is not None:
                layer.impl.mx_scale_alg = getattr(config, "c8_swa_mx_scale_alg", 0)

        hidden_size = layer.num_kv_heads * layer.head_size_v
        weight_param = torch.nn.Parameter(
            torch.full((hidden_size,), 127, dtype=torch.uint8),
            requires_grad=False,
        )
        layer.register_parameter("v_cache_scale", weight_param)
        # When loading weights, segment them according to TP
        weight_param.weight_loader = _quant_weight_loader

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(getattr(layer, "impl", None), "c8_qk_rotation", "none") == "hadamard":
            import scipy.linalg  # type: ignore

            sink_key = getattr(layer, "sink_key", None)
            device = sink_key.device if sink_key is not None else layer.v_cache_scale.device
            hadamard = torch.tensor(scipy.linalg.hadamard(128), dtype=torch.float32, device=device)
            # Keep exact +/-1 in FP32 so summing 128 BF16 channels on Cube is
            # rounding-free before multiplying by 0.08838834764831845, matching
            # the Triton butterfly bit-for-bit while keeping a stable address.
            if getattr(layer, "_c8_qk_hadamard", None) is None:
                layer.register_buffer("_c8_qk_hadamard", hadamard, persistent=False)
            layer.impl.qk_hadamard = layer._c8_qk_hadamard
            if sink_key is not None:
                # Keep the loaded parameter intact; derive its rotated basis
                # once, after weight loading, before any graph capture.
                layer.register_buffer(
                    "_c8_rotated_sink_key", (sink_key.float() @ hadamard) * 0.08838834764831845, persistent=False
                )
        vllm_config = get_current_vllm_config()
        target_dtype = vllm_config.model_config.dtype
        impl = getattr(layer, "impl", None)
        if getattr(impl, "enable_kv_center", False):
            from pathlib import Path

            from vllm.model_executor.models.utils import extract_layer_index

            center_prefix = getattr(impl, "kv_sharing_target_layer_name", None) or self.prefix
            layer_idx = extract_layer_index(center_prefix)
            path = Path(vllm_config.model_config.model) / "kv_center" / f"{layer_idx}.pt"
            if not path.exists():
                raise RuntimeError(
                    f"[kv_center] layer {layer_idx}: {path} is missing. K centering requires "
                    "<model>/kv_center/<layer>.pt for every C8-MXFP full-attention layer."
                )
            center = torch.load(path, weights_only=True, map_location="cpu")[0].reshape(-1, layer.head_size)
            total_heads = center.shape[0]
            if total_heads != layer.num_kv_heads:
                tp_rank = get_tensor_model_parallel_rank()
                tp_size = get_tensor_model_parallel_world_size()
                if total_heads >= tp_size:
                    if total_heads % tp_size != 0:
                        raise RuntimeError(
                            f"[kv_center] layer {layer_idx}: {total_heads} kv heads cannot be split across TP={tp_size}"
                        )
                    first_head = tp_rank * layer.num_kv_heads
                else:
                    first_head = tp_rank // (tp_size // total_heads) * layer.num_kv_heads
                center = center[first_head : first_head + layer.num_kv_heads]
            sink_key = getattr(layer, "sink_key", None)
            device = sink_key.device if sink_key is not None else layer.v_cache_scale.device
            center = center.to(device=device, dtype=target_dtype)
            layer.register_buffer("_c8_k_center", center, persistent=False)
            if sink_key is not None:
                centered_sink = sink_key.float() - center.reshape_as(sink_key).float()
                layer.register_buffer("_c8_centered_sink_key", centered_sink, persistent=False)
                if getattr(layer, "_c8_qk_hadamard", None) is not None:
                    layer.register_buffer(
                        "_c8_rotated_sink_key",
                        (centered_sink @ layer._c8_qk_hadamard) * 0.08838834764831845,
                        persistent=False,
                    )
        raw = layer.v_cache_scale.data
        # A minmax calibrator emits 0 for a channel whose absmax was 0;
        # sanitize to the neutral 127 so both consumers (the reciprocal below
        # and the raw bytes broadcast into the V-scale cache) stay neutral.
        if bool((raw == 0).any()):
            raw[raw == 0] = 127
        exponent = raw.to(torch.float32) - 127
        descale = torch.exp2(exponent)
        # Only the reciprocal is consumed (npu_quantize needs 1/scale); the
        # raw E8M0 bytes are broadcast into the V-scale cache as-is.
        layer.v_cache_scale_float_reciprocal = torch.nn.Parameter(
            (1 / descale).to(target_dtype),
            requires_grad=False,
        )
        if impl is not None and (
            getattr(impl, "full_mx_recipe", False) or getattr(layer, "sliding_window", None) is not None
        ):
            # Restore static per-channel V scales at output and enable P448 so
            # Full, SWA and BF16 draft pages keep neutral 127 scale bytes in
            # the shared KV pool.
            impl.qfa_v_output_scale = descale.reshape(layer.num_kv_heads, layer.head_size_v)
            impl.qfa_p_scale = torch.tensor(
                [torch.finfo(torch.float8_e4m3fn).max], dtype=torch.float32, device=raw.device
            )
            # Neutral scale bytes keep recycled packets compatible with
            # shared Full/SWA/BF16-draft pages; retain the checkpoint parameter.
            layer.register_buffer("_c8_v_cache_scale", torch.full_like(raw, 127), persistent=False)

    def apply(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache,
        attn_metadata,
        attn_type,
        scale,
        output,
    ) -> torch.Tensor:
        raise RuntimeError(
            "AscendC8MXFPKVCacheAttentionMethod.apply should not be called. "
            "C8_MXFP KV cache quantization is handled by the attention backend."
        )
