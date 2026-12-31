import os

import torch
from vllm.logger import logger
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

from vllm_ascend import envs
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



_C8_V_SCALE_CACHE: dict[str, dict[str, torch.Tensor]] = {}


def _is_c4_mxfp8_override_layer(prefix: str, is_swa: bool) -> bool:
    raw = os.environ.get("VLLM_ASCEND_C4_MXFP8_LAYERS", "").strip().lower()
    if not raw:
        return False
    if raw == "swa":
        return bool(is_swa)
    from vllm.model_executor.models.utils import extract_layer_index

    try:
        layer_ids = {int(x.strip()) for x in raw.split(",") if x.strip()}
        return extract_layer_index(prefix) in layer_ids
    except ValueError:
        return False


def _load_c8_v_scale_override(prefix: str, path: str) -> torch.Tensor | None:
    if path not in _C8_V_SCALE_CACHE:
        from safetensors import safe_open

        data: dict[str, torch.Tensor] = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                data[k] = f.get_tensor(k)
        _C8_V_SCALE_CACHE[path] = data
    table = _C8_V_SCALE_CACHE[path]
    for cand in (f"{prefix}.fa_v.scale", f"{prefix.removesuffix('.attn')}.fa_v.scale"):
        if cand in table:
            return table[cand]
    from vllm.model_executor.models.utils import extract_layer_index

    try:
        lid = extract_layer_index(prefix)
        cand = f"model.layers.{lid}.self_attn.fa_v.scale"
        if cand in table:
            return table[cand]
    except ValueError:
        pass
    raise RuntimeError(f"[c8_v_scale_override] No fa_v.scale key found for prefix={prefix!r} in {path}")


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
            rotation = getattr(config, "c8_qk_rotation", "none")
            if rotation == "hadamard" and layer.head_size != 128:
                raise ValueError("c8_qk_rotation=hadamard requires Q/K head dimension 128.")
            is_swa = getattr(layer, "sliding_window", None) is not None
            c4_mxfp8_override = bool(getattr(config, "enable_c4_hybrid_kv", False)) and _is_c4_mxfp8_override_layer(
                self.prefix, is_swa
            )
            if getattr(config, "enable_c4_hybrid_kv", False) and not c4_mxfp8_override:
                from vllm_ascend.attention.attention_c4_hybrid_mxfp import (
                    AscendC4HybridMXFPAttentionBackend,
                    AscendC4HybridMXFPAttentionBackendImpl,
                )

                layer.attn_backend = AscendC4HybridMXFPAttentionBackend
                layer.impl.__class__ = AscendC4HybridMXFPAttentionBackendImpl
                layer.impl.is_c4_hybrid_kv = True
                layer.impl.c4_hybrid_sink_tokens = int(getattr(config, "c4_hybrid_sink_tokens", 16))
                layer.impl.c4_hybrid_tail_tokens = int(getattr(config, "c4_hybrid_tail_tokens", 128))
            else:
                layer.attn_backend = AscendC8MXFPAttentionBackend
                layer.impl.__class__ = AscendC8MXFPAttentionBackendImpl
                layer.impl.is_c4_hybrid_kv = False
                if c4_mxfp8_override:
                    logger.info_once(
                        "[c4-hybrid] Per-layer MXFP8 override active (VLLM_ASCEND_C4_MXFP8_LAYERS=%s).",
                        os.environ.get("VLLM_ASCEND_C4_MXFP8_LAYERS", ""),
                    )
            # Changing __class__ does not invoke the new class's __init__, so
            # initialize the state the impl relies on here.
            layer.impl.enable_hamming_sparse = False
            layer.impl.c8_qk_rotation = rotation
            layer_qtype = self.quant_description.get(f"{self.prefix}.quant_type", "")
            kv_qtype = self.quant_description.get("kv_cache_type", "")
            is_native_mxfp4 = ("V_MXFP4" in layer_qtype) or ("MXFP4" in kv_qtype)
            layer.impl.is_native_mxfp4_vscale = False if c4_mxfp8_override else is_native_mxfp4
            layer.impl.enable_mxfp4_kv = (
                False
                if c4_mxfp8_override
                else bool(
                    layer.impl.is_c4_hybrid_kv
                    or is_native_mxfp4
                    or getattr(config, "enable_mxfp4_kv", False)
                    or envs.VLLM_ASCEND_MXFP4_KV
                )
            )
            layer.impl.enable_kv_center = bool(
                getattr(config, "enable_kv_center_swa", False)
                if is_swa
                else getattr(config, "enable_kv_center", False)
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
            if getattr(layer, "_c8_qk_hadamard_bf16", None) is None:
                layer.register_buffer("_c8_qk_hadamard_bf16", hadamard.to(torch.bfloat16), persistent=False)
            layer.impl.qk_hadamard_bf16 = layer._c8_qk_hadamard_bf16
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
            config = get_ascend_config()
            center_dir = getattr(config, "kv_center_dir", None) or envs.VLLM_ASCEND_C8_KV_CENTER_DIR
            center_root = Path(center_dir) if center_dir else Path(vllm_config.model_config.model) / "kv_center"
            path = center_root / f"{layer_idx}.pt"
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
        if impl is not None and not getattr(impl, "enable_mxfp4_kv", False):
            v_scale_override_path = os.environ.get("VLLM_ASCEND_C8_V_SCALE_PATH", "").strip()
            if v_scale_override_path and os.path.exists(v_scale_override_path):
                loaded_v = _load_c8_v_scale_override(self.prefix, v_scale_override_path)
                if loaded_v is not None:
                    _quant_weight_loader(layer.v_cache_scale, loaded_v.to(device=layer.v_cache_scale.device, dtype=layer.v_cache_scale.dtype))
                    logger.info_once(
                        "[c4-hybrid] Overriding C8 MXFP8 fa_v.scale from %s.",
                        v_scale_override_path,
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
        if impl is not None and getattr(impl, "enable_mxfp4_kv", False):
            if getattr(layer, "_c8_qk_hadamard", None) is not None:
                rot_bf16 = (
                    (layer._c8_qk_hadamard * 0.08838834764831845)
                    .to(device=raw.device, dtype=target_dtype)
                    .contiguous()
                )
            else:
                import scipy.linalg  # type: ignore
                h128 = torch.tensor(scipy.linalg.hadamard(128), dtype=torch.float32, device=raw.device) * 0.08838834764831845
                rot_bf16 = h128.to(dtype=target_dtype).contiguous()
            layer.register_buffer("_mxfp4_rot_bf16", rot_bf16, persistent=False)
            if getattr(layer, "_c8_k_center", None) is not None:
                layer.register_buffer(
                    "_mxfp4_k_smooth",
                    layer._c8_k_center.to(device=raw.device, dtype=target_dtype).reshape(-1).contiguous(),
                    persistent=False,
                )
            e8 = raw.to(torch.int32)
            e8 = torch.where(e8 == 0, torch.full_like(e8, 127), e8)
            if getattr(impl, "is_native_mxfp4_vscale", False):
                e4 = torch.clamp(e8, 0, 254)
            else:
                e4 = torch.clamp(e8 + 6, 0, 254)
            descale_fp4 = torch.exp2(e4.to(torch.float32) - 127.0)
            v_inv_fp4 = (1.0 / descale_fp4).reshape(layer.num_kv_heads, layer.head_size_v).to(target_dtype).contiguous()
            layer.register_buffer("_mxfp4_v_inv_scale", v_inv_fp4, persistent=False)
            if getattr(impl, "is_c4_hybrid_kv", False):
                # Dynamic 32-token V quantization along seq dim: never restore static per-channel V scale.
                impl.qfa_v_output_scale = None
                if hasattr(impl, "preallocate_tail_buffer"):
                    impl.preallocate_tail_buffer(device=raw.device)
            else:
                impl.qfa_v_output_scale = descale_fp4.reshape(layer.num_kv_heads, layer.head_size_v).contiguous()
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
