# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU-only algebra and production routing contracts; no Torch/NPU required."""

import ast
import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import MagicMock, patch


def dense_hadamard():
    """Independent parity definition, not the production butterfly algorithm."""
    return [[(-1.0 if bin(i & j).count("1") % 2 else 1.0) / math.sqrt(128) for j in range(128)] for i in range(128)]


def load_method(relative_file, class_name, method_name, namespace=None, *, first_if_only=False):
    root = next(p for p in Path(__file__).resolve().parents if (p / "vllm_ascend").is_dir())
    path = root / relative_file
    cls = next(
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    if first_if_only:
        method.body = [method.body[0]]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, method], type_ignores=[]))
    scope = {} if namespace is None else dict(namespace)
    exec(compile(module, str(path), "exec"), scope)
    return scope[method_name]


class ShapeTensor:
    def __init__(self, shape, *, matmul_hook=None, dtype="bf16"):
        self.shape = shape
        self.dtype = dtype
        self.slices = []
        self._matmul_hook = matmul_hook

    def reshape(self, *shape):
        self.shape = shape
        return self

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return ShapeTensor(shape, matmul_hook=self._matmul_hook, dtype=self.dtype)

    def float(self):
        return ShapeTensor(self.shape, matmul_hook=self._matmul_hook, dtype="fp32")

    def __mul__(self, scalar):
        return self

    def __sub__(self, other):
        if self._matmul_hook is not None:
            return self._matmul_hook(self, other)
        return ShapeTensor(self.shape, dtype=self.dtype)

    def to(self, dtype):
        self.dtype = dtype
        return self

    def __getitem__(self, item):
        self.slices.append(item)
        if isinstance(item, slice) and item.start is None and item.step is None and item.stop is not None:
            return ShapeTensor(
                (min(self.shape[0], item.stop), *self.shape[1:]), matmul_hook=self._matmul_hook, dtype=self.dtype
            )
        return self

    def __matmul__(self, other):
        if self._matmul_hook is not None:
            return self._matmul_hook(self, other)
        return ShapeTensor(self.shape, dtype=self.dtype)


class TestC8QKHadamard(unittest.TestCase):
    @unittest.skipIf(sys.version_info < (3, 10), "Production config_utils requires Python 3.10+")
    def test_existing_pydantic_entry_rejects_invalid_rotation(self):
        root = next(p for p in Path(__file__).resolve().parents if (p / "vllm_ascend").is_dir())
        spec = importlib.util.spec_from_file_location("hadamard_config_utils", root / "vllm_ascend/config_utils.py")
        config_utils = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_utils)
        tree = ast.parse((root / "vllm_ascend/ascend_config.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendConfig")
        field = next(n for n in cls.body if isinstance(n, ast.AnnAssign) and n.target.id == "c8_qk_rotation")
        probe = ast.ClassDef(
            name="RotationConfig",
            bases=[],
            keywords=[],
            body=[field],
            decorator_list=[ast.Name(id="config", ctx=ast.Load())],
        )
        module = ast.fix_missing_locations(ast.Module(body=[probe], type_ignores=[]))
        scope = {"config": config_utils.config, "Literal": Literal, "__name__": __name__}
        exec(compile(module, "actual_rotation_field", "exec"), scope)
        constructor = scope[probe.name]
        self.assertEqual(constructor().c8_qk_rotation, "none")
        self.assertEqual(constructor(c8_qk_rotation="hadamard").c8_qk_rotation, "hadamard")
        with self.assertRaises(ValueError):
            constructor(c8_qk_rotation="foo")

    def test_orthogonal_basis_and_sink_gqa_scores(self):
        h = dense_hadamard()
        for i in range(128):
            for j in range(128):
                self.assertAlmostEqual(sum(a * b for a, b in zip(h[i], h[j])), float(i == j), places=12)

        def rotate(x):
            return [sum(a * b for a, b in zip(row, x)) for row in h]

        keys = [[math.sin((d + 3 * head) / 9) for d in range(128)] for head in range(2)]
        for head in range(6):
            query = [math.cos((d + head) / 11) for d in range(128)]
            sink = keys[head // 3]
            qr, sr = rotate(query), rotate(sink)
            self.assertAlmostEqual(
                sum(a * b for a, b in zip(query, sink)), sum(a * b for a, b in zip(qr, sr)), places=11
            )
            for a, b in zip(rotate(qr), query):
                self.assertAlmostEqual(a, b, places=12)

    def test_configuration_is_opt_in_and_requires_mxfp8_bf16(self):
        root = next(p for p in Path(__file__).resolve().parents if (p / "vllm_ascend").is_dir())
        tree = ast.parse((root / "vllm_ascend/ascend_config.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendConfig")
        field = next(n for n in cls.body if isinstance(n, ast.AnnAssign) and n.target.id == "c8_qk_rotation")
        self.assertEqual(ast.literal_eval(field.value), "none")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "derive_and_validate")
        # Execute the actual entry validation, without unrelated vLLM setup.
        method.body = method.body[:2]
        module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
        method.returns = None
        for arg in method.args.args:
            arg.annotation = None
        scope = {}
        exec(compile(module, "rotation_config", "exec"), scope)
        vc = SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype="mxfp8"), model_config=SimpleNamespace(dtype="bf16")
        )
        cfg = SimpleNamespace(c8_qk_rotation="hadamard")
        with patch.dict(sys.modules, {"torch": SimpleNamespace(bfloat16="bf16")}):
            scope[method.name](cfg, vc)
            vc.cache_config.cache_dtype = "auto"
            with self.assertRaisesRegex(ValueError, "requires C8 mxfp8"):
                scope[method.name](cfg, vc)
            vc.cache_config.cache_dtype = "mxfp8"
            vc.model_config.dtype = "fp16"
            with self.assertRaisesRegex(ValueError, "requires C8 mxfp8 and bfloat16"):
                scope[method.name](cfg, vc)
            cfg.c8_qk_rotation = "none"
            scope[method.name](cfg, vc)

    def test_forward_rotates_owner_qk_once_preserves_v_and_default(self):
        mx_quant = MagicMock(side_effect=lambda x, **kwargs: (x, object()))
        v_quant = MagicMock(side_effect=lambda x, *args: x)
        forward = load_method(
            "vllm_ascend/attention/attention_c8_mxfp.py",
            "AscendC8MXFPAttentionBackendImpl",
            "forward",
            {
                "os": SimpleNamespace(environ={}),
                "record_attention_compute_start": lambda: None,
                "torch": SimpleNamespace(float8_e4m3fn="fp8"),
                "torch_npu": SimpleNamespace(npu_dynamic_mx_quant=mx_quant, npu_quantize=v_quant),
            },
        )
        for mode, sharing, expected_calls in (("none", None, 0), ("hadamard", None, 2), ("hadamard", "owner", 1)):
            with self.subTest(mode=mode, sharing=sharing):
                mx_quant.reset_mock()
                v_quant.reset_mock()
                q_rot, k_rot, output = ShapeTensor((7, 6, 128)), ShapeTensor((7, 2, 128)), object()
                rotation = MagicMock(side_effect=(q_rot, k_rot))
                query = ShapeTensor((10, 768), matmul_hook=rotation)
                key = ShapeTensor((10, 256), matmul_hook=rotation)
                value = ShapeTensor((10, 2, 128))
                hadamard = object()
                layer = SimpleNamespace(v_cache_scale_float_reciprocal=object())
                attn_metadata = SimpleNamespace(num_actual_tokens=7)
                downstream = MagicMock(return_value=output)
                cache_update = MagicMock()
                impl = SimpleNamespace(
                    c8_qk_rotation=mode,
                    enable_c8_kv_center=False,
                    qk_hadamard=hadamard,
                    mx_scale_alg=1,
                    num_heads=6,
                    num_kv_heads=2,
                    head_size=128,
                    kv_sharing_target_layer_name=sharing,
                    vllm_config=SimpleNamespace(kv_transfer_config=None),
                    _qfa_sink_key=lambda _layer: None,
                    reshape_and_cache=cache_update,
                    _forward_mxfp8_attention=downstream,
                )
                result = forward(impl, layer, query, key, value, (1, 2, 3, 4), attn_metadata, output)
                self.assertIs(result, output)
                self.assertEqual(rotation.call_count, expected_calls)
                if mode == "hadamard":
                    self.assertEqual(query.slices, [slice(None, 7)])
                    self.assertEqual(rotation.call_args_list[0].args[0].shape, (7, 6, 128))
                    self.assertIs(rotation.call_args_list[0].args[1], hadamard)
                    self.assertEqual(q_rot.slices, [slice(None, 7)])
                else:
                    self.assertEqual(query.slices, [slice(None, 7)])
                if expected_calls == 2:
                    self.assertEqual(key.slices, [slice(None, 7)])
                    self.assertEqual(rotation.call_args_list[1].args[0].shape, (7, 2, 128))
                    self.assertIs(rotation.call_args_list[1].args[1], hadamard)
                    self.assertEqual(k_rot.slices, [slice(None, 7)])
                self.assertEqual(mx_quant.call_count, 1 if sharing else 2)
                self.assertEqual(v_quant.call_count, 0 if sharing else 1)
                self.assertEqual(cache_update.call_count, 0 if sharing else 1)
                if not sharing:
                    self.assertEqual(value.slices, [])

    def test_sink_uses_fp32_derived_buffer_without_mutating_parameter(self):
        class FakeTensor:
            def __init__(self, data, dtype, device):
                self.data = data
                self.dtype = dtype
                self.device = device

            def __mul__(self, scalar):
                return FakeTensor([[v * scalar for v in row] for row in self.data], self.dtype, self.device)

            def to(self, dtype):
                return FakeTensor(self.data, dtype, self.device)

            def float(self):
                return FakeTensor(self.data, "fp32", self.device)

            def __matmul__(self, other):
                result = [
                    [sum(a * other.data[k][j] for k, a in enumerate(row)) for j in range(len(other.data[0]))]
                    for row in self.data
                ]
                return FakeTensor(result, self.dtype, self.device)

        def sylvester(n):
            h = [[1.0]]
            while len(h) < n:
                h = [r + r for r in h] + [r + [-v for v in r] for r in h]
            return h

        original = FakeTensor([[math.sin((d + 3 * h) / 9) for d in range(128)] for h in range(2)], "bf16", "npu:0")
        layer = SimpleNamespace(sink_key=original, impl=SimpleNamespace(c8_qk_rotation="hadamard"))
        layer.register_buffer = MagicMock(side_effect=lambda name, tensor, **kwargs: setattr(layer, name, tensor))
        fake_torch = SimpleNamespace(
            float32="fp32",
            bfloat16="bf16",
            tensor=lambda data, dtype=None, device=None: FakeTensor(data, dtype, device),
        )
        process = load_method(
            "vllm_ascend/quantization/methods/kv_cache/mxfp_c8.py",
            "AscendC8MXFPKVCacheAttentionMethod",
            "process_weights_after_loading",
            {"torch": fake_torch},
            first_if_only=True,
        )
        fake_scipy = SimpleNamespace(linalg=SimpleNamespace(hadamard=sylvester))
        with patch.dict(sys.modules, {"scipy": fake_scipy, "scipy.linalg": fake_scipy.linalg}):
            process(object(), layer)
            first_hadamard = layer._c8_qk_hadamard
            process(object(), layer)
        self.assertIs(layer._c8_qk_hadamard, first_hadamard)
        self.assertIs(layer.impl.qk_hadamard, first_hadamard)
        self.assertEqual(layer._c8_qk_hadamard.dtype, "fp32")
        self.assertEqual(layer._c8_qk_hadamard.device, "npu:0")
        self.assertEqual(layer._c8_rotated_sink_key.dtype, "fp32")
        self.assertIs(layer.sink_key, original)
        expected_h = dense_hadamard()
        raw_h = sylvester(128)
        for i in range(128):
            for j in range(128):
                self.assertAlmostEqual(layer._c8_qk_hadamard.data[i][j], raw_h[i][j], places=12)
        for h in range(2):
            for j in range(128):
                expected_val = sum(original.data[h][k] * expected_h[k][j] for k in range(128))
                self.assertAlmostEqual(layer._c8_rotated_sink_key.data[h][j], expected_val, places=11)
        layer.register_buffer.assert_any_call("_c8_qk_hadamard", first_hadamard, persistent=False)
        layer.register_buffer.assert_any_call("_c8_rotated_sink_key", layer._c8_rotated_sink_key, persistent=False)
        select = load_method(
            "vllm_ascend/attention/attention_c8_mxfp.py", "AscendC8MXFPAttentionBackendImpl", "_qfa_sink_key"
        )
        self.assertIs(select(SimpleNamespace(c8_qk_rotation="none", enable_c8_kv_center=False), layer), original)
        self.assertIs(
            select(SimpleNamespace(c8_qk_rotation="hadamard", enable_c8_kv_center=False), layer),
            layer._c8_rotated_sink_key,
        )
        centered = object()
        layer._c8_centered_sink_key = centered
        self.assertIs(select(SimpleNamespace(c8_qk_rotation="none", enable_c8_kv_center=True), layer), centered)

    def test_kv_center_centers_owner_key_and_requires_mxfp8(self):
        root = next(p for p in Path(__file__).resolve().parents if (p / "vllm_ascend").is_dir())
        tree = ast.parse((root / "vllm_ascend/ascend_config.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendConfig")
        field = next(n for n in cls.body if isinstance(n, ast.AnnAssign) and n.target.id == "enable_c8_kv_center")
        self.assertIs(ast.literal_eval(field.value), False)

        mx_quant = MagicMock(side_effect=lambda x, **kwargs: (x, object()))
        v_quant = MagicMock(side_effect=lambda x, *args: x)
        forward = load_method(
            "vllm_ascend/attention/attention_c8_mxfp.py",
            "AscendC8MXFPAttentionBackendImpl",
            "forward",
            {
                "os": SimpleNamespace(environ={}),
                "record_attention_compute_start": lambda: None,
                "torch": SimpleNamespace(float8_e4m3fn="fp8"),
                "torch_npu": SimpleNamespace(npu_dynamic_mx_quant=mx_quant, npu_quantize=v_quant),
            },
        )
        for sharing, expected_sub in ((None, 1), ("owner", 0)):
            with self.subTest(sharing=sharing):
                k_centered, output = ShapeTensor((7, 2, 128)), object()
                sub_hook = MagicMock(return_value=k_centered)
                query = ShapeTensor((10, 768))
                key = ShapeTensor((10, 256), matmul_hook=sub_hook)
                value = ShapeTensor((10, 2, 128))
                k_center = object()
                layer = SimpleNamespace(v_cache_scale_float_reciprocal=object(), _c8_k_center=k_center)
                impl = SimpleNamespace(
                    c8_qk_rotation="none",
                    enable_c8_kv_center=True,
                    qk_hadamard=None,
                    mx_scale_alg=0,
                    num_heads=6,
                    num_kv_heads=2,
                    head_size=128,
                    kv_sharing_target_layer_name=sharing,
                    vllm_config=SimpleNamespace(kv_transfer_config=None),
                    _qfa_sink_key=lambda _layer: None,
                    reshape_and_cache=MagicMock(),
                    _forward_mxfp8_attention=MagicMock(return_value=output),
                )
                result = forward(
                    impl, layer, query, key, value, (1, 2, 3, 4), SimpleNamespace(num_actual_tokens=7), output
                )
                self.assertIs(result, output)
                self.assertEqual(sub_hook.call_count, expected_sub)
                if expected_sub:
                    self.assertEqual(sub_hook.call_args.args[0].shape, (7, 2, 128))
                    self.assertIs(sub_hook.call_args.args[1], k_center)


if __name__ == "__main__":
    unittest.main()
