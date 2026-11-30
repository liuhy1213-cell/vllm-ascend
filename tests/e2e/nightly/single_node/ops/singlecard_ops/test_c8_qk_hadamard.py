# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Standalone NPU H128 + production C8 quantization/QFA/sink/graph regression.

Run this file directly on one free Ascend 950. No model, weights, distributed
groups, offset mode or BF16 attention fallback is used. Existing C8 fixtures
provide the real packet writer and installed native QFA wrapper.
"""

import runpy
import sys
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

if Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
    sys.path.pop(0)

import scipy.linalg
import torch
import torch_npu


class TestC8QKHadamardNPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.npu.set_device(0)
        cls.root = next(p for p in Path(__file__).resolve().parents if (p / "vllm_ascend").is_dir())
        swa = runpy.run_path(str(Path(__file__).with_name("test_c8_qfa_sliding.py")))
        cls.helpers, cls.native = swa["load_qfa_helpers"]()
        cls.hadamard_fp32 = torch.tensor(scipy.linalg.hadamard(128), dtype=torch.float32, device="npu")

        def rotate(x, *, output_dtype=None):
            out = (x.float() @ cls.hadamard_fp32) * 0.08838834764831845
            if output_dtype == torch.float32:
                return out
            return out.to(x.dtype)

        cls.rotate = staticmethod(rotate)
        cls.swa_fixture = swa["TestQfaSlidingNPU"]()
        cls.swa_fixture.helpers, cls.swa_fixture.native = cls.helpers, cls.native
        definitions = runpy.run_path(str(cls.root / "tests/ut/attention/test_c8_qk_hadamard.py"))
        cls.h128 = torch.tensor(definitions["dense_hadamard"](), dtype=torch.float64)
        print("H128_NPU", torch.npu.get_device_name(0), torch.__version__, torch_npu.__version__, flush=True)

    def test_fht_strides_dtype_and_independent_dense_reference(self):
        torch.manual_seed(20261121)
        fixtures = [
            torch.eye(128, dtype=torch.bfloat16, device="npu"),
            torch.randn(14, 6, 256, dtype=torch.bfloat16, device="npu")[::2, :, ::2],
            torch.randn(129, 2, 128, dtype=torch.bfloat16, device="npu"),
            torch.zeros(0, 6, 128, dtype=torch.bfloat16, device="npu"),
        ]
        for source in fixtures:
            before = source.cpu().clone()
            expected = before.double() @ self.h128
            fp32 = self.rotate(source, output_dtype=torch.float32)
            bf16 = self.rotate(source)
            torch.npu.synchronize()
            self.assertEqual(fp32.dtype, torch.float32)
            self.assertEqual(bf16.dtype, torch.bfloat16)
            torch.testing.assert_close(source.cpu(), before, rtol=0, atol=0)
            torch.testing.assert_close(fp32.cpu().double(), expected, rtol=2e-6, atol=2e-6)
            # One final BF16 rounding; near a tie the FP32 butterfly can differ
            # from the FP64 oracle by one BF16 ULP.
            torch.testing.assert_close(bf16.cpu().float(), expected.bfloat16().float(), rtol=0.008, atol=2e-5)
            print("FHT_PASS", tuple(source.shape), tuple(source.stride()), flush=True)

    def test_full_swa_mx_hadamard_cache_lse_sink_and_graph(self):
        backend = self.helpers.AscendC8MXFPAttentionBackendImpl
        p_scale = torch.tensor([448.0], dtype=torch.float32, device="npu")
        for window, scale_alg, q_len in product((None, 300), (0, 1), (1, 6, 129)):
            with self.subTest(window=window, scale_alg=scale_alg, q_len=q_len):
                full_mx = window is None
                selected_p_scale = p_scale
                with (
                    patch.object(backend, "mx_scale_alg", scale_alg),
                    patch.object(backend, "full_mx_recipe", full_mx),
                    patch.object(backend, "c8_qk_rotation", "hadamard"),
                    patch.object(backend, "qk_hadamard", self.hadamard_fp32),
                    patch.object(backend, "qfa_p_scale", selected_p_scale),
                    patch.object(backend, "qfa_v_output_scale", torch.ones(2, 128, device="npu"), create=True),
                ):
                    case = self.swa_fixture.make_case(q_len, window, kv_len=529)
                # Keep the selected recipe on this instance after fixture setup.
                case.impl.mx_scale_alg = scale_alg
                case.impl.full_mx_recipe = full_mx
                case.impl.c8_qk_rotation = "hadamard"
                case.impl.qk_hadamard = self.hadamard_fp32
                case.impl.qfa_p_scale = selected_p_scale
                case.impl.qfa_v_output_scale = case.scales.reshape(2, 128)
                case.cache[3].fill_(127)
                case.layer.sink_key = (torch.randn(2, 128, device="npu") / 8).bfloat16()
                case.layer._c8_rotated_sink_key = self.rotate(case.layer.sink_key, output_dtype=torch.float32)
                qrot, krot = self.rotate(case.query), self.rotate(case.key)

                def cpu_quant(source, scale_alg=scale_alg):
                    data = source.cpu().float().reshape(*source.shape[:-1], 4, 32)
                    amax = data.abs().amax(-1)
                    exponent = (
                        torch.ceil(torch.log2(amax / 448.0)) if scale_alg == 1 else torch.floor(torch.log2(amax)) - 8
                    )
                    scales = torch.exp2(exponent)
                    payload = (data / scales[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).reshape(source.shape)
                    return (
                        payload,
                        (exponent + 127).to(torch.uint8),
                        (payload.float() * scales.repeat_interleave(32, -1)),
                    )

                q8, qs, qhat = cpu_quant(qrot)
                k8, ks, khat = cpu_quant(krot)
                cached = case.cache[0].view(torch.uint8).cpu()
                cached_scales = case.cache[2].cpu()
                table = case.metadata.block_tables[0].cpu().tolist()
                for token in range(case.kv_len):
                    page, offset = table[token // 512], token % 512
                    torch.testing.assert_close(
                        cached[page, :, :, offset, :].reshape(2, 128), k8[token].view(torch.uint8), rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        cached_scales[page, :, offset // 16, :, offset % 16, :].flatten(-2), ks[token], rtol=0, atol=0
                    )

                captured = []
                native = self.native.quant_flash_attn

                def observe(*args, _native=native, _captured=captured, **kwargs):
                    result = _native(*args, **kwargs)
                    _captured.append((args, kwargs, result))
                    return result

                with patch.object(sys.modules["cann_ops_transformer.ops"], "quant_flash_attn", observe):
                    self.swa_fixture.run_case(case)
                torch.npu.synchronize()
                args, kwargs, result = captured[-1]
                torch.testing.assert_close(args[0].cpu().view(torch.uint8), q8.view(torch.uint8), rtol=0, atol=0)
                self.assertEqual(args[6], 1)
                self.assertEqual(kwargs["p_scale"].cpu().tolist(), [448.0])
                if not full_mx:
                    self.assertEqual(kwargs["win_left"], window - 1)
                self.assertEqual(kwargs["layout_q_descale"], "TND" if q_len == 129 else "N2TGD")
                scores = torch.einsum("thd,shd->hts", qhat, khat.repeat_interleave(3, 1)) * case.impl.scale
                right = torch.arange(q_len)[:, None] + case.kv_len - q_len
                positions = torch.arange(case.kv_len)[None]
                mask = positions > right
                if window is not None:
                    mask |= positions <= right - window
                scores.masked_fill_(mask[None], float("-inf"))
                expected_lse = scores.logsumexp(-1)
                torch.testing.assert_close(result[1].cpu().reshape(6, q_len), expected_lse, rtol=1e-5, atol=1e-5)
                sink = case.layer._c8_rotated_sink_key.cpu().repeat_interleave(3, 0)
                sink_q = qrot.cpu().float()
                logits = (sink_q * sink[None]).sum(-1) * case.impl.scale
                restored = result[0].cpu().float().reshape(q_len, 6, 128)
                restored *= case.scales.cpu().reshape(2, 128).repeat_interleave(3, 0)[None]
                expected = (restored * torch.sigmoid(expected_lse.t() - logits)[..., None]).bfloat16()
                torch.testing.assert_close(case.output.cpu(), expected, rtol=0.008, atol=0.002)
                v8 = torch_npu.npu_quantize(
                    case.value.flatten(1),
                    case.layer.v_cache_scale_float_reciprocal,
                    None,
                    torch.float8_e4m3fn,
                    -1,
                    False,
                )
                vhat = v8.cpu().float().reshape_as(case.value) * case.scales.cpu().reshape(1, 2, 128)
                ideal = torch.einsum("hts,shd->thd", scores.softmax(-1), vhat.repeat_interleave(3, 1))
                ideal *= torch.sigmoid(expected_lse.t() - logits)[..., None]
                rtol, atol = (0.04, 0.005) if full_mx else (0.008, 0.002)
                torch.testing.assert_close(case.output.cpu().float(), ideal, rtol=rtol, atol=atol)

                if q_len == 6:
                    for _ in range(3):
                        self.swa_fixture.run_case(case)
                    torch.npu.synchronize()
                    # A real runner starts capture with a fresh step cache;
                    # the length transforms must be recorded in the graph.
                    case.metadata.qfa_shared_metadata_cache = {}
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph):
                        self.swa_fixture.run_case(case)
                    case.query.mul_(4)
                    case.metadata.seq_lens_gpu.fill_(521)
                    graph.replay()
                    torch.npu.synchronize()
                    actual = case.output.clone()
                    case.metadata.qfa_shared_metadata_cache = {}
                    self.swa_fixture.run_case(case)
                    torch.testing.assert_close(actual, case.output, rtol=0, atol=0)
                print("MX_H128_PASS", "FULL" if full_mx else "SWA", scale_alg, q_len, flush=True)


if __name__ == "__main__":
    unittest.main()
