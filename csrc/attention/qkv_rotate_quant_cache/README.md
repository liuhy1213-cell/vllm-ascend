# QKV Rotate Quant Cache

## 功能说明

在 Ascend 950 上融合执行 BF16 旋转、MX 量化和分页 KV 缓存写入。算子返回量化后的 Q 和 Q scale，并按 `slots` 原地写入 K、V 和 K scale，默认还写入分页 V scale。

本算子迁移自 vllm-ascend PR #25848，并做了两点泛化：

- **head 维度** `dim` 支持 `128` 和 `256`（原实现只有 `256`）。
- **KV cache 元素格式** `kv_mode` 支持 `C4` 和 `C8`（原实现只有 `C4`）。两者共用每 32 个通道一个 E8M0 scale，以及相同的分页缓存布局。

| `kv_mode` | 数值格式 | 每元素字节 | Q/K 动态量化 | `dst_type_max` |
| --- | --- | --- | --- | --- |
| `C4` | MXFP4 E2M1，`float4_e2m1fn_x2` | 0.5（两值一字节） | CANN `scale_alg=2`，`dst_type_max=7.25` | `7.25` |
| `C8` | MXFP8 E4M3，`float8_e4m3fn` | 1 | CANN `scale_alg=1`（E4M3 不接受 `scale_alg=2`），默认 `dst_type_max=448` | `448` |

- Q 和 K 共用 `qk_rotation_t`，旋转后沿每个头的通道维度每 32 个元素动态量化一次。scale 取 `ceil(log2(amax / dst_type_max))`，与 CANN `DynamicMxQuant` 一致（C4 对应 `scale_alg=2`，C8 对应 `scale_alg=1`，两者是同一公式在不同 dst 类型下的取值）；`amax` 极小时 scale 饱和到 `2^-127`，Inf/NaN 得到 E8M0 `0xff` 和全零码字。
- V 使用独立的 `v_rotation_t`。传入 `None` 时只跳过 V 旋转。V 始终按 KV 头和通道使用静态 scale 的倒数 `reciprocal` 量化。
- 旋转矩阵均以转置形式传入。对于矩阵 `R`，传入 `R.T`，算子按行计算 `x @ R`。

## 参数说明

`T` 为 token 数，`Hq`、`Hkv` 为本卡的 Q/KV head 数，`G = Hq / Hkv`，`P` 为缓存页数，`B` 为每页 token 数，`W` 为每个 token 每个 KV head 在 K/V 缓存中占用的字节数（`C4` 为 `dim / 2`，`C8` 为 `dim`）。

| 参数 | 方向 | 类型 | 形状或取值 |
| --- | --- | --- | --- |
| `q` | 输入 | BF16 | `[T, Hq, dim]`，`dim` 为 `128` 或 `256` |
| `k`、`v` | 输入 | BF16 | `[T, Hkv, dim]` |
| `qk_rotation_t` | 输入 | BF16 | 连续 `[dim, dim]` |
| `reciprocal` | 输入 | BF16 | 连续 `Hkv * dim` 个元素，按 `[Hkv, dim]` 存储 V scale 的倒数 |
| `v_scales` | 写出时必传 | `uint8` | 连续 `Hkv * dim` 个 E8M0 元素，按 `[Hkv, dim]` 存储 |
| `slots` | 输入 | `int32` 或 `int64` | 连续 `[T]`，每项为 `页号 * B + 页内位置` |
| `k_cache`、`v_cache` | 原地输出 | `uint8` | 分页数据，形状随 `kv_layout` 变化 |
| `k_scale_cache` | 原地输出 | `uint8` | 分页 K scale |
| `v_scale_cache` | 写出时必传的原地输出 | `uint8` | 分页 V scale |
| `n2tgd` | 属性 | `bool` | `True` 时按 KV head 分组返回 Q scale |
| `kv_layout` | 可选属性 | `str` | `PA_NZ`、`PA_BBND` 或 `PA_BNBD`，默认 `PA_NZ` |
| `v_rotation_t` | 关键字输入 | BF16 | 连续 `[dim, dim]`，默认为 `None` |
| `write_v_scale` | 关键字属性 | `bool` | 默认 `True`。设为 `False` 时忽略 `v_scales` 和 `v_scale_cache`，两者均可传 `None` |
| `kv_mode` | 关键字属性 | `str` | `C4` 或 `C8`，默认 `C4` |
| `q_packed` | 返回 | `uint8` | `C4` 为 `[T, Hq, dim / 2]`，`C8` 为 `[T, Hq, dim]` |
| `q_scales` | 返回 | `uint8` | `n2tgd=False` 为 `[T, Hq, dim / 64, 2]`，`True` 为 `[Hkv, T, G, dim / 64, 2]` |

| `kv_layout` | `k_cache`、`v_cache` | `k_scale_cache` | `v_scale_cache` |
| --- | --- | --- | --- |
| `PA_NZ` | `[P, Hkv, W / 32, B, 32]` | `[P, Hkv, B/16, dim/64, 16, 2]` | `[P, Hkv, dim/16, B/64, 16, 2]` |
| `PA_BBND` | `[P, B, Hkv, W]` | `[P, B, Hkv, dim/64, 2]` | `[P, B/64, Hkv, dim, 2]` |
| `PA_BNBD` | `[P, Hkv, B, W]` | `[P, Hkv, B, dim/64, 2]` | `[P, Hkv, B/64, dim, 2]` |

以 `C4`、`dim=256` 为例，`W=128`，各视图与 PR #25848 完全一致；`C8`、`dim=256`、`PA_NZ` 的四个视图与 `vllm_ascend/attention/attention_c8_mxfp.py` 中 C8-MXFP 后端的 `mxfp_paged_cache_views` 逐字节一致。

### 参数约束

- 张量位于同一 NPU，`1 <= Hkv <= 64`，`Hq` 是 `Hkv` 的正整数倍，`T * Hq` 不超过 `uint32` 范围。Q/K/V 的非连续输入由适配层转为连续。
- `P >= 1`，`B` 支持 `128`、`256`、`512`、`1024`。各缓存视图页内连续，页步长相同且至少为 `B * Hkv * W` 字节。缓存首地址、页步长和使用的 `v_scales` 首地址均按 32 字节对齐。各视图可以共享存储，但各页的有效数据区不能重叠。
- 每次调用中，有效的 `slots` 必须互不重复。小于 0 或大于等于 `P * B` 的项跳过 KV 写入，对应 Q 仍会计算。
- `T=0` 时，PyTorch 适配层返回空的 `q_packed` 和 `q_scales`，不启动内核。直接调用 ACLNN 时要求 `T > 0`。
- `write_v_scale=True` 时，`v_scales` 和 `reciprocal` 应来自同一份 V 校准结果。分页 V scale 每 64 个 token 一组，只写入有效 slot 所在的组。
- `reciprocal` 由 E8M0 scale 字节 `s` 换算得到：`reciprocal = 2^(127 - s)`，恒为 2 的幂，因此 V 的静态量化只有最后一次转换舍入。

## 调用示例

在已安装 Ascend 950 自定义算子包和配套 PyTorch 扩展的环境中，从仓库根目录运行。

```python
import torch
import torch_npu

from vllm_ascend.attention.qkv_rotate_quant_cache import (
    packet_section_sizes,
    paged_cache_views,
    qkv_rotate_quant_cache,
)
from vllm_ascend.utils import enable_custom_op

assert enable_custom_op()
for kv_mode, dim in (("C4", 256), ("C8", 128)):
    tokens, q_heads, kv_heads, page_tokens = 64, 16, 2, 128
    q, k, v = [
        torch.randn((tokens, heads, dim), dtype=torch.bfloat16, device="npu")
        for heads in (q_heads, kv_heads, kv_heads)
    ]
    matrix, _ = torch.linalg.qr(torch.randn(dim, dim))
    qk_rotation_t = matrix.T.contiguous().to(device="npu", dtype=torch.bfloat16)
    v_rotation_t = matrix.roll(1, dims=1).T.contiguous().to(device="npu", dtype=torch.bfloat16)
    # 示例使用单位 V scale。模型推理使用权重中加载的校准值。
    reciprocal = torch.ones((kv_heads, dim), dtype=torch.bfloat16, device="npu")
    v_scales = torch.full((kv_heads, dim), 127, dtype=torch.uint8, device="npu")
    slots = torch.arange(tokens, dtype=torch.int64, device="npu")
    page_bytes = sum(packet_section_sizes(kv_heads, page_tokens, dim, dim, kv_mode))
    raw = torch.zeros(page_bytes, dtype=torch.int8, device="npu")
    cache = paged_cache_views(raw, 1, kv_heads, dim, dim, page_tokens, kv_mode=kv_mode)
    # q_packed: float4_e2m1fn_x2 [T, Hq, dim/2] 或 float8_e4m3fn [T, Hq, dim]；q_scales: E8M0。
    q_packed, q_scales = qkv_rotate_quant_cache(
        q, k, v, qk_rotation_t, reciprocal, v_scales, slots, *cache, False, "PA_NZ",
        v_rotation_t=v_rotation_t, kv_mode=kv_mode,
    )
```

下游直接读取静态 V scale 时，Prepare 只需要前三个缓存视图：

```python
q_packed, q_scales = qkv_rotate_quant_cache(
    q, k, v, qk_rotation_t, reciprocal, None, slots, *cache[:3], None, False, "PA_NZ",
    v_rotation_t=v_rotation_t, write_v_scale=False, kv_mode="C8",
)
```

## 构建

算子位于 `csrc/attention/qkv_rotate_quant_cache`，由 `csrc/attention/CMakeLists.txt` 自动纳入，`csrc/build_aclnn.sh` 已将其加入 `ascend950` 的 `CUSTOM_OPS_ARRAY`，`pip install` 时随 PyTorch 扩展一起构建。`csrc/torch_binding.cpp` 注册 `torch.ops._C_ascend.qkv_rotate_quant_cache`，`csrc/torch_binding_meta.cpp` 提供符号化追踪与 aclgraph 捕获所需的 Meta 实现。

只编译本算子并安装自定义算子包，再编译 PyTorch 扩展：

```bash
cd csrc && bash build.sh --pkg --soc=ascend950dt_9582 --ops=qkv_rotate_quant_cache -j16 && cd ..
COMPILE_CUSTOM_KERNELS=1 pip install -e . --no-build-isolation
```

内核按 `TILE_SIZE × CACHE_MODE × WRITE_V_SCALE × HEAD_DIM × KV_MODE` 实例化，共 `3 × 3 × 2 × 2 × 2 = 72` 份模板。

## 精度验证

算子已在 Ascend 950（A5，镜像 `quay.io/ascend/vllm-ascend:v0.30.0-a5-openeuler`）上完成验证：布局单测 76 passed；[端到端用例](../../../tests/e2e/nightly/single_node/ops/singlecard_ops/test_ascendc_qkv_rotate_quant_cache.py) **80 passed、0 failed**，覆盖两种 KV 格式、两种 head 维度、三种缓存布局、开启和关闭 V scale 写入、Inf/NaN、scale 下溢边界以及 ACL graph 回放，并与 CANN `npu_dynamic_mx_quant` 交叉对比（C4 用 `scale_alg=2`，C8 用 `scale_alg=1`）。
[布局单测](../../../tests/ut/ops/test_qkv_rotate_quant_cache_layout.py) 不依赖 NPU，校验 Python 侧分页视图与 PR #25848（C4）及现有 C8-MXFP 后端（C8）逐字节一致。真机调试过程与 arch35 寄存器 API 的注意事项见[设计文档](../../../docs/source/developer_guide/Design_Documents/qkv_rotate_quant_cache.md)。

```bash
# 任意环境
python3 -B -m pytest -q tests/ut/ops/test_qkv_rotate_quant_cache_layout.py
# Ascend 950
python3 -B -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_ascendc_qkv_rotate_quant_cache.py
```
