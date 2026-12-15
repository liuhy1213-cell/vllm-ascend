# IQuest-Q1 · 双机 1P1D + EPLB 拉起脚本

在两台 8×Ascend 950DT 上拉起 **1P1D（PD 分离）** 服务，并开启 **MRv2 异步 EPLB**
（专家并行负载均衡，STAIR 策略），用于验证 EPLB 在 IQuest-Q1 上的采集与重排行为。

```text
client ──► proxy:1234 (P0) ──► prefill:17100 (P0, kv_producer 28010)
                                  │ Mooncake KV 传输
                                  ▼
                            decode:17100 (D0, kv_consumer 29010) + MTP depth5
池化: mooncake_master:50090 (P0)
```

## 前置条件

| 项 | 值 |
|---|---|
| 引擎代码 | 本仓库（`CODE_PATH` 默认指向仓库根目录，追加到 `PYTHONPATH`） |
| 镜像 | `quay.io/ascend/vllm-ascend:v0.30.0-a5-openeuler` |
| 主模型 | `/mnt/sfs_turbo/models/IQuest-Q1-W8A8C8-SWA-vscale-fit-v1` |
| MTP 草稿 | `/mnt/sfs_turbo/models/IQuest-Q1/mtp` |
| 自定义算子 | `cann-ops-transformer-iquestn2tgdpmax_linux-aarch64.run`（vendor `iquestn2tgdpmax_transformer`） |
| 权重 | W8A8 MXFP8，KV C8（`--kv-cache-dtype mxfp8`） |

> **算子包必须用 `iquestn2tgdpmax` 版本**：旧 `iquest_transformer` vendor 的
> `QuantFlashAttn` 不支持滑窗（`mask_mode=4` 报 `EZ0026`），SWA 层会在图捕获阶段直接失败。

## 目录结构

```text
eplb-2m-1p1d-20261214/
├── env.sh                     # 唯一事实源：IP / 端口 / 模型 / EPLB 参数
├── docker_start.sh            # 创建引擎容器（含 --ulimit memlock=-1）
├── install_ops.sh             # 容器内安装自定义算子
├── prefill/
│   ├── p0.sh                  # P 侧入口（导出 LOCAL_IP 后起模板）
│   └── run_p_template.sh      # prefill 引擎模板（TP8·EP8, kv_producer）
├── decode/
│   ├── d0.sh                  # D 侧入口
│   ├── launch_online_dp.py    # DP 启动器（dp_size=1 时单进程）
│   └── run_dp_template.sh     # decode 引擎模板（TP8, kv_consumer, MTP）
├── mooncake/
│   ├── mooncake.json          # 池配置（master 地址由 env.sh 自动同步）
│   └── run_master.sh          # mooncake master（跑在 P0）
├── rs/
│   ├── start.sh               # 代理层入口（kind=proxy）
│   ├── proxy.sh               # 拉起 load_banlance.py
│   ├── stop.sh                # 停止 proxy
│   └── load_banlance.py       # 自研 PD 路由 proxy
└── curl-test.sh               # 冒烟：经 proxy 单入口发一条请求
```

## 拉起步骤

### 0. 改 `env.sh`

```bash
P0_IP="10.222.44.14"      # prefill + mooncake master + proxy
D0_IP="10.222.45.240"     # decode
NIC_NAME="enp39s0f3"      # 业务网卡，每台用 `ip -o link` 确认
```

### 1. 两台机器各建容器（P0 / D0）

```bash
cd <repo>/script/eplb-2m-1p1d-20261214
NAME=iquest-eplb-p bash docker_start.sh     # P0
NAME=iquest-eplb-d bash docker_start.sh     # D0
```

> `--ulimit memlock=-1` 是必须的：decode 的 `PreemptOffloadConnector` 按
> `cpu_bytes_to_use_per_rank` 申请 pinned host 内存，默认 64 MB 的 memlock 会报
> `aclrtMallocHostWithCfg 207001`。

### 2. 两台机器各装算子

```bash
bash install_ops.sh iquest-eplb-p /path/to/cann-ops-transformer-iquestn2tgdpmax_linux-aarch64.run
bash install_ops.sh iquest-eplb-d /path/to/cann-ops-transformer-iquestn2tgdpmax_linux-aarch64.run
```

### 3. 按 master → decode → prefill → proxy 顺序启动

```bash
D=<repo>/script/eplb-2m-1p1d-20261214

# ① mooncake master（仅 P0，必须先起，引擎初始化即连接）
ssh root@$P0_IP "docker exec -d iquest-eplb-p bash -lc 'cd $D/mooncake && bash run_master.sh'"

# ② decode
ssh root@$D0_IP "docker exec -d iquest-eplb-d bash -lc 'cd $D/decode && bash d0.sh'"

# ③ prefill
ssh root@$P0_IP "docker exec -d iquest-eplb-p bash -lc 'cd $D/prefill && bash p0.sh'"

# ④ proxy（最后起）
ssh root@$P0_IP "docker exec -d iquest-eplb-p bash -lc 'cd $D && bash rs/start.sh'"
```

### 4. 探活与冒烟

```bash
curl -s -o /dev/null -w 'P %{http_code}\n' http://$P0_IP:17100/health
curl -s -o /dev/null -w 'D %{http_code}\n' http://$D0_IP:17100/health
curl -s -o /dev/null -w 'proxy %{http_code}\n' http://$P0_IP:1234/health
bash $D/curl-test.sh
```

### 5. 停止

```bash
# 引擎（各容器内；vllm 的 comm 是 vllm/VLLM::，pkill python 杀不到）
docker exec iquest-eplb-p bash -c "pkill -TERM -f '[v]llm serve'; sleep 8; pkill -KILL -f 'VLLM::'"
docker exec iquest-eplb-d bash -c "pkill -TERM -f '[v]llm serve'; sleep 8; pkill -KILL -f 'VLLM::'"
# proxy / master
bash $D/rs/stop.sh
docker exec iquest-eplb-p pkill -x mooncake_master
npu-smi info -t proc-mem -i 0   # 每卡应显示 No process
```

## EPLB 参数

`env.sh` 统一管理，两个模板共用同一份 `--eplb-config` JSON：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `EPLB_WINDOW_SIZE` | 1000 | 负载窗口保留的步数 |
| `EPLB_STEP_INTERVAL` | 3000 | 两次专家重排的间隔步数 |
| `EPLB_NUM_REDUNDANT_EXPERTS` | 16 | 冗余物理专家数；需 `(256 + R) % 8 == 0` |
| `EPLB_COMMUNICATOR` | `hixl` | `hixl` 或 `torch_gloo`；见下方说明 |
| `EPLB_LOG_BALANCEDNESS` | 0 | 置 1 打印均衡度（有额外通信开销，仅验证用） |
| `DECODE_CPU_OFFLOAD_BYTES` | 17179869184 (16 GiB) | decode 每 rank 的 host pinned 内存 |

验证期建议：

```bash
EPLB_LOG_BALANCEDNESS=1   # 打开均衡度日志
```

### 观察 EPLB

```bash
grep 'EPLB step:' $D/decode/decode-0.log | tail -20
```

输出形如：

```
EPLB step: 2990 for model ...: avg_tokens=4176.00, max_tokens=8202,
            balancedness=0.5091, steps until the next rearrangement: 10
EPLB step: 0    for model ...: avg_tokens=3480.00, max_tokens=7269,
            balancedness=0.4787, steps until the next rearrangement: 3000
```

- `balancedness` = 平均负载 / 最大负载，越接近 1 越均衡；
- `steps until the next rearrangement` 归零后跳回 `step_interval` 即发生一次重排。

启动日志中还应出现：

```
EPLB is enabled for MoE part of model /mnt/sfs_turbo/models/IQuest-Q1-...
Initialized EPLB communicator: AscendGlooEplbCommunicator.
```

若看不到这两行，说明模型没有正确注册 EPLB（见 `vllm_ascend/models/iquest_q1/model.py` 的
`IQuestQ1MixtureOfExperts`）。

## 已知问题

| 症状 | 原因 | 处置 |
|---|---|---|
| `HIXL EPLB initialize failed with status 503900` | 同机多个 rank 拿到同一个 `ip:port`（已修复：按 rank 偏移端口并重试）；若仍失败可能是 CANN HIXL 运行时不可用 | 确认已用带端口分配的版本；临时可用 `EPLB_COMMUNICATOR=torch_gloo`，但会走 CPU 暂存影响性能 |
| `aclrtMallocHostWithCfg ... 207001` | 容器 memlock 限 64 MB | 容器加 `--ulimit memlock=-1`；或调小 `DECODE_CPU_OFFLOAD_BYTES` |
| `Parameter mask_mode ... value 4 ... not supported` | 装的是旧 `iquest_transformer` 算子包 | 用 `install_ops.sh` 装 `iquestn2tgdpmax` 版本 |
| `num_redundant_experts is set to N but EPLB is not enabled` | EAGLE draft 未清理冗余数 | 见 `vllm_ascend/worker/v2/spec_decode/eagle/speculator.py` |
| `balancedness` 恒为 0 | 模型未实现 `MixtureOfExperts`，或 v2 runner 未调用 `eplb.prepare_forward` | 见 `vllm_ascend/models/iquest_q1/model.py` 与 `vllm_ascend/worker/v2/model_runner.py` |
| 端口 17100 被占用 | 上次启动残留 | `pkill` 清理后确认 `ss -tln` 释放再重启 |
