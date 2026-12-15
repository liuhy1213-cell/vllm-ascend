#!/usr/bin/env bash
# =====================================================================
# 场景参数（唯一事实源）—— 换机器 / 换端口只改这一个文件
#   场景：1P1D（双机：P0 单机 TP8·EP8 prefill，D0 单机 TP8·EP8 decode）
#   用法：其它脚本统一 `source env.sh` 后再干活
# =====================================================================
set -a

_DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$_DEPLOY_DIR"
SCENARIO_NAME="1p1d-tp8ep8-eplb"
SCENARIO_DESC="1P1D：P0/D0 各 TP8·EP8，MRv2 异步 EPLB（STAIR）"

# ---------- 节点 / 端口 ----------
P0_IP="10.222.39.109"
P1_IP=""        # 1P1D：无 P1（保留空值，rs/proxy.sh 的 set -u 依赖它）
D0_IP="10.222.46.189"
D1_IP=""        # 1P1D：无 D1
MOONCAKE_RPC_PORT="50090"
MOONCAKE_METRICS_PORT=9004
MOONCAKE_MASTER="${P0_IP}:${MOONCAKE_RPC_PORT}"
VLLM_PORT="17100"
DECODE_DP_RPC_PORT="16600"
PROXY_PORT="1234"
# 代理层对外端口（rs=RouteServer 的 rs_port / proxy=gateway_proxy_port / custom=自定义）
export GATEWAY_PORT="1234"

# ---------- 镜像 / 模型 / 代码 / 网卡 ----------
VLLM_IMAGE="quay.io/ascend/vllm-ascend:v0.30.0-a5-openeuler"
CONTAINER_PREFIX="iquest-eplb"
SERVED_MODEL="IQuest-Q1"
MODEL_PATH="/mnt/sfs_turbo/models/IQuest-Q1-W8A8C8-SWA-vscale-fit-v1"
MTP_PATH="/mnt/sfs_turbo/models/IQuest-Q1"
MTP_DIR="${MTP_PATH:-$MODEL_PATH}/mtp"
DECODE_MTP_PATH="/mnt/sfs_turbo/models/IQuest-Q1-W8A8C8-mxfp8"
DECODE_MTP_DIR="${DECODE_MTP_PATH:-$MTP_DIR}"
# 引擎代码仓：默认指向本仓库根目录（script/eplb-.../../..），可用 CODE_PATH=... 覆盖。
CODE_PATH="${CODE_PATH:-$(cd "${DEPLOY_DIR}/../.." && pwd)}"
: "${CODE_PATH:?未找到代码仓 ${DEPLOY_DIR}/../..（可用 CODE_PATH=... 覆盖）}"
# 业务网卡名：每台机器用 `ip -o link` 确认后修改。
NIC_NAME="enp39s0f3"
SEGMENT_SIZE="50GB"

# ---------- 运行时 ----------
PY=python3
VLLM=vllm

# ---------- EPLB（MRv2 异步，STAIR 策略）----------
# 冗余专家数 R 需满足 (num_experts + R) % ep_size == 0；IQuest-Q1 为 256 experts / EP8。
EPLB_WINDOW_SIZE="${EPLB_WINDOW_SIZE:-1000}"
EPLB_STEP_INTERVAL="${EPLB_STEP_INTERVAL:-3000}"
EPLB_NUM_REDUNDANT_EXPERTS="${EPLB_NUM_REDUNDANT_EXPERTS:-16}"
# 通信器：hixl（需 CANN HIXL 运行时，默认）或 torch_gloo（CPU 暂存，性能较差）。
# hixl 初始化失败时引擎会直接报错，不会静默回落。
EPLB_COMMUNICATOR="${EPLB_COMMUNICATOR:-hixl}"
# 均衡度日志有额外通信开销，生产默认关闭；验证期可置 1。
EPLB_LOG_BALANCEDNESS="${EPLB_LOG_BALANCEDNESS:-0}"
EPLB_LOG_BALANCEDNESS_INTERVAL="${EPLB_LOG_BALANCEDNESS_INTERVAL:-10}"
# 组装 --eplb-config JSON（上下游共用同一份口径）
if [ "$EPLB_LOG_BALANCEDNESS" = "1" ] || [ "$EPLB_LOG_BALANCEDNESS" = "true" ]; then
  _eplb_log=true
else
  _eplb_log=false
fi
EPLB_CONFIG="{\"window_size\": ${EPLB_WINDOW_SIZE}, \"step_interval\": ${EPLB_STEP_INTERVAL}, \"policy\": \"stair\", \"num_redundant_experts\": ${EPLB_NUM_REDUNDANT_EXPERTS}, \"communicator\": \"${EPLB_COMMUNICATOR}\", \"log_balancedness\": ${_eplb_log}, \"log_balancedness_interval\": ${EPLB_LOG_BALANCEDNESS_INTERVAL}}"
# 总开关：1=启用 EPLB（默认），0=关闭用于对照
EPLB_ENABLE="${EPLB_ENABLE:-1}"
if [ "$EPLB_ENABLE" = "1" ]; then
  EPLB_CLI_ARGS=(--enable-eplb --eplb-config "$EPLB_CONFIG")
  EPLB_PREFILL_PHASE="prefill"
  EPLB_DECODE_PHASE="decode"
else
  EPLB_CLI_ARGS=()
  EPLB_PREFILL_PHASE="all"
  EPLB_DECODE_PHASE="all"
fi

# ---------- Decode KV 卸载（host pinned 内存）----------
# PreemptOffloadConnector 每 rank 申请的 pinned host 内存；容器需 --ulimit memlock=-1。
DECODE_CPU_OFFLOAD_BYTES="${DECODE_CPU_OFFLOAD_BYTES:-17179869184}"

# ---------- 目录 ----------
PROFILE_DIR="${DEPLOY_DIR}/profile"

# ---------- mooncake.json 与 env.sh 保持一致（唯一事实源落到配置文件）----------
_MC="${DEPLOY_DIR}/mooncake/mooncake.json"
if [ -f "$_MC" ]; then
  _cur=$(grep -o '"master_server_address"[[:space:]]*:[[:space:]]*"[^"]*"' "$_MC" 2>/dev/null | head -1 | sed -E 's/.*"([^"]*)"[[:space:]]*$/\1/')
  if [ "$_cur" != "$MOONCAKE_MASTER" ]; then
    sed -i -E "s|\"master_server_address\"[[:space:]]*:[[:space:]]*\"[^\"]*\"|\"master_server_address\": \"$MOONCAKE_MASTER\"|" "$_MC"
    echo "[env.sh] mooncake.json: master_server_address -> $MOONCAKE_MASTER"
  fi
fi
