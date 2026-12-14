#!/usr/bin/env bash
# decode 实例 0（D0，同时是 decode DP 组的 dp-address 主机）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
cd "$(dirname "$0")"

export MODEL_PATH
export LOCAL_IP="$D0_IP"
export NIC_NAME
export LOG_DIR="${DEPLOY_DIR}/logs"

nohup "$PY" ./launch_online_dp.py \
  --dp-size 1 --tp-size 8 --dp-size-local 1 --dp-rank-start 0 \
  --dp-address "$D0_IP" --dp-rpc-port "$DECODE_DP_RPC_PORT" --vllm-start-port "$VLLM_PORT" \
  > ./decode-0.log 2>&1 < /dev/null &
