#!/usr/bin/env bash
# prefill 实例 0（P0，同时是 mooncake master 所在机）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
cd "$(dirname "$0")"                       # run_p_template.sh 里 MOONCAKE_CONFIG_PATH 用绝对路径，这里保持工作目录一致

export MODEL_PATH
export LOCAL_IP="$P0_IP"
export NIC_NAME
export LOG_DIR="${DEPLOY_DIR}/logs"

nohup bash ./run_p_template.sh "$VLLM_PORT" > ./prefill-0.log 2>&1 < /dev/null &
