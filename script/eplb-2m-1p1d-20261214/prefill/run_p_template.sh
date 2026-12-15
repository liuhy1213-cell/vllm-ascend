#!/usr/bin/env bash
# 2P1D — prefill 引擎模板（单机 TP8·EP8，kv_producer）
#   用法：./run_p_template.sh <PORT>   其余参数全部来自 ../env.sh
set -euo pipefail

DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$DEPLOY_DIR/env.sh"

PORT="${1:-$VLLM_PORT}"
TP="${TP:-8}"
: "${MODEL_PATH:?MODEL_PATH 为空（检查 env.sh）}"
: "${LOCAL_IP:?LOCAL_IP 为空（p0.sh / p1.sh 会设置）}"
: "${NIC_NAME:?NIC_NAME 为空（检查 env.sh）}"

# ---- 干净环境：去掉代理与可能干扰 HCCL 组网方式的变量 ----
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY || true
unset HCCL_INTRA_ROCE_ENABLE || true
# EPLB 走 MRv2，DYNAMIC_EPLB/EXPERT_MAP_RECORD 是 MRv1 开关，置位会启动报错
unset DYNAMIC_EPLB EXPERT_MAP_RECORD || true

# ---- 网络：HCCL/Gloo/TP 全绑业务网卡（单机 TP8，无跨机 rank）----
export VLLM_HOST_IP="$LOCAL_IP"
export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"

# ---- 运行时 ----
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HCCL_BUFFSIZE=1024
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

# ---- mooncake 传输引擎 .so（追加，不覆盖镜像/CANN 的库路径）----
export LD_LIBRARY_PATH=/usr/local/python3.12.16/lib/python3.12/site-packages/mooncake:/usr/local/lib/:${LD_LIBRARY_PATH:-}

mkdir -p "${LOG_DIR:-$DEPLOY_DIR/logs}"
export ASCEND_PROCESS_LOG_PATH="${LOG_DIR:-$DEPLOY_DIR/logs}"

# 自定义算子 vendor：iquestn2tgdpmax_transformer（Dec 7 版，支持 SWA/C8）
export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann-9.2.1/opp/vendors/iquestn2tgdpmax_transformer:${ASCEND_CUSTOM_OPP_PATH:-}
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.2.1/opp/vendors/iquestn2tgdpmax_transformer/op_api/lib/:$LD_LIBRARY_PATH
# 追加式注入引擎代码树（不能整体覆盖，否则 spawn worker 的 `from acl.rt import memcpy` 失败）
export PYTHONPATH="${PYTHONPATH:-}:${CODE_PATH}"

# ---- Mooncake 池（连接器从这两个环境变量取 master 地址）----
export MOONCAKE_CONFIG_PATH="${DEPLOY_DIR}/mooncake/mooncake.json"
export MOONCAKE_MASTER
export MOONCAKE_GLOBAL_SEGMENT_SIZE="$SEGMENT_SIZE"

mkdir -p "${PROFILE_DIR}/prefill"

exec "$VLLM" serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --served-model-name "$SERVED_MODEL" \
  --max-model-len 524288 \
  --enable-chunked-prefill \
  --max-num-batched-tokens 65536 \
  --max-num-seqs 256 \
  --block-size 512 \
  --trust-remote-code \
  --reasoning-parser iquest_q1 \
  --tool-call-parser iquest_q1 \
  --enable-auto-tool-choice \
  --gpu-memory-utilization 0.94 \
  --disable-hybrid-kv-cache-manager \
  --kv-cache-dtype mxfp8 \
  --speculative-config "{\"method\":\"eagle\",\"model\":\"${MTP_DIR}/\",\"num_speculative_tokens\":1}" \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":28010,"engine_id":"0","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV1","kv_role":"kv_producer","kv_port":28010,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8},"decode":{"dp_size":1,"tp_size":8}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"mooncake","use_layerwise":false}}]}}' \
  --enable-prefix-caching \
  --enforce-eager \
  --api-server-count 4 \
  --additional-config '{"enable_kv_center": true,"enable_iquest_qkv_agmm":1,"c8_full_mx_scale_alg":1,"c8_swa_mx_scale_alg":1,"c8_qk_rotation":"hadamard","enable_fused_mc2":2,"enable_iquest_triton_qk_norm":1,"enable_flashcomm1":true,"enable_cpu_binding":true,"eplb_config":{"load_collection_phase":"'"${EPLB_PREFILL_PHASE}"'"}}' \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${PROFILE_DIR}/prefill\",\"torch_profiler_with_stack\":false}" \
  --enable-expert-parallel \
  ${EPLB_CLI_ARGS[@]+"${EPLB_CLI_ARGS[@]}"} \
  --async-scheduling \
  --enable-prompt-tokens-details \
  --quantization ascend
