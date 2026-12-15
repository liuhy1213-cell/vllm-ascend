#!/usr/bin/env bash
# 1P1D — decode 引擎模板（DP1×TP8，kv_consumer；dp_size>1 时自动带外部 DP 参数）
#   用法：./run_dp_template.sh <可见卡> <端口> <dp_size> <dp_rank> <dp_address> <dp_rpc_port> <tp_size>
#   其余参数全部来自 ../env.sh
set -euo pipefail

DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$DEPLOY_DIR/env.sh"

CARDS="${1:?可见卡}"
PORT="${2:?端口}"
DP_SIZE="${3:?dp_size}"
DP_RANK="${4:?dp_rank}"
DP_ADDR="${5:?dp_address}"
DP_RPC_PORT="${6:?dp_rpc_port}"
TP="${7:?tp_size}"

: "${MODEL_PATH:?MODEL_PATH 为空（检查 env.sh）}"
: "${LOCAL_IP:?LOCAL_IP 为空（d0.sh / d1.sh 会设置）}"
: "${NIC_NAME:?NIC_NAME 为空（检查 env.sh）}"

# ---- 干净环境 ----
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY || true
unset HCCL_INTRA_ROCE_ENABLE || true
# EPLB 走 MRv2，DYNAMIC_EPLB/EXPERT_MAP_RECORD 是 MRv1 开关，置位会启动报错
unset DYNAMIC_EPLB EXPERT_MAP_RECORD || true

# ---- 网络 ----
export VLLM_HOST_IP="$LOCAL_IP"
export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export HCCL_ALGO=level0:fullmesh

# ---- 运行时 ----
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HCCL_BUFFSIZE=1024
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES="$CARDS"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

# ---- mooncake 传输引擎 .so ----
export LD_LIBRARY_PATH=/usr/local/python3.12.16/lib/python3.12/site-packages/mooncake:/usr/local/lib/:${LD_LIBRARY_PATH:-}

mkdir -p "${LOG_DIR:-$DEPLOY_DIR/logs}"
export ASCEND_PROCESS_LOG_PATH="${LOG_DIR:-$DEPLOY_DIR/logs}"

# ---- 引擎代码树（追加）----
export PYTHONPATH="${PYTHONPATH:-}:${CODE_PATH}"

# 自定义算子 vendor：iquestn2tgdpmax_transformer（Dec 7 版，支持 SWA/C8）
export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann-9.2.1/opp/vendors/iquestn2tgdpmax_transformer:${ASCEND_CUSTOM_OPP_PATH:-}
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.2.1/opp/vendors/iquestn2tgdpmax_transformer/op_api/lib/:$LD_LIBRARY_PATH

# ---- Mooncake 池 ----
export MOONCAKE_CONFIG_PATH="${DEPLOY_DIR}/mooncake/mooncake.json"
export MOONCAKE_MASTER
export MOONCAKE_GLOBAL_SEGMENT_SIZE="$SEGMENT_SIZE"

mkdir -p "${PROFILE_DIR}/decode"

# KV 传输配置：PreemptOffloadConnector 的 host pinned 内存大小来自 env.sh，
# 因此这里用分段拼接把变量插进 JSON（整段单引号不会展开变量）。
KV_TRANSFER_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":29010,"engine_id":"1","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV1","kv_role":"kv_consumer","kv_port":29010,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8},"decode":{"dp_size":1,"tp_size":8}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"mooncake","use_layerwise":false}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":'"${DECODE_CPU_OFFLOAD_BYTES}"',"enable_offload_prefix_caching":false}}]}}'

# dp_size==1（1P1D 单机 decode）不能走外部 DP LB：带 --data-parallel-rank 会被
# 当成 external LB，而 external LB 要求 dp_size>1，启动时直接校验失败
DP_ARGS=()
if [ "$DP_SIZE" -gt 1 ]; then
  DP_ARGS=(--data-parallel-size "$DP_SIZE" \
           --data-parallel-rank "$DP_RANK" \
           --data-parallel-address "$DP_ADDR" \
           --data-parallel-rpc-port "$DP_RPC_PORT")
fi

exec "$VLLM" serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$PORT" \
  "${DP_ARGS[@]}" \
  --tensor-parallel-size "$TP" \
  --served-model-name "$SERVED_MODEL" \
  --max-model-len 524288 \
  --max-num-batched-tokens 1536 \
  --max-num-seqs 256 \
  --block-size 512 \
  --enable-prefix-caching \
  --trust-remote-code \
  --reasoning-parser iquest_q1 \
  --tool-call-parser iquest_q1 \
  --enable-auto-tool-choice \
  --gpu-memory-utilization 0.94 \
  --cudagraph-metric \
  --api-server-count 4 \
  --disable-hybrid-kv-cache-manager \
  --kv-cache-dtype mxfp8 \
  --kv-transfer-config "$KV_TRANSFER_CONFIG" \
  --speculative-config "{\"method\":\"eagle\",\"model\":\"${MTP_DIR}\",\"num_speculative_tokens\":5}" \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,24,32,48,64,80,96,112,128,192,240,288,336,384,576,672,720,768,864,960,1056,1152,1344,1536]}' \
  --async-scheduling \
  --additional-config '{"enable_kv_center": true,"c8_full_mx_scale_alg":1, "c8_swa_mx_scale_alg":1,"c8_qk_rotation":"hadamard","ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},"enable_cpu_binding":true,"recompute_scheduler_enable":true,"enable_fused_mc2":1,"multistream_overlap_shared_expert":true,"enable_iquest_triton_qk_norm":1,"eplb_config":{"load_collection_phase":"'"${EPLB_DECODE_PHASE}"'"}}' \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${PROFILE_DIR}/decode\",\"torch_profiler_with_stack\":false}" \
  --enable-expert-parallel \
  ${EPLB_CLI_ARGS[@]+"${EPLB_CLI_ARGS[@]}"} \
  --quantization ascend
