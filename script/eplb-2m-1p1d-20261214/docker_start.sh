#!/usr/bin/env bash
# =============================================================================
# 在当前节点创建 1P1D 引擎容器（P0 与 D0 各跑一次）。
#
#   NAME=iquest-eplb-p bash docker_start.sh   # P0（prefill + mooncake master + proxy）
#   NAME=iquest-eplb-d bash docker_start.sh   # D0（decode）
#
# 注意：
#   - --ulimit memlock=-1 是必须的：decode 的 PreemptOffloadConnector 会按
#     cpu_bytes_to_use_per_rank 申请 pinned host 内存，默认 64 MB 的 memlock
#     会直接报 aclrtMallocHostWithCfg 207001。
#   - 镜像只提供 vLLM 运行时；IQuest 自定义算子与 api-server socket 补丁需要
#     在容器创建后额外安装（见 README）。
#   - 引擎代码不走镜像，启动脚本通过 PYTHONPATH 指向 CODE_PATH。
# =============================================================================
set -euo pipefail

VLLM_IMAGE="${VLLM_IMAGE:-quay.io/ascend/vllm-ascend:v0.30.0-a5-openeuler}"
NAME="${NAME:-iquest-eplb}"

docker run \
  --name "$NAME" \
  --net=host \
  --pid=host \
  --shm-size=64g \
  --ulimit memlock=-1 \
  --device /dev/davinci0 \
  --device /dev/davinci1 \
  --device /dev/davinci2 \
  --device /dev/davinci3 \
  --device /dev/davinci4 \
  --device /dev/davinci5 \
  --device /dev/davinci6 \
  --device /dev/davinci7 \
  --device /dev/davinci_manager \
  --device /dev/hisi_hdc \
  --device /dev/ummu \
  --device /dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
  -v /etc/hixlep/:/etc/hixlep/ \
  -v /usr/local/sbin:/usr/local/sbin \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin \
  -v /lib/route.conf:/lib/route.conf \
  -v /etc/cloud/topo:/etc/cloud/topo:ro \
  -v /mnt/sfs_turbo:/mnt/sfs_turbo \
  -w /mnt/sfs_turbo \
  -itd "$VLLM_IMAGE"

echo "created container: $NAME (image: $VLLM_IMAGE)"
