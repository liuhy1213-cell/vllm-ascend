#!/usr/bin/env bash
# ==============================================================================
# 自研 proxy（load_banlance.py，vLLM toy_proxy 改版）启动脚本
#   本文件由部署页渲染生成（双花括号处是模板变量），不要手改。
#   要改逻辑请改 templates/<模式>/rs/proxy.sh，三套模板内容一致。
#
# 执行位置：gateway 主机（2m 的 p 节点 / 4m 与 2p1d 的 p0 节点）的脚本目录，
#   通常由 rs/start.sh 调起：cd <scripts_dir> && bash rs/start.sh（kind=proxy）
# 起完立刻返回（nohup 后台），轮询端口最多 120 秒确认真的在监听。
# ==============================================================================
set -uo pipefail

WORKDIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WORKDIR" || exit 1
RUNDIR="$WORKDIR/rs"
mkdir -p "$RUNDIR"
LOG="$RUNDIR/proxy.log"

# 节点 / 端口统一以 env.sh 为准（唯一事实源）
source "$WORKDIR/env.sh"
PROXY_PORT="${GATEWAY_PORT:-${PROXY_PORT:-1234}}"
P_IPS="${P0_IP} ${P1_IP}"
D_IPS="${D0_IP} ${D1_IP}"
ENGINE_PORT="${VLLM_PORT:-17100}"

# openEuler 上 vLLM 自带 python 解释器不一定在 PATH 里，与旧版 run_proxy.sh 保持一致
PY=/usr/local/python3.12.16/bin/python3
[ -x "$PY" ] || PY=python3

P_COUNT=0
for _ip in $P_IPS; do P_COUNT=$((P_COUNT + 1)); done
D_COUNT=0
for _ip in $D_IPS; do D_COUNT=$((D_COUNT + 1)); done
if [ "$P_COUNT" -eq 0 ] || [ "$D_COUNT" -eq 0 ]; then
  echo "[XX] prefill / decode IP 列表为空（P=$P_COUNT D=$D_COUNT），无法启动 proxy"
  echo "     P_IPS=[$P_IPS] D_IPS=[$D_IPS]"
  exit 1
fi
if [ -z "$PROXY_PORT" ] || [ -z "$ENGINE_PORT" ]; then
  echo "[XX] 端口变量为空：proxy_port=[$PROXY_PORT] engine_port=[$ENGINE_PORT]"
  exit 1
fi

# load_banlance.py 的 --prefiller-ports / --decoder-ports 是 nargs="+"（空格分隔，
# 个数必须和 hosts 一致）。P/D 实例数随模式变化，这里按 IP 列表长度循环拼端口。
PORTS=""
for _ip in $P_IPS; do PORTS="$PORTS $ENGINE_PORT"; done
DPORTS=""
for _ip in $D_IPS; do DPORTS="$DPORTS $ENGINE_PORT"; done

: >"$LOG"
echo "[proxy] P=[$P_IPS] -> engine ports:[$PORTS]"
echo "[proxy] D=[$D_IPS] -> engine ports:[$DPORTS]"

# 用绝对路径启动：rs/stop.sh 靠「本部署目录下的 rs/load_banlance.py」精确 pgrep，不做泛匹配
nohup "$PY" "$RUNDIR/load_banlance.py" \
  --host 0.0.0.0 --port "$PROXY_PORT" \
  --prefiller-hosts $P_IPS --prefiller-ports $PORTS \
  --decoder-hosts $D_IPS --decoder-ports $DPORTS \
  >"$LOG" 2>&1 &
PID=$!
echo "[proxy] 已发起 pid=$PID，监听 0.0.0.0:$PROXY_PORT，日志 $LOG"

port_listen(){ (ss -tln 2>/dev/null || netstat -tln 2>/dev/null) | grep -qE ":$1 "; }

for _i in $(seq 1 60); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "[XX] proxy 进程已退出，启动失败，日志尾部："
    tail -n 50 "$LOG" 2>/dev/null || true
    exit 1
  fi
  if port_listen "$PROXY_PORT"; then
    echo "[OK] proxy 已监听 :$PROXY_PORT（pid=$PID）"
    exit 0
  fi
  sleep 2
done

echo "[XX] 等待 120 秒端口 :$PROXY_PORT 仍未监听，日志尾部："
tail -n 50 "$LOG" 2>/dev/null || true
exit 1
