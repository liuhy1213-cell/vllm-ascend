#!/usr/bin/env bash
# ==============================================================================
# 代理层（gateway 阶段）统一停止脚本 —— 重试 / 停止部署前的清理
#   本文件由部署页渲染生成（双花括号处是模板变量），不要手改。
#   要改逻辑请改 templates/<模式>/rs/stop.sh，三套模板内容一致。
#
# 按部署时选择的 gateway_kind 分别处理：
#   rs     -> 调 rs/stop_rs.sh（leave + 按精确二进制路径 TERM→KILL，绝不泛杀）
#   proxy  -> 只按「本部署脚本目录下的 rs/load_banlance.py 绝对路径」匹配进程（TERM→3s→KILL）
#   custom -> 自定义进程工具不接管，只打印提示（不强杀）
#
# 执行位置：gateway 主机（2m 的 p 节点 / 4m 与 2p1d 的 p0 节点）的脚本目录。
# ==============================================================================
set -uo pipefail

WORKDIR="$(cd "$(dirname "$0")/.." && pwd)"
KIND="proxy"

port_listen(){ (ss -tln 2>/dev/null || netstat -tln 2>/dev/null) | grep -qE ":$1 "; }

case "$KIND" in
  rs)
    bash "$WORKDIR/rs/stop_rs.sh"
    exit $?
    ;;
  proxy)
    PROXY_PORT="1234"
    PATTERN="$WORKDIR/rs/load_banlance[.]py"
    PIDS="$(pgrep -f "$PATTERN" 2>/dev/null || true)"
    if [ -z "$PIDS" ]; then
      echo "[stop] 没有找到本部署的 proxy 进程（$WORKDIR/rs/load_banlance.py）"
    else
      echo "[stop] 停止 proxy 进程 pid=[$(echo $PIDS)]"
      for _pid in $PIDS; do kill -TERM "$_pid" 2>/dev/null || true; done
      sleep 3
      for _pid in $PIDS; do
        if kill -0 "$_pid" 2>/dev/null; then kill -KILL "$_pid" 2>/dev/null || true; fi
      done
      echo "[stop] proxy 进程已停止"
    fi
    if [ -n "$PROXY_PORT" ] && port_listen "$PROXY_PORT"; then
      echo "[!!] 端口 $PROXY_PORT 仍被占用（可能不是本部署的进程，未做泛杀，请人工确认）"
    else
      echo "[OK] 端口 ${PROXY_PORT:-?} 已释放"
    fi
    exit 0
    ;;
  custom)
    echo "[stop] gateway_kind=custom 已下线（自定义 proxy 命令已移除）；老部署请手动停止其进程。"
    echo "       如需停止，请按原自定义命令的启动方式手动处理。"
    exit 0
    ;;
  *)
    echo "[XX] 未知 gateway_kind=$KIND（可选 rs / proxy / custom）"
    exit 2
    ;;
esac
