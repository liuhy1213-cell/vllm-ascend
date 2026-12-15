#!/usr/bin/env bash
# ==============================================================================
# 代理层（gateway 阶段）统一入口脚本
#   本文件由部署页渲染生成（双花括号处是模板变量），不要手改。
#   要改逻辑请改 templates/<模式>/rs/start.sh，三套模板内容一致。
#
# 按用户在「新建部署 → 代理层」里选的 gateway_kind 分发：
#   rs     -> rs/rs.sh      RouteServer（部署/复用 + 注册 P/D + 验收）
#   proxy  -> rs/proxy.sh   自研 load_banlance.py 代理
#   （custom=自定义 proxy 命令已下线，见 V1.13b）
#
# 执行位置：gateway 主机（2m 的 p 节点 / 4m 与 2p1d 的 p0 节点）的脚本目录：
#     cd <scripts_dir> && bash rs/start.sh
# 整轮输出同时追加写入 rs/gateway.log（阶段日志）。
# ==============================================================================
set -uo pipefail

WORKDIR="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$WORKDIR/rs"
# 进程替换需要 bash（openEuler 自带 5.2 支持）；日志只追加不截断，保留历史轮次
exec > >(tee -a "$WORKDIR/rs/gateway.log") 2>&1

KIND="proxy"
echo "[gateway] kind=$KIND  开始 $(date '+%F %T')"

case "$KIND" in
  rs)     bash "$WORKDIR/rs/rs.sh" ;;
  proxy)  bash "$WORKDIR/rs/proxy.sh" ;;
  custom) echo "[XX] gateway_kind=custom 已下线（自定义 proxy 命令已移除），请改用 rs 或 proxy"; exit 2 ;;
  *)      echo "[XX] 未知 gateway_kind=$KIND（可选 rs / proxy）"; exit 2 ;;
esac
rc=$?
if [ "$rc" -eq 0 ]; then
  echo "[gateway] kind=$KIND 成功 $(date '+%F %T')"
else
  echo "[XX] [gateway] kind=$KIND 失败 rc=$rc $(date '+%F %T')"
fi
exit "$rc"
