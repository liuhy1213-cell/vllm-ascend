#!/usr/bin/env bash
# =============================================================================
# 在容器内安装 IQuest-Q1 自定义算子（QuantFlashAttn，支持 SWA / C8）。
#
#   bash install_ops.sh <容器名> [算子 run 包路径]
#
# 说明：
#   - 算子包 vendor 为 iquestn2tgdpmax_transformer；启动脚本通过
#     ASCEND_CUSTOM_OPP_PATH / LD_LIBRARY_PATH 指向它。
#   - 旧版 iquest_transformer vendor 的 QuantFlashAttn 不支持滑窗
#     （mask_mode=4，报 EZ0026），必须使用本包。
#   - 幂等：已安装则跳过。
# =============================================================================
set -euo pipefail

CONTAINER="${1:?容器名}"
RUN_PKG="${2:?算子 run 包路径}"
INSTALL_PATH="${INSTALL_PATH:-/usr/local/Ascend/cann-9.2.1/opp}"
VENDOR="iquestn2tgdpmax_transformer"

if ! docker exec "$CONTAINER" test -d "$INSTALL_PATH/vendors/$VENDOR" 2>/dev/null; then
  echo "[ops] 安装 $(basename "$RUN_PKG") -> $INSTALL_PATH/vendors/$VENDOR"
  docker cp "$RUN_PKG" "$CONTAINER:/tmp/iquest_ops.run" >/dev/null
  docker exec "$CONTAINER" bash -lc \
    "bash /tmp/iquest_ops.run --quiet --install-path='$INSTALL_PATH' --install-for-all --force"
  docker exec "$CONTAINER" rm -f /tmp/iquest_ops.run
else
  echo "[ops] $CONTAINER 已安装 $VENDOR，跳过"
fi

# 旧 vendor 与新 vendor 同时注册同名算子会冲突，重命名备份。
docker exec "$CONTAINER" bash -lc "
  V='$INSTALL_PATH/vendors'
  if [ -d \"\$V/iquest_transformer\" ]; then
    mv \"\$V/iquest_transformer\" \"\$V/iquest_transformer.bak-\$(date +%Y%m%d%H%M%S)\"
    echo '[ops] 旧 vendor iquest_transformer 已重命名备份'
  fi
"

docker exec "$CONTAINER" bash -lc "ls -d '$INSTALL_PATH/vendors/$VENDOR'"
echo "[ops] 完成。启动脚本需设置："
echo "      export ASCEND_CUSTOM_OPP_PATH=$INSTALL_PATH/vendors/$VENDOR"
echo "      export LD_LIBRARY_PATH=$INSTALL_PATH/vendors/$VENDOR/op_api/lib/:\$LD_LIBRARY_PATH"
