#!/usr/bin/env bash
# mooncake master（跑在 P0 上）
set -e
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

nohup mooncake_master \
    --rpc_port "$MOONCAKE_RPC_PORT" \
    --metrics_port "$MOONCAKE_METRICS_PORT" \
    --eviction_high_watermark_ratio 0.9 \
    --eviction_ratio 0.1 \
    --default_kv_lease_ttl 11000 \
    >> ./mooncake-master.log 2>&1 &
