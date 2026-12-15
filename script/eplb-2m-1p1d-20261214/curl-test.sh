#!/usr/bin/env bash
# 冒烟：经 proxy 单入口请求（P0 上的 PROXY_PORT）
set -e
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

curl -sS -H "Accept: application/json" -H "Content-type: application/json" -X POST -d "{
  \"model\": \"${SERVED_MODEL}\",
  \"stream\": false,
  \"max_tokens\": 2000,
  \"temperature\": 0,
  \"messages\": [
    { \"role\": \"user\", \"content\": \"你好\" }
  ]
}" "http://${P0_IP}:${GATEWAY_PORT}/v1/chat/completions"
echo
