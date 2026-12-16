#!/usr/bin/env bash
# SSH tunnel only. The remote web process is started separately.
set -euo pipefail
if (( $# < 1 || $# > 3 )) || [[ "$1" = -* ]]; then
  echo '用法  bash connect.sh 用户名@服务器 [本地端口] [服务器端口]' >&2
  exit 2
fi
local_port=${2:-8737}
remote_port=${3:-8737}
for p in "$local_port" "$remote_port"; do
  if [[ ! "$p" =~ ^[1-9][0-9]{0,4}$ ]] || (( p > 65535 )); then
    echo '端口应在 1 到 65535 之间' >&2; exit 2
  fi
done
echo "连接成功后打开 http://127.0.0.1:$local_port/ 。保持终端打开，按 Ctrl+C 断开。"
exec ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=35 -o ServerAliveCountMax=3 \
  -L "127.0.0.1:$local_port:127.0.0.1:$remote_port" "$1"
