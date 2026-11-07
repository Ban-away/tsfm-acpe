#!/usr/bin/env bash
# launch_remote.sh —— setsid 全脱离后台启动（禁用 nohup 直连 SSH 通道：paramiko 挂起教训）
# 用法: bash scripts/launch_remote.sh <config.yaml> <run_id> [额外 run.py 参数...]
# 前置: 先跑 preflight.sh。日志: logs/<run_id>.log；轮询: pgrep -f "tsfm_acpe.run"
set -e
cd "$(dirname "$0")/.."
CONFIG="$1"; RUN_ID="$2"; shift 2 || true
PY="${PY:-/root/miniconda3/bin/python}"
command -v "$PY" >/dev/null 2>&1 || PY=python3
mkdir -p runs logs
export PYTHONPATH=src
setsid "$PY" -m tsfm_acpe.run --config "$CONFIG" --run-id "$RUN_ID" "$@" \
  </dev/null >"logs/${RUN_ID}.log" 2>&1 &
sleep 3
if pgrep -f "tsfm_acpe.run" >/dev/null; then
  echo "RUNNING $RUN_ID (log: logs/${RUN_ID}.log)"
else
  echo "FAILED to start; log tail:"; tail -20 "logs/${RUN_ID}.log"; exit 1
fi
