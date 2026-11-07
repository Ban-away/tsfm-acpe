#!/usr/bin/env bash
# preflight.sh —— 服务器每次启动实验前强制核验（SOP §四 第4步；pilot 两次 shape bug 教训制度化）
# 用法: bash scripts/preflight.sh <expected_commit|HEAD> <config.yaml>
set -e
cd "$(dirname "$0")/.."
EXPECT="${1:-HEAD}"
CONFIG="${2:-configs/base.yaml}"
PY="${PY:-/root/miniconda3/bin/python}"
command -v "$PY" >/dev/null 2>&1 || PY=python3

HASH=$(git log -1 --format=%H)
SHORT=$(git log -1 --format=%h)
echo "[preflight] repo HEAD: $HASH"
if [ "$EXPECT" != "HEAD" ] && [ "$HASH" != "$EXPECT" ] && [ "$SHORT" != "$EXPECT" ]; then
  echo "[preflight] FAIL: commit 不符（期望 $EXPECT）——先 git fetch && git checkout $EXPECT"; exit 1
fi
if [ -n "$(git status --porcelain)" ]; then
  echo "[preflight] WARN: 工作区不干净（跑出的结果将无法精确溯源）"; git status --porcelain | head -5
else
  echo "[preflight] clean tree OK"
fi
[ -f "$CONFIG" ] || { echo "[preflight] FAIL: 配置不存在 $CONFIG"; exit 1; }
echo "[preflight] config: $CONFIG"; grep -E "exp:|alpha|k_percentile|detrend|s_segment|far_protocol|stride" "$CONFIG" || true
$PY -m py_compile $(git ls-files 'src/*.py' 'scripts/*.py') && echo "[preflight] py_compile OK"
PYTHONPATH=src $PY -m pytest tests/test_smoke.py -q 2>/dev/null || PYTHONPATH=src $PY -m pytest tests/test_smoke.py -q
echo "[preflight] PREFLIGHT OK ($SHORT, $CONFIG)"
