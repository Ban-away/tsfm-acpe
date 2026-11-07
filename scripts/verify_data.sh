#!/usr/bin/env bash
# verify_data.sh —— 服务器端数据完整性核验（上传后必跑；与本地 crc_audit.json 比对）
# 用法: bash scripts/verify_data.sh [数据目录] [manifest路径]
set -e
cd "$(dirname "$0")/.."
DIR="${1:-/root/autodl-tmp/data}"
MAN="${2:-data_manifest/crc_audit.json}"
PY="${PY:-/root/miniconda3/bin/python}"
command -v "$PY" >/dev/null 2>&1 || PY=python3
if [ -f "$MAN" ]; then
  $PY scripts/crc_audit.py "$DIR" --manifest "$MAN"
else
  echo "WARN: manifest $MAN 不存在，仅生成 CRC（无比对）"
  $PY scripts/crc_audit.py "$DIR"
fi
