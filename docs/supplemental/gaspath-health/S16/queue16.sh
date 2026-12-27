#!/bin/bash
set -euo pipefail
source code/sec_v4/env.sh
export PYTHONPATH=$PWD/code/sec_v5:$PWD/reports/s9_codex:$PWD/reports/s8_codex:$PWD/reports/s15_codex:$PWD/reports/s16_codex:$PYTHONPATH
mkdir -p {logs,runs}/s16_codex
exec 8>runs/s16_codex/queue.lock
flock -n 8 || exit 73
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -vE 'gnome-remote-desktop-daemon|^$'; then exit 75; fi
CUDA_VISIBLE_DEVICES=0 "$tp" reports/s16_codex/gpu16.py pre shortOnly rand1 none &
a=$!
CUDA_VISIBLE_DEVICES=1 "$tp" reports/s16_codex/gpu16.py raw rand2 rand3 &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
exit "$rc"
