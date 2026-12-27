#!/bin/bash
set -euo pipefail
source code/sec_v4/env.sh
export PYTHONPATH=$PWD/code/sec_v5:$PWD/reports/s9_codex:$PWD/reports/s8_codex:$PWD/reports/s15_codex:$PWD/reports/s16_codex:$PWD/reports/s17_codex:$PYTHONPATH
mkdir -p {logs,runs}/s17_codex
exec 8>runs/s17_codex/queue.lock
flock -n 8 || exit 73
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -vE 'gnome-remote-desktop-daemon|^$'; then exit 75; fi
CUDA_VISIBLE_DEVICES=0 "$tp" reports/s17_codex/fine17.py transitionfine &
a=$!
CUDA_VISIBLE_DEVICES=1 "$tp" reports/s17_codex/fine17.py abruptfine &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
exit "$rc"
