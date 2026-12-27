#!/bin/bash
set -euo pipefail
source code/sec_v4/env.sh
export PYTHONPATH=$PWD/code/sec_v5:$PWD/reports/s9_codex:$PWD/reports/s20_codex:$PYTHONPATH
mkdir -p {logs,runs}/s20_codex
exec 8>runs/s20_codex/queue.lock
flock -n 8 || exit 73
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -vE 'gnome-remote-desktop-daemon|^$'; then exit 75; fi
CUDA_VISIBLE_DEVICES=0 "$tp" reports/s20_codex/encode20.py 0 >logs/s20_codex/w0.log 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES=1 "$tp" reports/s20_codex/encode20.py 1 >logs/s20_codex/w1.log 2>&1 &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
echo finish "$rc"
exit "$rc"
