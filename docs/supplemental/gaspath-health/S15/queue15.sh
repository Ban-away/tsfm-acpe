#!/bin/bash
set -euo pipefail
source code/sec_v4/env.sh
export PYTHONPATH=$PWD/code/sec_v5:$PWD/reports/s9_codex:$PWD/reports/s8_codex:$PYTHONPATH
mkdir -p {logs,runs}/s15_codex
exec 8>runs/s15_codex/queue.lock
flock -n 8 || exit 73
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -vE 'gnome-remote-desktop-daemon|^$'; then exit 75; fi
worker(){
 export CUDA_VISIBLE_DEVICES=$1
 shift
 for a in "$@"; do
  "$tp" reports/s15_codex/model15.py "$a" || return 1
 done
}
worker 0 support physical rand1 rand3 &
a=$!
worker 1 raw pre rand2 &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
exit "$rc"
