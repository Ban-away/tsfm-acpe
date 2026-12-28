#!/bin/bash
set -euo pipefail
source code/sec_v4/env.sh
export PYTHONPATH=$PWD/code/sec_v5:$PWD/reports/s9_codex:$PWD/reports/s21_codex:$PYTHONPATH
mkdir -p {logs,runs}/s21_codex
exec 8>runs/s21_codex/queue.lock
flock -n 8 || exit 73
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -vE 'gnome-remote-desktop-daemon|^$'; then exit 75; fi
case "$1" in
 encode|adapt|play|bound|stress) job="$1" ;;
 *) exit 2 ;;
esac
pids=()
for card in 0 1;do
 CUDA_VISIBLE_DEVICES=$card "$tp" "reports/s21_codex/${job}21.py" "$card" >"logs/s21_codex/${job}$card.log" 2>&1 &
 pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
echo "$job finish $rc"
exit "$rc"
