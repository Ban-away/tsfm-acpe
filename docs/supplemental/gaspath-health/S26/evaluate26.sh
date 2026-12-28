#!/bin/bash
set -eo pipefail
source code/sec_v4/env.sh
d=reports/s26_codex
r=runs/s26_codex
l=logs/s26_codex
export PYTHONPATH=$PWD/$d:$PWD/reports/s21_codex:$PWD/reports/s24_codex:$PWD/reports/s23_codex:$PWD/reports/s22_codex:$PWD/reports/s10_codex:$PYTHONPATH
exec 8>"$r/evaluate.lock"
flock -n 8 || exit 73
sha256sum -c "$r/plan.sha256" "$r/eval.sha256"
flock -w 1200 "$r/queue.lock" true
for k in 0 1;do tail -1 "$l/device$k.log" | grep -q "COMPLETE $k";done
if [ ! -s "$r/short.npz" ]; then "$tp" "$d/short26.py"; fi
"$tp" "$d/alarm26.py"
