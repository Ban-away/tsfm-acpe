#!/bin/bash
set -eo pipefail
source code/sec_v4/env.sh
d=reports/s27_codex
r=runs/s27_codex
l=logs/s27_codex
export PYTHONPATH=$PWD/$d:$PWD/reports/s26_codex:$PWD/reports/s21_codex:$PWD/reports/s24_codex:$PWD/reports/s23_codex:$PWD/reports/s22_codex:$PWD/reports/s10_codex:$PYTHONPATH
exec 8>"$r/queue.lock"
flock -n 8 || exit 73
sha256sum -c "$r/plan.sha256"
case "$1" in
 encode|fit|stress|transfer|robust|pool) job="$1" ;;
 *) exit 2 ;;
esac
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader|grep -vE 'gnome-remote-desktop-daemon|^$';then exit 75;fi
for k in 0 1;do
 CUDA_VISIBLE_DEVICES=$k "$tp" "$d/${job}27.py" "$k" >>"$l/${job}$k.log" 2>&1 &
 pids+=("$!")
done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1;done
echo "$job complete $rc"
exit "$rc"
