#!/bin/bash
set -eo pipefail
umask 077
source code/sec_v4/env.sh
d=reports/s30_codex
r=runs/s30_codex
l=logs/s30_codex
export PYTHONPATH=$PWD/$d:$PWD/reports/s21_codex:$PWD/reports/s23_codex:$PWD/reports/s22_codex:$PWD/reports/s10_codex:${PYTHONPATH:-}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 8>"$r/queue.lock"
flock -n 8 || exit 73
sha256sum -c "$r/plan.sha256"
test -s "$d/cohort.csv"
case "$1" in
 fit|probe|extra|second|joint|timeline) job="$1" ;;
 *) exit 2 ;;
esac
test -s "$d/${job}30.py"
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader|grep -vE 'gnome-remote-desktop-daemon|^$';then exit 75;fi
for k in 0 1;do
 CUDA_VISIBLE_DEVICES=$k "$tp" "$d/${job}30.py" "$k" >>"$l/${job}$k.log" 2>&1 &
 pids+=("$!")
done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1;done
echo "$job complete $rc"
exit "$rc"
