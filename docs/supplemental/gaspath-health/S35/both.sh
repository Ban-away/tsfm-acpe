#!/bin/bash
set -eo pipefail
umask 077
source code/sec_v4/env.sh
d=reports/s35_codex
r=runs/s35_codex
l=logs/s35_codex
export PYTHONPATH=$PWD/$d:$PWD/reports/s34_codex:$PWD/reports/s33_codex:$PWD/reports/s21_codex:$PWD/reports/s32_codex:$PWD/reports/s10_codex:${PYTHONPATH:-}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 8>"$r/gpu.lock"
flock -n 8 || exit 73
case "$1" in embed35|learn35|extend35) ;; *) exit 2;; esac
test -s "$r/bench.npz"
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader|grep -vE 'gnome-remote-desktop-daemon|^$';then exit 75;fi
for k in 0 1;do
 CUDA_VISIBLE_DEVICES=$k "$tp" -u "$d/$1.py" "$k" >>"$l/$1_$k.log" 2>&1 &
 pid[$k]=$!
done
rc=0
for k in 0 1;do wait "${pid[$k]}" || rc=1;done
exit "$rc"
