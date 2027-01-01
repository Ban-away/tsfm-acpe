#!/usr/bin/env bash
set -euo pipefail
case "$1" in project|score) ;; *) exit 2 ;; esac
umask 077
mkdir -p runs/g0i
umask 077
export PYTHONPATH=""
for k in 10 32 21 {33..55} 58; do export PYTHONPATH="$PWD/reports/s${k}_codex:$PYTHONPATH"; done
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
py=envs/engine/bin/python
"$py" -B reports/cache_policy/job.py "$py" -B -u reports/g0i/"$1".py
