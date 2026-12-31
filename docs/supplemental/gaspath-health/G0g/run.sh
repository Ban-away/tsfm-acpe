#!/usr/bin/env bash
# From the controlled research directory with S54 and S55 caches present.
set -euo pipefail
umask 077
mkdir -p runs/g0g
export PYTHONPATH=""
for k in 10 32 21 {33..55}; do export PYTHONPATH="$PWD/reports/s${k}_codex:$PYTHONPATH"; done
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
py=envs/engine/bin/python
"$py" -B reports/cache_policy/job.py "$py" -B -u reports/g0g/decompose.py
