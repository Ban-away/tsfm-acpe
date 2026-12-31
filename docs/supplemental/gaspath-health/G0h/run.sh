#!/usr/bin/env bash
set -euo pipefail
umask 077
d=reports/g0h
r=runs/g0h
mkdir -p "$r"
export PYTHONPATH="$PWD/$d"
for k in 54 53 52 51 50 49 48 47 46 45 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10; do
 export PYTHONPATH="$PYTHONPATH:$PWD/reports/s${k}_codex"
done
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=envs/engine/bin/python
case "$1" in
 encode|estimate)
  rc=0
  for card in 0 1; do
    CUDA_VISIBLE_DEVICES="$card" "$py" -B reports/cache_policy/job.py "$py" -B -u "$d/$1.py" "$card" > "$r/$1-$card-$(date +%s).log" 2>&1 &
    children[$card]=$!
  done
  for id in "${children[@]}";do wait "$id" || rc=1;done
  exit "$rc";;
 prepare|summary)
  CUDA_VISIBLE_DEVICES="" "$py" -B reports/cache_policy/job.py "$py" -B -u "$d/$1.py";;
 *) exit 2;;
esac
