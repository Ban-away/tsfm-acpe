#!/usr/bin/env bash
set -euo pipefail
umask 077
d=reports/localmap01
r=runs/localmap01
py=envs/engine/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 9>"$r/run.lock"
flock -n 9 || exit 3
case "$1" in
 scan)
  for card in 0 1;do
   CUDA_VISIBLE_DEVICES=$card "$py" -Bu "$d/scan.py" "$card" >"$r/scan$card.log" 2>&1 &
   pid[$card]=$!
  done
  rc=0
  for id in "${pid[@]}";do wait "$id" || rc=1;done
  tail -n 6 "$r"/scan*.log
  exit "$rc";;
 pair) "$py" -Bu "$d/pair.py";;
 verify) "$py" -Bu "$d/verify.py";;
 *) exit 2;;
esac
