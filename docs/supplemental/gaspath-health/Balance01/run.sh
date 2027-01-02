#!/usr/bin/env bash
set -euo pipefail
umask 077
D=reports/balance01
R=runs/balance01
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PYTHONPATH=$PWD/reports/intake02:$(printf "$PWD/reports/s%s_codex:" 54 53 52 51 50 49 48 47 46 45 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10)
py=envs/engine/bin/python
case "$1" in
 fit)
  exec 9>"$R/main.lock"
  flock -n 9 || exit 3
  for i in 0 1; do
   CUDA_VISIBLE_DEVICES=$i "$py" -B -u "$D/test.py" "$i" > "$R/log$i" 2>&1 &
   pid[$i]=$!
  done
  rc=0
  for id in "${pid[@]}";do wait "$id" || rc=1;done
  tail -n 14 "$R"/log*
  exit "$rc";;
 score)
  "$py" -B -u "$D/score.py"
  "$py" -B -u "$D/check.py";;
 *) exit 2;;
esac
