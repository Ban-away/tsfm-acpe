#!/usr/bin/env bash
set -euo pipefail
umask 077
d=reports/intake02
r=runs/intake02
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PYTHONPATH=$(printf "$PWD/reports/s%s_codex:" 54 53 52 51 50 49 48 47 46 45 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10)
py=envs/engine/bin/python
case "$1" in
 probe)
  exec 9>"$r/controller.lock"
  flock -n 9 || exit 3
  for card in 0 1; do
   CUDA_VISIBLE_DEVICES=$card "$py" -B -u "$d/probe.py" "$card" > "$r/probe$card.log" 2>&1 &
   pid[$card]=$!
  done
  rc=0
  for id in "${pid[@]}"; do wait "$id" || rc=1; done
  tail -n 8 "$r"/probe*.log
  exit "$rc";;
 verify)
  "$py" -B -u "$d/report.py"
  "$py" -B -u "$d/verify.py";;
 *) exit 2;;
esac
