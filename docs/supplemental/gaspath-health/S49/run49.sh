#!/usr/bin/env bash
# Run in the private workspace after S48, with existing checkpoints and caches.
set -euo pipefail
umask 077
d=reports/s49_codex
r=runs/s49_codex
l=logs/s49_codex
py=envs/engine/bin/python
mkdir -p "$r" "$l"
exec 9>"$r/controller.lock"
flock -n 9 || exit 3
export PYTHONPATH="$PWD/$d"
for k in 48 47 46 45 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10; do
 export PYTHONPATH="$PYTHONPATH:$PWD/reports/s${k}_codex"
done
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "${1:-}" in
 forward)
  "$py" -c 'from common49 import ready; ready()'
  stamp=$(date +%s)
  for card in 0 1; do
   CUDA_VISIBLE_DEVICES="$card" "$py" -u "$d/group49.py" "$card" >"$l/gpu-$card-$stamp.log" 2>&1 &
   jobs49[$card]=$!
  done
  rc=0
  for id in "${jobs49[@]}"; do wait "$id" || rc=1; done
  echo "forward exit $rc"; exit "$rc"
 ;;
 score)
  "$py" "$d/score49.py"
  "$py" "$d/review49.py"
  "$py" "$d/verify49.py"
 ;;
 *) echo 'choose forward or score'; exit 2 ;;
esac
