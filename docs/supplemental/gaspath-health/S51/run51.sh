#!/usr/bin/env bash
# Run in the private workspace after S50, with existing checkpoints and caches.
set -euo pipefail
umask 077
d=reports/s51_codex
r=runs/s51_codex
l=logs/s51_codex
py=envs/engine/bin/python
mkdir -p "$r" "$l"
exec 9>"$r/controller.lock"
flock -n 9 || exit 3
export PYTHONPATH="$PWD/$d"
for k in 50 49 48 47 46 45 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10; do
 export PYTHONPATH="$PYTHONPATH:$PWD/reports/s${k}_codex"
done
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "${1:-}" in
 prepare)
  "$py" -u "$d/prepare51.py"
 ;;
 forward)
  "$py" -c 'from common51 import ready; ready()'
  stamp=$(date +%s)
  for card in 0 1; do
   CUDA_VISIBLE_DEVICES="$card" "$py" -u "$d/forward51.py" "$card" >"$l/gpu-$card-$stamp.log" 2>&1 &
   jobs51[$card]=$!
  done
  rc=0
  for id in "${jobs51[@]}"; do wait "$id" || rc=1; done
  echo "forward exit $rc"; exit "$rc"
 ;;
 fit)
  CUDA_VISIBLE_DEVICES="${2:-0}" "$py" -u "$d/fit51.py"
 ;;
 score)
  "$py" -u "$d/score51.py"
  "$py" -u "$d/review51.py"
  "$py" -u "$d/verify51.py"
 ;;
 *) echo 'choose prepare, forward, fit or score'; exit 2 ;;
esac
