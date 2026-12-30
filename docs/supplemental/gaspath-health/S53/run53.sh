#!/usr/bin/env bash
# Run in the private workspace after S52, with existing checkpoints and caches.
set -euo pipefail
umask 077
d=reports/s53_codex
r=runs/s53_codex
l=logs/s53_codex
py=envs/engine/bin/python
mkdir -p "$r" "$l"
exec 9>"$r/controller.lock"
flock -n 9 || exit 3
export PYTHONPATH="$PWD/$d"
for k in 52 51 50 49 48 47 46 45 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10; do
 export PYTHONPATH="$PYTHONPATH:$PWD/reports/s${k}_codex"
done
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
function run_stage() {
  local stage="$1" card id rc=0 stamp
  local -a children
  stamp=$(date +%s)
  for card in 0 1; do
    CUDA_VISIBLE_DEVICES="$card" "$py" -u "$d/probe53.py" "$stage" "$card" > "$l/$stage-$card-$stamp.log" 2>&1 &
    children[$card]=$!
  done
  for id in "${children[@]}"; do wait "$id" || rc=1; done
  echo "$stage exit $rc"
  return "$rc"
}
case "${1:-}" in
 infer)
  "$py" -c 'from common53 import ready;ready()'
  run_stage train
  "$py" -u "$d/probe53.py" seal
  run_stage evaluate
  echo CACHED
 ;;
 score)
  "$py" -u "$d/score53.py"
  "$py" -u "$d/review53.py"
  "$py" -u "$d/verify53.py"
  echo VERIFIED
 ;;
 *) echo 'choose infer or score'; exit 2 ;;
esac
