#!/usr/bin/env bash
set -euo pipefail
umask 077
d=reports/s55_codex
r=runs/s55_codex
l=logs/s55_codex
py=envs/engine/bin/python
mkdir -p "$r" "$l"
exec 9>"$r/controller.lock"
flock -n 9 || exit 3
export PYTHONPATH="$PWD/$d"
for k in 54 53 52 51 50 49 48 47 46 45 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10; do
 export PYTHONPATH="$PYTHONPATH:$PWD/reports/s${k}_codex"
done
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HOME="$PWD" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda" TMPDIR="$PWD/$r"
case "${1:-}" in
 cache)
  if [[ -f "$r/CACHED" ]]; then echo CACHED; exit 0; fi
  "$py" -u "$d/common55.py"
  rc=0
  stamp=$(date +%s)
  for card in 0 1; do
    CUDA_VISIBLE_DEVICES="$card" "$py" -u "$d/cache55.py" "$card" > "$l/cache-$card-$stamp.log" 2>&1 &
    kids[$card]=$!
  done
  for id in "${kids[@]}"; do wait "$id" || rc=1; done
  [[ "$rc" == 0 ]]
  touch "$r/CACHED"
  echo CACHED
  ;;
 seal)
  test -f "$r/CACHED"
  "$py" -u "$d/monitor55.py" seal
  echo SEALED
  ;;
 score)
  test -f "$r/sealed.npz"
  if [[ ! -f "$r/SCORED" ]]; then
    "$py" -u "$d/monitor55.py" score
    touch "$r/SCORED"
  fi
  echo SCORED
  ;;
 review)
  test -f "$r/SCORED"
  test ! -f "$r/VERIFIED"
  "$py" -u "$d/review55.py"
  "$py" -u "$d/verify55.py"
  touch "$r/VERIFIED"
  echo VERIFIED
  ;;
 *) echo 'choose cache, seal, score or review';exit 2 ;;
esac
