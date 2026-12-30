#!/bin/bash
set -euo pipefail
umask 077
d=reports/s61_codex
r=runs/s61_codex
l=logs/s61_codex
exec 9>"$r/endpoint.lock"
flock -n 9 || exit 3
export PYTHONPATH=$(printf "$PWD/reports/s%s_codex:" 54 53 52 51 50 49 48 47 46 45 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10)
export HOME="$PWD" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda" TMPDIR="$PWD/$r"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=envs/engine/bin/python
for c in 0 1;do
 (
  while [[ $(find "$r" -name "$([[ "$c" == 0 ]] && echo original || echo other)_*.npz" | wc -l) != 4 ]]; do
   if grep -q 'Traceback' "$l/gpu$c.log";then exit 1;fi
   sleep 4
  done
  flock "$r/gpu$c.lock" true
  CUDA_VISIBLE_DEVICES=$c "$py" -u "$d/middle61.py" "$c"
 ) >"$l/interior$c.log" 2>&1 &
 pid[$c]=$!
done
rc=0
for j in "${pid[@]}"; do wait "$j" || rc=1;done
[[ "$rc" == 0 && -f "$d/effects.csv" ]] || exit 1
"$py" -u "$d/endpoint_score.py"
echo VERIFIED
