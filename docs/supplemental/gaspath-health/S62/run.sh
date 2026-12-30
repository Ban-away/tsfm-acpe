#!/bin/bash
set -euo pipefail
umask 077
d=reports/s62_codex
r=runs/s62_codex
l=logs/s62_codex
mkdir -p "$l" "$r"
exec 9>"$r/lock"
flock -n 9 || exit 3
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HOME="$PWD" TMPDIR="$PWD/$r" CUDA_CACHE_PATH="$PWD/.cache/cuda"
py=envs/engine/bin/python
for stage in inner outer; do
 for c in 0 1;do
  CUDA_VISIBLE_DEVICES=$c "$py" -u "$d/state62.py" "$c" "$stage" >"$l/$stage-$c.log" 2>&1 &
  pid[$c]=$!
 done
 rc=0
 for j in "${pid[@]}";do wait "$j" || rc=1;done
 [[ "$rc" == 0 ]] || exit 1
done
echo READY
