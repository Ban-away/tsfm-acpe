#!/usr/bin/env bash
set -euo pipefail
umask 077
d=reports/s63_codex
r=runs/s63_codex
l=logs/s63_codex
mkdir -p "$l" "$r"
exec 9>"$r/controller.lock"
flock -n 9 || exit 3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$(printf "$PWD/reports/s%s_codex:" 54 53 52 51 50 49 48 47 46 45 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10)
export PYTHONPATH="$PYTHONPATH:$PWD/reports/s59_linear:$PWD/reports/s59_tcn"
py=envs/engine/bin/python
case "$1" in
 forward)
  stamp=$(date +%s)
  for i in 0 1; do
    CUDA_VISIBLE_DEVICES=$i "$py" -B -u "$d/forward.py" "$i" > "$l/$stamp-$i.log" 2>&1 &
    pid[$i]=$!
  done
  rc=0
  for k in 0 1;do wait "${pid[$k]}" || rc=1; done
  exit "$rc";;
 score|verify) CUDA_VISIBLE_DEVICES="" "$py" -B -u "$d/$1.py";;
 *) exit 2;;
esac
