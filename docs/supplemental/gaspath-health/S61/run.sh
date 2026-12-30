#!/bin/bash
set -euo pipefail
umask 077
d=reports/s61_codex
r=runs/s61_codex
l=logs/s61_codex
mkdir -p "$r" "$l"
exec 9>"$r/controller.lock"
flock -n 9 || exit 3
export PYTHONPATH=$(printf "$PWD/reports/s%s_codex:" 54 53 52 51 50 49 48 47 46 45 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10)
export HOME="$PWD" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda" TMPDIR="$PWD/$r"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=envs/engine/bin/python
if [[ "$1" == infer ]];then
 "$py" -c 'import common54 as s;s.frozen(True)'
 for c in 0 1;do
  CUDA_VISIBLE_DEVICES=$c "$py" -u "$d/route61.py" "$c" >"$l/gpu$c.log" 2>&1 &
  pid[$c]=$!
 done
 rc=0
 for j in "${pid[@]}"; do wait "$j" || rc=1;done
 if [[ "$rc" == 0 ]];then echo READY;else exit 1;fi
elif [[ "$1" == score && ! -e "$d/effects.csv" ]];then
 "$py" -u "$d/score61.py"
 echo VERIFIED
else exit 2; fi
