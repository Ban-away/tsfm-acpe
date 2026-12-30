#!/bin/bash
set -euo pipefail
umask 077
d=reports/s59_linear
r=runs/s59_linear
l=logs/s59_linear
mkdir -p "$r" "$l"
exec 9>"$r/lock"
flock -n 9 || exit 3
export PYTHONPATH=$(printf "$PWD/reports/s%s_codex:" 54 53 52 51 50 49 48 47 46 45 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=envs/engine/bin/python
both(){
 local rc=0
 for c in 0 1;do
  CUDA_VISIBLE_DEVICES=$c "$py" -u "$d/linear.py" "$1" "$c" >"$l/$1-$c.log" 2>&1 &
  pid[$c]=$!
 done
 for j in "${pid[@]}"; do wait "$j" || rc=1;done
 return "$rc"
}
if [[ "$1" == fit && ! -e "$r/seal" ]];then
 "$py" -u "$d/linear.py" check
 both cv
 "$py" -u "$d/linear.py" select
 both final
 "$py" -u "$d/linear.py" seal
 echo SEALED
elif [[ "$1" == score && ! -e "$d/effects.csv" ]];then
 "$py" -u "$d/score.py"
 echo VERIFIED
else exit 2;fi
