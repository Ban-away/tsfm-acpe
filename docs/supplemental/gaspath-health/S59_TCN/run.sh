#!/bin/bash
set -euo pipefail
umask 077
d=reports/s59_tcn
r=runs/s59_tcn
l=logs/s59_tcn
mkdir -p "$l" "$r"
exec 9>"$r/controller.lock"
flock -n 9 || exit 3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$(printf "$PWD/reports/s%s_codex:" 54 53 52 51 50 49 48 47 46 45 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10)
py=envs/engine/bin/python
both(){
 local code=0
 for i in 0 1; do
  CUDA_VISIBLE_DEVICES=$i "$py" -u "$d/$1.py" "$2" "$i" >"$l/$2-$i.log" 2>&1 &
  pid[$i]=$!
 done
 for j in "${pid[@]}"; do wait "$j" || code=1; done
 return "$code"
}
case "$1" in
 train)
 "$py" -u "$d/train.py" prep
 both fast search
 echo SEARCHED
 ;;
 fit)
 "$py" -u "$d/finalize.py" select
 both finalize fit
 "$py" -u "$d/finalize.py" seal
 echo SEALED
 ;;
 score)
 both finalize late
 "$py" -u "$d/score.py"
 echo VERIFIED
 ;;
 *) exit 2;;
esac
