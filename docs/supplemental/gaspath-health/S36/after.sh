#!/bin/bash
set -eo pipefail
umask 077
source code/sec_v4/env.sh
d=reports/s36_codex
r=runs/s36_codex
l=logs/s36_codex
export PYTHONPATH=$PWD/$d:$PWD/reports/s35_codex:$PWD/reports/s34_codex:$PWD/reports/s33_codex:$PWD/reports/s21_codex:$PWD/reports/s32_codex:$PWD/reports/s10_codex:${PYTHONPATH:-}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 8>"$r/after.lock"
flock -n 8 || exit 73
for k in 1 0;do
 for j in {1..300};do
  if [[ -s "$r/net$k.npz" ]];then break;fi
  sleep 4
 done
 test -s "$r/net$k.npz"
 "$tp" -u "$d/decode36.py" "$k"
done
"$tp" -u "$d/decode36.py"
