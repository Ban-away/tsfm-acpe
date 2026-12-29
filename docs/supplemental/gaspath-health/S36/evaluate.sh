#!/bin/bash
set -eo pipefail
umask 077
source code/sec_v4/env.sh
d=reports/s36_codex
r=runs/s36_codex
l=logs/s36_codex
export PYTHONPATH=$PWD/$d:$PWD/reports/s35_codex:$PWD/reports/s34_codex:$PWD/reports/s33_codex:$PWD/reports/s21_codex:$PWD/reports/s32_codex:$PWD/reports/s10_codex:${PYTHONPATH:-}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 8>"$r/eval.lock"
flock -n 8 || exit 73
for name in bench net0 net1 message0 message1;do test -s "$r/$name.npz";done
runone() { echo "$1"; "$tp" -u "$d/$1.py"; }
runone previous36 &
pres=$!
runone operating36
(
 runone alarm36
 runone scale36
 wait
) &
sc=$!
bash "$d/after.sh"
runone compare36 &
comp=$!
wait $sc
wait $pres
runone local36
runone onset36
wait $comp
runone gain36
echo "finished"
