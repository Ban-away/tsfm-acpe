#!/usr/bin/env bash
# From the private experiment root. Reuse completed inference, never launch it twice.
set -euo pipefail
umask 077
test -s runs/s44_codex/basis.npz && test -s runs/s36_codex/bench.npz || exit 2
d=reports/s45_codex
r=runs/s45_codex
l=logs/s45_codex
mkdir -p "$r" "$l"
exec 9>"$r/controller.lock"
flock -n 9 || exit 3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/$d"
for s in 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10; do
  export PYTHONPATH="$PYTHONPATH:$PWD/reports/s${s}_codex"
done
py=envs/engine/bin/python
test -x "$py"
if test -s "$d/check.csv" && test -s "$d/boundary.csv"; then
  "$py" "$d/verify45.py"
  exit
fi
test -s "$d/rebuild.csv" && test -s "$r/aux.npz" || "$py" "$d/read45.py"
test -s "$d/support.csv" && test -s "$r/reference.npz" || "$py" "$d/cover45.py"
test -s "$d/trajectory.csv" || "$py" "$d/physics45.py"
test -s "$r/path.npz" || "$py" "$d/split45.py"
pids=()
for gpu in 0 1; do
  if test -s "$r/frozen$gpu.npz"; then
    test -s "$d/frozen$gpu.csv" || exit 4
    continue
  fi
  CUDA_VISIBLE_DEVICES=$gpu "$py" "$d/encode45.py" "$gpu" &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" = 0
test -s "$r/readout.npz" || "$py" "$d/readout45.py"
test -s "$r/scores.npz" || "$py" "$d/score45.py"
test -s "$d/decomposition.csv" || "$py" "$d/boundary45.py"
test -s "$d/check.csv" || "$py" "$d/audit45.py"
"$py" "$d/verify45.py"
