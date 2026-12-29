#!/usr/bin/env bash
# Use the private experiment root with verified existing S45 and S46 caches.
# This entry is for a fresh start or a restart after workers have exited.
set -euo pipefail
umask 077
d=reports/s47_codex
r=runs/s47_codex
l=logs/s47_codex
py=envs/engine/bin/python
mkdir -p "$r" "$l"
exec 9>"$r/controller.lock"
flock -n 9 || exit 3
export PYTHONPATH="$PWD/$d"
for k in 46 45 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10; do
 export PYTHONPATH="$PYTHONPATH:$PWD/reports/s${k}_codex"
done
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if test -s "$d/thresholds.csv" && test -s "$d/heads.csv" && test -s "$d/replay.csv"; then
 "$py" "$d/verify47.py"
 exit 0
fi
for k in tcn gru stage finish rand123 rand789; do
 flock -n "$r/$k.lock" true || { echo "worker already running $k"; exit 4; }
done
test -s runs/s46_codex/shift1.npz && test -s runs/s45_codex/path.npz || exit 5
"$py" "$d/check47.py"
"$py" "$d/evaluate47.py" cache
test -s "$d/timing.csv" || CUDA_VISIBLE_DEVICES=1 "$py" "$d/math47.py"
CUDA_VISIBLE_DEVICES=0 "$py" "$d/heads47.py" last tail
worker() {
 export CUDA_VISIBLE_DEVICES="$1"
 "$py" "$d/random47.py" "$1"
 if test "$1" = 0; then
  # Create only missing fold checkpoints. No concurrent TCN training in this replay path.
  "$py" "$d/stage47.py"
 fi
 "$py" "$d/learner47.py" "$1"
 "$py" "$d/heads47.py" "rand$2" "${3}42" "${3}123" "${3}789"
}
worker 0 123 tcn &
a=$!
worker 1 789 gru &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
test "$rc" = 0
bash "$d/finish47.sh"
"$py" "$d/verify47.py"
