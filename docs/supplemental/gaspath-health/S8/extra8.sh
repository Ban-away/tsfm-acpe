#!/usr/bin/env bash
set -euo pipefail
source code/sec_v4/env.sh
export PYTHONPATH="$PWD/code/sec_v5:$PYTHONPATH"
root=reports/s8_codex
run=runs/s8_codex
exec 8>"$run/extra.lock"
flock -n 8 || exit 2
"$tp" "$root/spatial8.py" --strict multiscale
for k in pre_branch rand_branch raw; do
 for sd in 42 123 789;do
  while [[ ! -s "$run/full_${k}_$sd.npz" ]];do
   [[ "$(cat "$run/state")" == running ]] || exit 3
   sleep 4
  done
 done
 "$tp" "$root/spatial8.py" "$k" &
 pid=$!
 "$tp" "$root/spatial8.py" --strict "$k"
 wait "$pid"
done
echo 'EXTRA DONE'
