#!/bin/bash
# Run after launching the search. Each optional extra GPU reader uses the same per-trajectory locks.
set -euo pipefail
umask 077
d=reports/s59_tcn
r=runs/s59_tcn
l=logs/s59_tcn
exec 8>"$r/continue.lock"
flock -n 8 || exit 3
until [[ $(find "$r" -maxdepth 1 -name 'curve_*.npz' | wc -l) == 90 ]]; do
 if grep -q 'Traceback' "$l"/search-*.log "$l"/second-*.log 2>/dev/null; then echo 'review search logs';exit 1;fi
 sleep 10
done
flock "$r/controller.lock" true
if [[ ! -f "$r/sealed" ]]; then bash "$d/run.sh" fit > "$l/fit.log" 2>&1; fi
if [[ ! -f "$d/effects.csv" ]]; then bash "$d/run.sh" score > "$l/score.log" 2>&1; fi
grep -q VERIFIED "$l/score.log"
echo VERIFIED
