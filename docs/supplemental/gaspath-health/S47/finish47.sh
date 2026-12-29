#!/usr/bin/env bash
# Await the two readers. No training and no repeated inference.
set -euo pipefail
umask 077
d=reports/s47_codex
r=runs/s47_codex
py=envs/engine/bin/python
exec 9>"$r/finish.lock"
flock -n 9 || exit 3
for i in {1..480}; do
 if test -s "$d/head_tcn789.csv" && test -s "$d/head_gru789.csv" && test -s "$d/head_tail.csv"; then break; fi
 sleep 5
done
for f in tcn42 tcn123 tcn789 gru42 gru123 gru789 rand123 rand789 last tail; do test -s "$d/head_$f.csv"; done
test -s "$d/contrast.csv" || "$py" "$d/evaluate47.py" all
test -s "$d/replay.csv" || CUDA_VISIBLE_DEVICES=1 "$py" "$d/audit47.py" replay
test -s "$d/heads.csv" || "$py" "$d/audit47.py" heads
test -s "$d/thresholds.csv" || "$py" "$d/audit47.py" thresholds
test -s "$d/intervals.csv" || "$py" "$d/intervals47.py"
echo 'ready for independent aggregate verification'
