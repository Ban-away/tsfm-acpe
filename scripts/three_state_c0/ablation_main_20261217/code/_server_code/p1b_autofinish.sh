#!/bin/bash
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/P1B_entry
PY=/root/miniconda3/bin/python
S=/root/autodl-tmp/code/scripts/three_state_c0
LOG=$OUT/logs/autofinish.log
mkdir -p "$OUT/logs"
TAGS="p1b_in_s42 p1b_in_s123 p1b_in_s456 p1b_in_s789 p1b_in_s2024"
DEADLINE=$(( $(date +%s) + 24*3600 ))
while true; do
  n=0
  for t in $TAGS; do
    if [ -f "$OUT/per_seed/$t.json" ] || [ -f "$OUT/per_seed/$t.FAILED.json" ]; then n=$((n+1)); fi
  done
  echo "$(date '+%F %T') terminal=$n/5" >> "$LOG"
  [ "$n" -eq 5 ] && break
  if ! ps aux | grep -v grep | grep -qE 'p1b_arm_queue|p1b_wait_launch|p0_ncm'; then
    echo "AUTOFINISH_FAILED no_producers terminal=$n/5 $(date '+%F %T')" >> "$LOG"; exit 1
  fi
  [ "$(date +%s)" -gt "$DEADLINE" ] && { echo "AUTOFINISH_FAILED deadline" >> "$LOG"; exit 1; }
  sleep 120
done
cd "$S" || exit 1
if ! $PY "$S/p1b_stats.py" >> "$LOG" 2>&1; then
  echo "AUTOFINISH_FAILED stats $(date '+%F %T')" >> "$LOG"; exit 1
fi
echo "AUTOFINISH_DONE $(date '+%F %T')" >> "$LOG"
