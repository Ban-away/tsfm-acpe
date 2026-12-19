#!/bin/bash
# P1-A 自动收尾：15run终态→预检→统计（四情形健壮）
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict
PY=/root/miniconda3/bin/python
S=/root/autodl-tmp/code/scripts/three_state_c0
LOG=$OUT/logs/autofinish.log
TAGS=""
for a in full no cnnae; do for s in 42 123 456 789 2024; do TAGS="$TAGS p1a_${a}_s${s}"; done; done
DEADLINE=$(( $(date +%s) + 24*3600 ))
while true; do
  n=0
  for t in $TAGS; do
    if [ -f "$OUT/per_seed/$t.json" ] || [ -f "$OUT/per_seed/$t.FAILED.json" ]; then n=$((n+1)); fi
  done
  echo "$(date '+%F %T') terminal=$n/15" >> "$LOG"
  [ "$n" -eq 15 ] && break
  if ! ps aux | grep -v grep | grep -qE 'p1a_arm_queue|p1a_cnnae|p0_ncm'; then
    echo "AUTOFINISH_FAILED no_producers terminal=$n/15 $(date '+%F %T')" >> "$LOG"; exit 1
  fi
  [ "$(date +%s)" -gt "$DEADLINE" ] && { echo "AUTOFINISH_FAILED deadline" >> "$LOG"; exit 1; }
  sleep 120
done
OK=""
for t in $TAGS; do [ -f "$OUT/per_seed/$t.json" ] && OK="$OK $t"; done
cd "$S" || exit 1
$PY trial_check_p1a.py $OK >> "$LOG" 2>&1 || echo "TRIAL_CHECK_WARN" >> "$LOG"
if ! $PY "$S/p1a_stats.py" >> "$LOG" 2>&1; then
  echo "AUTOFINISH_FAILED stats $(date '+%F %T')" >> "$LOG"; exit 1
fi
echo "AUTOFINISH_DONE $(date '+%F %T')" >> "$LOG"
