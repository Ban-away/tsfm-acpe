#!/bin/bash
# t16 自动收尾：20run终态→预检→核定重评分统计（四情形健壮）
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T16_matched
PY=/root/miniconda3/bin/python
S=/root/autodl-tmp/code/scripts/three_state_c0
LOG=$OUT/logs/autofinish.log
TAGS=""
for g in interp extrap; do for a in full nofilm; do for s in 42 123 456 789 2024; do TAGS="$TAGS t16_${g}_${a}_s${s}"; done; done; done
DEADLINE=$(( $(date +%s) + 30*3600 ))
while true; do
  n=0
  for t in $TAGS; do
    if [ -f "$OUT/per_seed/$t.json" ] || [ -f "$OUT/per_seed/$t.FAILED.json" ]; then n=$((n+1)); fi
  done
  echo "$(date '+%F %T') terminal=$n/20" >> "$LOG"
  [ "$n" -eq 20 ] && break
  if ! ps aux | grep -v grep | grep -qE 't16_arm_queue|t16_gate|t16_runner'; then
    echo "AUTOFINISH_FAILED no_producers terminal=$n/20 $(date '+%F %T')" >> "$LOG"; exit 1
  fi
  [ "$(date +%s)" -gt "$DEADLINE" ] && { echo "AUTOFINISH_FAILED deadline" >> "$LOG"; exit 1; }
  sleep 180
done
OK=""
for t in $TAGS; do [ -f "$OUT/per_seed/$t.json" ] && OK="$OK $t"; done
cd "$S" || exit 1
$PY trial_check_t16.py $OK >> "$LOG" 2>&1 || echo "TRIAL_CHECK_WARN" >> "$LOG"
if ! $PY "$S/t16_stats.py" >> "$LOG" 2>&1; then
  echo "AUTOFINISH_FAILED stats $(date '+%F %T')" >> "$LOG"; exit 1
fi
echo "AUTOFINISH_DONE $(date '+%F %T')" >> "$LOG"
