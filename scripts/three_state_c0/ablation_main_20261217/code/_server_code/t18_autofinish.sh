#!/bin/bash
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T18_pointwise
PY=/root/miniconda3/bin/python
S=/root/autodl-tmp/code/scripts/three_state_c0
LOG=$OUT/logs/autofinish.log
mkdir -p "$OUT/logs"
TAGS=""
for g in interp extrap; do for a in full nofilm scale shift; do for s in 42 123 456 789 2024; do TAGS="$TAGS t18_${g}_${a}_s${s}"; done; done; done
DEADLINE=$(( $(date +%s) + 30*3600 ))
while true; do
  n=0
  for t in $TAGS; do
    if [ -f "$OUT/per_seed/$t.json" ] || [ -f "$OUT/per_seed/$t.FAILED.json" ]; then n=$((n+1)); fi
  done
  echo "$(date '+%F %T') terminal=$n/40" >> "$LOG"
  [ "$n" -eq 40 ] && break
  if ! ps aux | grep -v grep | grep -qE 't18_arm_queue|t18_gate|t18_runner'; then
    echo "AUTOFINISH_FAILED no_producers terminal=$n/40 $(date '+%F %T')" >> "$LOG"; exit 1
  fi
  [ "$(date +%s)" -gt "$DEADLINE" ] && { echo "AUTOFINISH_FAILED deadline" >> "$LOG"; exit 1; }
  sleep 180
done
OK=""
for t in $TAGS; do [ -f "$OUT/per_seed/$t.json" ] && OK="$OK $t"; done
cd "$S" || exit 1
ACCEPT=PASS
$PY trial_check_t18.py $OK >> "$LOG" 2>&1 || ACCEPT=FAIL
if ! $PY "$S/t18_stats.py" >> "$LOG" 2>&1; then
  echo "AUTOFINISH_FAILED stats $(date '+%F %T')" >> "$LOG"; exit 1
fi
if [ "$ACCEPT" = "FAIL" ]; then
  echo "AUTOFINISH_DONE_WITH_ACCEPTANCE_FAIL $(date '+%F %T') — trial_check未过,统计仅供参考,须修复后重验" >> "$LOG"
  exit 1
else
  echo "AUTOFINISH_DONE $(date '+%F %T')" >> "$LOG"
fi
