#!/bin/bash
# t8 G6 自动收尾：40run终态→预检→CTRL评测→统计
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G6_unseen_conditions
PY=/root/miniconda3/bin/python
S=/root/autodl-tmp/code/scripts/three_state_c0
TAGS=""
for grp in interp extrap; do for arm in full nofilm scale shift; do for s in 42 123 456 789 2024; do
  TAGS="$TAGS g6_${grp}_${arm}_s${s}"
done; done; done
while true; do
  n=0
  for t in $TAGS; do
    if [ -f "$OUT/per_seed/$t.json" ] || [ -f "$OUT/per_seed/$t.FAILED.json" ]; then n=$((n+1)); fi
  done
  echo "$(date '+%F %T') terminal=$n/40" >> "$OUT/logs/autofinish.log"
  [ "$n" -eq 40 ] && break
  sleep 180
done
OKTAGS=""
for t in $TAGS; do [ -f "$OUT/per_seed/$t.json" ] && OKTAGS="$OKTAGS $t"; done
cd "$S" || exit 1
$PY trial_check_g6.py $OKTAGS >> "$OUT/logs/autofinish.log" 2>&1
$PY "$S/g6_ctrl_eval.py" >> "$OUT/logs/autofinish.log" 2>&1
$PY "$S/g6_stats.py" >> "$OUT/logs/autofinish.log" 2>&1
echo "AUTOFINISH_DONE $(date '+%F %T')" >> "$OUT/logs/autofinish.log"
