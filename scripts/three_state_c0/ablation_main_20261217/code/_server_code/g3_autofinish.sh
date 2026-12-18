#!/bin/bash
# t4 服务器侧自动收尾：5个run终态后自动预检+统计。
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G3_norm_identity
PY=/root/miniconda3/bin/python
S=/root/autodl-tmp/code/scripts/three_state_c0
TAGS="g3_perwin_s42 g3_perwin_s123 g3_perwin_s456 g3_perwin_s789 g3_perwin_s2024"
while true; do
  n=0
  for t in $TAGS; do
    if [ -f "$OUT/per_seed/$t.json" ] || [ -f "$OUT/per_seed/$t.FAILED.json" ]; then n=$((n+1)); fi
  done
  echo "$(date '+%F %T') terminal=$n/5" >> "$OUT/logs/autofinish.log"
  [ "$n" -eq 5 ] && break
  sleep 120
done
OKTAGS=""
for t in $TAGS; do [ -f "$OUT/per_seed/$t.json" ] && OKTAGS="$OKTAGS $t"; done
cd "$S" || exit 1
$PY trial_check_g3.py $OKTAGS >> "$OUT/logs/autofinish.log" 2>&1
$PY "$S/g3_stats.py" >> "$OUT/logs/autofinish.log" 2>&1
echo "AUTOFINISH_DONE $(date '+%F %T')" >> "$OUT/logs/autofinish.log"
