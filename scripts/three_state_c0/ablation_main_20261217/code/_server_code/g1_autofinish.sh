#!/bin/bash
# t2 服务器侧自动收尾：等全部11个run终态后自动跑预检+统计（会话断开也不丢分析）。
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G1_film_branch
PY=/root/miniconda3/bin/python
S=/root/autodl-tmp/code/scripts/three_state_c0
TAGS="g1_scale_s42 g1_scale_s123 g1_scale_s456 g1_scale_s789 g1_scale_s2024 g1_shift_s42 g1_shift_s123 g1_shift_s456 g1_shift_s789 g1_shift_s2024 g1_no_s456"
while true; do
  n=0
  for t in $TAGS; do
    if [ -f "$OUT/per_seed/$t.json" ] || [ -f "$OUT/per_seed/$t.FAILED.json" ]; then n=$((n+1)); fi
  done
  echo "$(date '+%F %T') terminal=$n/11" >> "$OUT/logs/autofinish.log"
  [ "$n" -eq 11 ] && break
  sleep 120
done
OKTAGS=""
for t in $TAGS; do [ -f "$OUT/per_seed/$t.json" ] && OKTAGS="$OKTAGS $t"; done
cd "$S" || exit 1
$PY trial_check.py $OKTAGS >> "$OUT/logs/autofinish.log" 2>&1
$PY "$S/g1_stats.py" >> "$OUT/logs/autofinish.log" 2>&1
echo "AUTOFINISH_DONE $(date '+%F %T')" >> "$OUT/logs/autofinish.log"
