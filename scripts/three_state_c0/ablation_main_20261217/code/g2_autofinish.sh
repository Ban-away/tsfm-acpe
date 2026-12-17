#!/bin/bash
# t3 服务器侧自动收尾：等全部10个run终态后自动跑预检+统计。
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G2_strict_vae
PY=/root/miniconda3/bin/python
S=/root/autodl-tmp/code/scripts/three_state_c0
TAGS="g2_det_s42 g2_det_s123 g2_det_s456 g2_det_s789 g2_det_s2024 g2_sampnokl_s42 g2_sampnokl_s123 g2_sampnokl_s456 g2_sampnokl_s789 g2_sampnokl_s2024"
while true; do
  n=0
  for t in $TAGS; do
    if [ -f "$OUT/per_seed/$t.json" ] || [ -f "$OUT/per_seed/$t.FAILED.json" ]; then n=$((n+1)); fi
  done
  echo "$(date '+%F %T') terminal=$n/10" >> "$OUT/logs/autofinish.log"
  [ "$n" -eq 10 ] && break
  sleep 120
done
OKTAGS=""
for t in $TAGS; do [ -f "$OUT/per_seed/$t.json" ] && OKTAGS="$OKTAGS $t"; done
cd "$S" || exit 1
$PY trial_check_g2.py $OKTAGS >> "$OUT/logs/autofinish.log" 2>&1
$PY "$S/g2_stats.py" >> "$OUT/logs/autofinish.log" 2>&1
echo "AUTOFINISH_DONE $(date '+%F %T')" >> "$OUT/logs/autofinish.log"
