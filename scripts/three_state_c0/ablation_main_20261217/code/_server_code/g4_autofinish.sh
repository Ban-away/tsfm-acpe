#!/bin/bash
# t5 服务器侧自动收尾：15个run终态后自动预检+统计。
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G4_mod_position
PY=/root/miniconda3/bin/python
S=/root/autodl-tmp/code/scripts/three_state_c0
TAGS="g4_concat_s42 g4_concat_s123 g4_concat_s456 g4_concat_s789 g4_concat_s2024 g4_repr_s42 g4_repr_s123 g4_repr_s456 g4_repr_s789 g4_repr_s2024 g4_resid_s42 g4_resid_s123 g4_resid_s456 g4_resid_s789 g4_resid_s2024"
while true; do
  n=0
  for t in $TAGS; do
    if [ -f "$OUT/per_seed/$t.json" ] || [ -f "$OUT/per_seed/$t.FAILED.json" ]; then n=$((n+1)); fi
  done
  echo "$(date '+%F %T') terminal=$n/15" >> "$OUT/logs/autofinish.log"
  [ "$n" -eq 15 ] && break
  sleep 120
done
OKTAGS=""
for t in $TAGS; do [ -f "$OUT/per_seed/$t.json" ] && OKTAGS="$OKTAGS $t"; done
cd "$S" || exit 1
$PY trial_check_g4.py $OKTAGS >> "$OUT/logs/autofinish.log" 2>&1
$PY "$S/g4_stats.py" >> "$OUT/logs/autofinish.log" 2>&1
echo "AUTOFINISH_DONE $(date '+%F %T')" >> "$OUT/logs/autofinish.log"
