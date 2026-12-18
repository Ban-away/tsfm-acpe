#!/bin/bash
# t8 G6 自动收尾（健壮版）：40run终态→预检→CTRL评测→统计。
# 四情形处理：异常退出(无生产者+缺件→FAILED)/单有效种子(统计降级描述性)/文件损坏(异常→FAILED)/下游失败(不打印DONE)。
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G6_unseen_conditions
PY=/root/miniconda3/bin/python
S=/root/autodl-tmp/code/scripts/three_state_c0
LOG=$OUT/logs/autofinish.log
TAGS=""
for grp in interp extrap; do for arm in full nofilm scale shift; do for s in 42 123 456 789 2024; do
  TAGS="$TAGS g6_${grp}_${arm}_s${s}"
done; done; done
DEADLINE=$(( $(date +%s) + 36*3600 ))
while true; do
  n=0
  for t in $TAGS; do
    if [ -f "$OUT/per_seed/$t.json" ] || [ -f "$OUT/per_seed/$t.FAILED.json" ]; then n=$((n+1)); fi
  done
  echo "$(date '+%F %T') terminal=$n/40" >> "$LOG"
  [ "$n" -eq 40 ] && break
  if ! ps aux | grep -v grep | grep -qE 'g6_arm_queue|g6_interp_gate|g6_extrap_gate|g5_g6_gpu1_chain|p0_ncm'; then
    missing=""
    for t in $TAGS; do
      if [ ! -f "$OUT/per_seed/$t.json" ] && [ ! -f "$OUT/per_seed/$t.FAILED.json" ]; then missing="$missing $t"; fi
    done
    echo "AUTOFINISH_FAILED no_producers_alive missing:$missing $(date '+%F %T')" >> "$LOG"
    exit 1
  fi
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then
    echo "AUTOFINISH_FAILED deadline_36h terminal=$n/40 $(date '+%F %T')" >> "$LOG"
    exit 1
  fi
  sleep 180
done
OKTAGS=""
for t in $TAGS; do [ -f "$OUT/per_seed/$t.json" ] && OKTAGS="$OKTAGS $t"; done
cd "$S" || { echo "AUTOFINISH_FAILED cd_scripts" >> "$LOG"; exit 1; }
TRIAL_WARN=0
if ! $PY trial_check_g6.py $OKTAGS >> "$LOG" 2>&1; then
  echo "TRIAL_CHECK_FAILED (详见上; 统计继续但标记警告) $(date '+%F %T')" >> "$LOG"
  TRIAL_WARN=1
fi
if ! $PY "$S/g6_ctrl_eval.py" >> "$LOG" 2>&1; then
  echo "AUTOFINISH_FAILED ctrl_eval $(date '+%F %T')" >> "$LOG"; exit 1
fi
if ! $PY "$S/g6_stats.py" >> "$LOG" 2>&1; then
  echo "AUTOFINISH_FAILED stats $(date '+%F %T')" >> "$LOG"; exit 1
fi
if [ "$TRIAL_WARN" -eq 1 ]; then
  echo "AUTOFINISH_DONE_WITH_TRIAL_WARNINGS $(date '+%F %T')" >> "$LOG"
else
  echo "AUTOFINISH_DONE $(date '+%F %T')" >> "$LOG"
fi
