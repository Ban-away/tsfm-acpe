#!/bin/bash
# 门控：等 concat s42 终态→预检→排队 concat 其余4种子（发散则按预注册规则记录并继续）。
GPU=$1
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G4_mod_position
PY=/root/miniconda3/bin/python
S=/root/autodl-tmp/code/scripts/three_state_c0
Q=$OUT/logs/queue_gpu$GPU.log
while true; do
  if [ -f "$OUT/per_seed/g4_concat_s42.json" ]; then break; fi
  if [ -f "$OUT/per_seed/g4_concat_s42.FAILED.json" ]; then
    echo "[gate] concat s42 DIVERGED — 按预注册发散规则记录并继续其余种子 $(date '+%F %T')" >> "$Q"
    bash "$S/g4_arm_queue.sh" "$GPU" concat 123 456 789 2024
    exit 0
  fi
  sleep 120
done
cd "$S" || exit 1
if $PY trial_check_g4.py g4_concat_s42 >> "$OUT/logs/gate.log" 2>&1; then
  echo "[gate] concat s42 预检通过，排队其余 $(date '+%F %T')" >> "$Q"
else
  echo "[gate] concat s42 预检异常但仍按预注册继续（详见gate.log） $(date '+%F %T')" >> "$Q"
fi
bash "$S/g4_arm_queue.sh" "$GPU" concat 123 456 789 2024
