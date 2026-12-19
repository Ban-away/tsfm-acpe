#!/bin/bash
# P1-A Chronos门控: p1a_chronos_gate.sh <gpu> <full|no> — s42终态→预检→排队其余4种子
GPU=$1; ARM=$2
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
Q=$OUT/logs/queue_gpu$GPU.log
while [ ! -f "$OUT/per_seed/p1a_${ARM}_s42.json" ] && [ ! -f "$OUT/per_seed/p1a_${ARM}_s42.FAILED.json" ]; do
  sleep 60
done
if [ -f "$OUT/per_seed/p1a_${ARM}_s42.json" ]; then
  cd "$S" && $PY trial_check_p1a.py "p1a_${ARM}_s42" >> "$OUT/logs/gate.log" 2>&1
  echo "[gate] ${ARM} s42 预检完成，排队其余 $(date '+%F %T')" >> "$Q"
else
  echo "[gate] ${ARM} s42 DIVERGED — 按预注册记录并继续 $(date '+%F %T')" >> "$Q"
fi
bash "$S/p1a_arm_queue.sh" "$GPU" "$ARM" 123 456 789 2024
