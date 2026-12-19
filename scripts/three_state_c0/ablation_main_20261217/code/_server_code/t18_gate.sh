#!/bin/bash
# t18门控: t18_gate.sh <gpu> <interp|extrap> — full s42终态→排队其余19run
GPU=$1; GRP=$2
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T18_pointwise
S=/root/autodl-tmp/code/scripts/three_state_c0
Q=$OUT/logs/queue_gpu$GPU.log
while [ ! -f "$OUT/per_seed/t18_${GRP}_full_s42.json" ] && [ ! -f "$OUT/per_seed/t18_${GRP}_full_s42.FAILED.json" ]; do
  sleep 60
done
echo "[gate] $GRP full s42 terminal $(date '+%F %T')" >> "$Q"
bash "$S/t18_arm_queue.sh" "$GPU" "$GRP" full 123 456 789 2024
bash "$S/t18_arm_queue.sh" "$GPU" "$GRP" nofilm 42 123 456 789 2024
bash "$S/t18_arm_queue.sh" "$GPU" "$GRP" scale 42 123 456 789 2024
bash "$S/t18_arm_queue.sh" "$GPU" "$GRP" shift 42 123 456 789 2024
