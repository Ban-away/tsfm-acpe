#!/bin/bash
# t16门控：full interp s42终态→排队其余19run（GPU2）
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T16_matched
S=/root/autodl-tmp/code/scripts/three_state_c0
Q=$OUT/logs/queue_gpu2.log
while [ ! -f "$OUT/per_seed/t16_interp_full_s42.json" ] && [ ! -f "$OUT/per_seed/t16_interp_full_s42.FAILED.json" ]; do
  sleep 60
done
echo "[gate] interp full s42 terminal $(date '+%F %T')" >> "$Q"
bash "$S/t16_arm_queue.sh" 2 interp full 123 456 789 2024
bash "$S/t16_arm_queue.sh" 2 interp nofilm 42 123 456 789 2024
bash "$S/t16_arm_queue.sh" 2 extrap full 42 123 456 789 2024
bash "$S/t16_arm_queue.sh" 2 extrap nofilm 42 123 456 789 2024
