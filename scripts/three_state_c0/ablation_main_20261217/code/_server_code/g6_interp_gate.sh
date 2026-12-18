#!/bin/bash
# GPU0门控：INTERP full s42 终态→预检→排队其余19run（发散按预注册记录并继续）
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G6_unseen_conditions
PY=/root/miniconda3/bin/python
S=/root/autodl-tmp/code/scripts/three_state_c0
Q=$OUT/logs/queue_gpu0.log
while true; do
  [ -f "$OUT/per_seed/g6_interp_full_s42.json" ] && break
  if [ -f "$OUT/per_seed/g6_interp_full_s42.FAILED.json" ]; then
    echo "[gate] interp full s42 DIVERGED — 按预注册记录并继续 $(date '+%F %T')" >> "$Q"; break
  fi
  sleep 120
done
cd "$S" || exit 1
[ -f "$OUT/per_seed/g6_interp_full_s42.json" ] && $PY trial_check_g6.py g6_interp_full_s42 >> "$OUT/logs/gate.log" 2>&1
bash "$S/g6_arm_queue.sh" 0 interp full 123 456 789 2024
bash "$S/g6_arm_queue.sh" 0 interp nofilm 42 123 456 789 2024
bash "$S/g6_arm_queue.sh" 0 interp scale 42 123 456 789 2024
bash "$S/g6_arm_queue.sh" 0 interp shift 42 123 456 789 2024
