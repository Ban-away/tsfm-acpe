#!/bin/bash
# t8 恢复：3卡并行G6剩余10run（升级已核实3×3090）。移除PAUSED，挂收尾链。
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G6_unseen_conditions
S=/root/autodl-tmp/code/scripts/three_state_c0
rm -f "$Q/PAUSED"
echo "=== RESUME 3GPU $(date '+%F %T') ===" >> "$Q/logs/pause.log"
nvidia-smi --query-gpu=index,name --format=csv,noheader >> "$Q/logs/pause.log"
# GPU0: interp scale s2024(重跑) + interp shift s42/s123
nohup bash -c "bash $S/g6_arm_queue.sh 0 interp scale 2024; bash $S/g6_arm_queue.sh 0 interp shift 42 123" >/dev/null 2>&1 &
echo "gpu0_pid=$!"
# GPU1: interp shift s456/789/2024
nohup bash "$S/g6_arm_queue.sh" 1 interp shift 456 789 2024 >/dev/null 2>&1 &
echo "gpu1_pid=$!"
# GPU2: extrap shift s123/456/789/2024
nohup bash "$S/g6_arm_queue.sh" 2 extrap shift 123 456 789 2024 >/dev/null 2>&1 &
echo "gpu2_pid=$!"
nohup bash "$S/g6_autofinish.sh" >/dev/null 2>&1 &
echo "autofinish_pid=$!"
sleep 5
tail -1 "$Q/logs/queue_gpu0.log"; tail -1 "$Q/logs/queue_gpu1.log"; tail -1 "$Q/logs/queue_gpu2.log"
echo G6_RESUMED_3GPU
