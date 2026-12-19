#!/bin/bash
# t16 extrap臂分担到GPU0/1（P1-A已完成空闲）；防重入守卫避免与GPU2门控冲突
S=/root/autodl-tmp/code/scripts/three_state_c0
nohup bash "$S/t16_arm_queue.sh" 0 extrap full 42 123 456 789 2024 >/dev/null 2>&1 &
echo "gpu0_extrap_full_pid=$!"
nohup bash "$S/t16_arm_queue.sh" 1 extrap nofilm 42 123 456 789 2024 >/dev/null 2>&1 &
echo "gpu1_extrap_nofilm_pid=$!"
sleep 6
O=/root/autodl-tmp/code/runs/ablation_main_20261217/T16_matched
tail -1 "$O/logs/queue_gpu0.log"; tail -1 "$O/logs/queue_gpu1.log"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo T16_EXTRAP_DISTRIBUTED
