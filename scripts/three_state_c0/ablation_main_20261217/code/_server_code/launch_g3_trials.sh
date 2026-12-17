#!/bin/bash
# t4: G3 双卡并行试跑（GPU0 perwin s42 / GPU1 perwin s123，captain批准）
S=/root/autodl-tmp/code/scripts/three_state_c0
nohup bash "$S/g3_arm_queue.sh" 0 42 >/dev/null 2>&1 &
echo "gpu0_pid=$!"
nohup bash "$S/g3_arm_queue.sh" 1 123 >/dev/null 2>&1 &
echo "gpu1_pid=$!"
sleep 5
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G3_norm_identity/logs
tail -1 "$Q/queue_gpu0.log" 2>/dev/null
tail -1 "$Q/queue_gpu1.log" 2>/dev/null
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
echo G3_TRIALS_LAUNCHED
