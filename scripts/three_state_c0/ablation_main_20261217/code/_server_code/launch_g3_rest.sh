#!/bin/bash
# t4: 试跑合格后排队其余3种子（GPU0: 456 2024 / GPU1: 789），并挂自动收尾。
S=/root/autodl-tmp/code/scripts/three_state_c0
nohup bash "$S/g3_arm_queue.sh" 0 456 2024 >/dev/null 2>&1 &
echo "gpu0_pid=$!"
nohup bash "$S/g3_arm_queue.sh" 1 789 >/dev/null 2>&1 &
echo "gpu1_pid=$!"
nohup bash "$S/g3_autofinish.sh" >/dev/null 2>&1 &
echo "autofinish_pid=$!"
sleep 3
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G3_norm_identity/logs
tail -1 "$Q/queue_gpu0.log"; tail -1 "$Q/queue_gpu1.log"
echo G3_REST_LAUNCHED
