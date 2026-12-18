#!/bin/bash
# G6 INTERP full s42 试跑（GPU0，captain批准与G5重叠）
S=/root/autodl-tmp/code/scripts/three_state_c0
nohup bash "$S/g6_arm_queue.sh" 0 interp full 42 >/dev/null 2>&1 &
echo "interp_trial_pid=$!"
sleep 4
tail -1 /root/autodl-tmp/code/runs/ablation_main_20261217/G6_unseen_conditions/logs/queue_gpu0.log
echo G6_INTERP_TRIAL_LAUNCHED
