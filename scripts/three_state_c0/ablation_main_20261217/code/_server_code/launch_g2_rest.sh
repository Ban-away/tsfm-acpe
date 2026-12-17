#!/bin/bash
# t3: 试跑合格后排队其余4种子×2臂（GPU0 det / GPU1 sampnokl）。
cd /root/autodl-tmp/code || exit 1
S=/root/autodl-tmp/code/scripts/three_state_c0
nohup bash "$S/g2_arm_queue.sh" 0 det 123 456 789 2024 >/dev/null 2>&1 &
echo "gpu0_pid=$!"
nohup bash "$S/g2_arm_queue.sh" 1 sampnokl 123 456 789 2024 >/dev/null 2>&1 &
echo "gpu1_pid=$!"
sleep 3
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G2_strict_vae/logs
tail -1 "$Q/queue_gpu0.log"; tail -1 "$Q/queue_gpu1.log"
echo G2_REST_LAUNCHED
