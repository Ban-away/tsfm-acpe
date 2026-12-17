#!/bin/bash
# t3: 启动 seed42 双卡试跑（GPU0 det / GPU1 sampnokl），先核对基线与资源。
cd /root/autodl-tmp/code || exit 1
echo "HEAD=$(git rev-parse HEAD)"
echo "BRANCH=$(git branch --show-current)"
md5sum scripts/three_state_c0/p0_ncm.py
df -h /root/autodl-tmp | tail -1
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
S=/root/autodl-tmp/code/scripts/three_state_c0
nohup bash "$S/g2_arm_queue.sh" 0 det 42 >/dev/null 2>&1 &
echo "det_pid=$!"
nohup bash "$S/g2_arm_queue.sh" 1 sampnokl 42 >/dev/null 2>&1 &
echo "sampnokl_pid=$!"
nohup bash "$S/g2_autofinish.sh" >/dev/null 2>&1 &
echo "autofinish_pid=$!"
sleep 5
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G2_strict_vae/logs
tail -1 "$Q/queue_gpu0.log" 2>/dev/null
tail -1 "$Q/queue_gpu1.log" 2>/dev/null
echo G2_TRIALS_LAUNCHED
