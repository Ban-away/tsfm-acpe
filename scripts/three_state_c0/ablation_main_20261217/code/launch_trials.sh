#!/bin/bash
# t2: 启动 seed42 双卡试跑（GPU0 scale / GPU1 shift），先核对代码基线与资源。
cd /root/autodl-tmp/code || exit 1
echo "HEAD=$(git rev-parse HEAD)"
echo "BRANCH=$(git branch --show-current)"
md5sum scripts/three_state_c0/p0_ncm.py
df -h /root/autodl-tmp | tail -1
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
S=/root/autodl-tmp/code/scripts/three_state_c0/g1_arm_queue.sh
nohup bash "$S" 0 scale 42 >/dev/null 2>&1 &
echo "scale_pid=$!"
nohup bash "$S" 1 shift 42 >/dev/null 2>&1 &
echo "shift_pid=$!"
sleep 5
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G1_film_branch/logs
tail -2 "$Q/queue_gpu0.log" 2>/dev/null
tail -2 "$Q/queue_gpu1.log" 2>/dev/null
echo LAUNCHED
