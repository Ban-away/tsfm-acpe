#!/bin/bash
# t5 phase1: 双卡试跑 GPU0 input-concat s42 / GPU1 repr-film s42
cd /root/autodl-tmp/code || exit 1
echo "HEAD=$(git rev-parse HEAD)"
md5sum scripts/three_state_c0/p0_ncm.py
df -h /root/autodl-tmp | tail -1
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
S=/root/autodl-tmp/code/scripts/three_state_c0
nohup bash "$S/g4_arm_queue.sh" 0 concat 42 >/dev/null 2>&1 &
echo "concat_pid=$!"
nohup bash "$S/g4_arm_queue.sh" 1 repr 42 >/dev/null 2>&1 &
echo "repr_pid=$!"
sleep 5
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G4_mod_position/logs
tail -1 "$Q/queue_gpu0.log" 2>/dev/null
tail -1 "$Q/queue_gpu1.log" 2>/dev/null
echo G4_PHASE1_LAUNCHED
