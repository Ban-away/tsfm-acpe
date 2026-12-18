#!/bin/bash
ps aux | grep -E 'g5_g6_gpu1_chain|g6_interp_gate|g6_extrap_gate|g6_arm_queue|g5_uci525|p0_ncm' | grep -v grep | awk '{print $2, $11, $12, $13, $14, $15, $16, $17, $18}'
echo ---
date '+%F %T'
tail -2 /root/autodl-tmp/code/runs/ablation_main_20261217/G5_cross_dataset/logs/queue_gpu1.log
tail -2 /root/autodl-tmp/code/runs/ablation_main_20261217/G6_unseen_conditions/logs/queue_gpu0.log
