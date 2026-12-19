#!/bin/bash
date '+%F %T'
O=/root/autodl-tmp/code/runs/ablation_main_20261217/T16_matched
echo "--- per_seed ---"; ls $O/per_seed/ 2>/dev/null
echo "--- queue gpu2 ---"; cat $O/logs/queue_gpu2.log 2>/dev/null
echo "--- trial log tail ---"; tail -4 $O/logs/t16_interp_full_s42.log 2>/dev/null
echo "--- procs ---"; ps aux | grep -E 't16_gate|t16_arm_queue|t16_runner' | grep -v grep | awk '{print $2, $12, $13, $14, $15}'
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- P1A progress ---"; ls /root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict/per_seed/ | grep -c p1a_full; ls /root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict/per_seed/ | grep -c p1a_no
