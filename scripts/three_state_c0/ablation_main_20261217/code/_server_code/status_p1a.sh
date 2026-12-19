#!/bin/bash
date '+%F %T'
O=/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict
echo "--- queue gpu2 ---"; cat $O/logs/queue_gpu2.log 2>/dev/null
echo "--- per_seed ---"; ls $O/per_seed/ 2>/dev/null
echo "--- queues 0/1 ---"; tail -2 $O/logs/queue_gpu0.log; tail -2 $O/logs/queue_gpu1.log
echo "--- procs ---"; ps aux | grep -E 'p1a_cnnae|p0_ncm|p1a_chronos_gate|p1a_autofinish' | grep -v grep | awk '{print $2, $12, $13, $14, $15}'
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- cnnae logs tail ---"; for s in 123 456 789 2024; do echo "[s$s] $(tail -1 $O/logs/p1a_cnnae_s$s.log 2>/dev/null)"; done
