#!/bin/bash
date '+%F %T'
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G6_unseen_conditions
echo "--- queues ---"; tail -3 $Q/logs/queue_gpu0.log; echo ---; tail -3 $Q/logs/queue_gpu1.log
echo "--- terminal ---"; ls $Q/per_seed/ | wc -l
echo "--- procs ---"
ps aux | grep -E 'g6_arm_queue|g6_interp_gate|g6_extrap_gate|g6_autofinish|p0_ncm' | grep -v grep | awk '{print $2, $11, $12, $13, $14, $15, $16, $17, $18, $19}'
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- active logs ---"
for t in g6_interp_scale_s789 g6_interp_scale_s2024 g6_extrap_scale_s2024 g6_extrap_shift_s42; do
  if [ -f "$Q/logs/$t.log" ] && [ ! -f "$Q/per_seed/$t.json" ] && [ ! -f "$Q/per_seed/$t.FAILED.json" ]; then
    echo "[$t] $(tail -c 150 "$Q/logs/$t.log" | tr '\n' ' ')"
  fi
done
