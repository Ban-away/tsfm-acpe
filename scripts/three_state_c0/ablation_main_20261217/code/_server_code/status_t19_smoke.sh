#!/bin/bash
date '+%F %T'
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- t19 procs (pid cpu% mem% time) ---"
ps aux | grep t19_runner | grep -v grep | awk '{print $2, $3, $4, $10}'
S=/root/autodl-tmp/code/runs/ablation_main_20261217/T19_smoke
echo "--- smoke outputs ---"
ls $S/per_seed/ $S/checkpoints/ 2>/dev/null
