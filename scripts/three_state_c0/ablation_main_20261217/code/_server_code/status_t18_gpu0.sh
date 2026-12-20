#!/bin/bash
O=/root/autodl-tmp/code/runs/ablation_main_20261217/T18_pointwise
date '+%F %T'
echo "--- queue gpu0 ---"; tail -2 $O/logs/queue_gpu0.log
echo "--- s456 log ---"; tail -c 200 $O/logs/t18_interp_scale_s456.log | tr '\n' ' '
echo
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- t18_runner procs ---"; ps aux | grep t18_runner | grep -v grep | wc -l
echo "--- terminal ---"; ls $O/per_seed/*.json | wc -l
