#!/bin/bash
date '+%F %T'
R=/root/autodl-tmp/code/runs/ablation_main_20261217
echo "--- G5 per_seed ---"; ls $R/G5_cross_dataset/per_seed/ 2>/dev/null
echo "--- G5 queue ---"; tail -8 $R/G5_cross_dataset/logs/queue_gpu1.log 2>/dev/null
echo "--- G6 terminal count ---"; ls $R/G6_unseen_conditions/per_seed/ 2>/dev/null | wc -l
echo "--- G6 per_seed list ---"; ls $R/G6_unseen_conditions/per_seed/ 2>/dev/null
echo "--- G6 queues tail ---"; tail -4 $R/G6_unseen_conditions/logs/queue_gpu0.log; tail -4 $R/G6_unseen_conditions/logs/queue_gpu1.log
echo "--- disk ---"; df -h /root/autodl-tmp | tail -1
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- ckpt size ---"; du -sh $R/G6_unseen_conditions/checkpoints $R/G5_cross_dataset/checkpoints 2>/dev/null
