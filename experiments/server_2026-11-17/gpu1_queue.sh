#!/bin/bash
echo '>>> Task 1/2 on GPU1: $(date)' >> /root/autodl-tmp/gpu1_queue.log
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/e4_recall.py > /root/autodl-tmp/logs_results/e4_recall.log 2>&1 &
wait
echo 'Task 1 done: $(date)' >> /root/autodl-tmp/gpu1_queue.log
echo '>>> Task 2/2 on GPU1: $(date)' >> /root/autodl-tmp/gpu1_queue.log
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python '/root/autodl-tmp/code/experiments/supplement/E2_跨失效模式迁移/e2_transfer.py' --train_ds DS04 --test_ds DS02 --seed 42 --gpu 1 > '/root/autodl-tmp/logs_results/E2_跨失效模式迁移/e2_DS04_to_DS02_seed42.log' 2>&1 &
wait
echo 'Task 2 done: $(date)' >> /root/autodl-tmp/gpu1_queue.log
echo 'GPU1 ALL DONE: $(date)' >> /root/autodl-tmp/gpu1_queue.log
