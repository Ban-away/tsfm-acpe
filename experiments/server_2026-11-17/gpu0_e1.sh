#!/bin/bash
while pgrep -f e5_synthetic > /dev/null 2>&1; do sleep 30; done
echo 'E5 done, starting E1' >> /root/autodl-tmp/gpu0_queue.log
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
/root/miniconda3/bin/python /root/autodl-tmp/e1_ds02.py > /root/autodl-tmp/logs_results/e1_ds02.log 2>&1
echo 'E1 done' >> /root/autodl-tmp/gpu0_queue.log
