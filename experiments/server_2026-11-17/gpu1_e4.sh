#!/bin/bash
while pgrep -f 'e2_transfer.*DS04' > /dev/null 2>&1; do sleep 30; done
echo 'E2 done, starting E4' >> /root/autodl-tmp/gpu1_queue.log
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
/root/miniconda3/bin/python /root/autodl-tmp/e4_recall.py > /root/autodl-tmp/logs_results/e4_recall.log 2>&1
echo 'E4 done' >> /root/autodl-tmp/gpu1_queue.log
