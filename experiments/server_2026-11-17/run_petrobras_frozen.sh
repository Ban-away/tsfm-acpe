#!/bin/bash
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
/root/miniconda3/bin/python /root/autodl-tmp/petrobras_frozen.py > /root/autodl-tmp/logs_results/petrobras_frozen.log 2>&1
