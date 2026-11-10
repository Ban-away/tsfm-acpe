#!/bin/bash
PY=/root/miniconda3/bin/python
E6="/root/autodl-tmp/code/experiments/supplement/E6_TSB_AD对标/e6_tsb_ad.py"
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

GPU=$1
OFFSET=$2
MAX=$3
echo "[$(date)] GPU${GPU}: TSB-AD offset=${OFFSET} max=${MAX}"
CUDA_VISIBLE_DEVICES=$GPU $PY "$E6" --gpu $GPU --offset $OFFSET --max_files $MAX --seed 42 > "/root/autodl-tmp/logs_results/E6_TSB_AD对标/e6_gpu${GPU}.log" 2>&1
echo "[$(date)] GPU${GPU} DONE"
