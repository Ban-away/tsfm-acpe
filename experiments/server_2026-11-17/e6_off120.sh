#!/bin/bash
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=2
E6_DIR=$(find /root/autodl-tmp/code/experiments/supplement -maxdepth 1 -type d -name "E6*" | head -1)
/root/miniconda3/bin/python "$E6_DIR/e6_tsb_ad.py" --gpu 2 --seed 42 --max_files 5 --offset 120 > /root/autodl-tmp/logs_results/e6_gpu2_off120.log 2>&1
echo done > /root/autodl-tmp/e6_off120.done
