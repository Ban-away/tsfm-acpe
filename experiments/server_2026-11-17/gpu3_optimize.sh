#!/bin/bash
LOG=/root/autodl-tmp/gpu3_optimize.log
echo "=== GPU3 optimize queue: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python

# 1. HAI 21.03 5000窗口 EP=200
echo ">>> HAI 21.03 optimized" >> $LOG
CUDA_VISIBLE_DEVICES=3 $PY /root/autodl-tmp/supplement_runner_v2.py --dataset hai_2103 --W 30 --EP 200 --BS 32 --n_sensors 14 --seed 42 > /root/autodl-tmp/logs_results/sup_hai_2103_v2.log 2>&1
echo "HAI 21.03 done: $(date)" >> $LOG

# 2. HAI 20.07 5000窗口 EP=200
echo ">>> HAI 20.07 optimized" >> $LOG
CUDA_VISIBLE_DEVICES=3 $PY /root/autodl-tmp/supplement_runner_v2.py --dataset hai_2007 --W 30 --EP 200 --BS 32 --n_sensors 14 --seed 42 > /root/autodl-tmp/logs_results/sup_hai_2007_v2.log 2>&1
echo "HAI 20.07 done: $(date)" >> $LOG

echo "=== GPU3 ALL DONE: $(date) ===" >> $LOG
