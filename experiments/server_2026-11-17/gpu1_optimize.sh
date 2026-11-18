#!/bin/bash
LOG=/root/autodl-tmp/gpu1_optimize.log
echo "=== GPU1 optimize queue: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python

# 1. UCI525 s123
echo ">>> UCI525 s123" >> $LOG
CUDA_VISIBLE_DEVICES=1 $PY /root/autodl-tmp/supplement_runner_v2.py --dataset uci525 --W 60 --EP 200 --BS 32 --n_sensors 11 --seed 123 > /root/autodl-tmp/logs_results/sup_uci525_s123.log 2>&1
echo "UCI525 s123 done: $(date)" >> $LOG

# 2. UCI525 s456
echo ">>> UCI525 s456" >> $LOG
CUDA_VISIBLE_DEVICES=1 $PY /root/autodl-tmp/supplement_runner_v2.py --dataset uci525 --W 60 --EP 200 --BS 32 --n_sensors 11 --seed 456 > /root/autodl-tmp/logs_results/sup_uci525_s456.log 2>&1
echo "UCI525 s456 done: $(date)" >> $LOG

# 3. C-MAPSS FD003 s123
echo ">>> C-MAPSS FD003 s123" >> $LOG
CUDA_VISIBLE_DEVICES=1 $PY /root/autodl-tmp/supplement_runner_v2.py --dataset cmapss_fd003 --W 60 --EP 200 --BS 32 --n_sensors 14 --seed 123 > /root/autodl-tmp/logs_results/sup_cmapss_fd003_s123.log 2>&1
echo "FD003 s123 done: $(date)" >> $LOG

# 4. C-MAPSS FD003 s456
echo ">>> C-MAPSS FD003 s456" >> $LOG
CUDA_VISIBLE_DEVICES=1 $PY /root/autodl-tmp/supplement_runner_v2.py --dataset cmapss_fd003 --W 60 --EP 200 --BS 32 --n_sensors 14 --seed 456 > /root/autodl-tmp/logs_results/sup_cmapss_fd003_s456.log 2>&1
echo "FD003 s456 done: $(date)" >> $LOG

echo "=== GPU1 ALL DONE: $(date) ===" >> $LOG
