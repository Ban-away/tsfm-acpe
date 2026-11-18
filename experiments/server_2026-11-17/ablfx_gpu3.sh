#!/bin/bash
LOG=/root/autodl-tmp/ablation_fixed.log
echo "=== ablation fixed queue: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
while pgrep -f "e6_tsb_ad.py --gpu 3" > /dev/null; do sleep 60; done
export CUDA_VISIBLE_DEVICES=3
$PY /root/autodl-tmp/ablation_fixed.py --mode random_init --seed 42 > /root/autodl-tmp/logs_results/ablfx_random_init_s42.log 2>&1
echo ">>> random_init s42 done $(date)" >> $LOG
$PY /root/autodl-tmp/ablation_fixed.py --mode random_init --seed 123 > /root/autodl-tmp/logs_results/ablfx_random_init_s123.log 2>&1
echo ">>> random_init s123 done $(date)" >> $LOG
$PY /root/autodl-tmp/ablation_fixed.py --mode frozen_direct --seed 42 > /root/autodl-tmp/logs_results/ablfx_frozen_direct_s42.log 2>&1
echo ">>> frozen_direct s42 done $(date)" >> $LOG
$PY /root/autodl-tmp/ablation_fixed.py --mode frozen_direct --seed 123 > /root/autodl-tmp/logs_results/ablfx_frozen_direct_s123.log 2>&1
echo ">>> frozen_direct s123 done $(date)" >> $LOG
echo "=== ablation fixed 3 DONE: $(date) ===" >> $LOG
