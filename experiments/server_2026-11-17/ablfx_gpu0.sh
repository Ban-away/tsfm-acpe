#!/bin/bash
LOG=/root/autodl-tmp/ablation_fixed.log
echo "=== ablation fixed queue: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
while pgrep -f "e6_tsb_ad.py --gpu 0" > /dev/null; do sleep 60; done
export CUDA_VISIBLE_DEVICES=0
$PY /root/autodl-tmp/ablation_fixed.py --mode full --seed 42 > /root/autodl-tmp/logs_results/ablfx_full_s42.log 2>&1
echo ">>> full s42 done $(date)" >> $LOG
$PY /root/autodl-tmp/ablation_fixed.py --mode full --seed 123 > /root/autodl-tmp/logs_results/ablfx_full_s123.log 2>&1
echo ">>> full s123 done $(date)" >> $LOG
$PY /root/autodl-tmp/ablation_fixed.py --mode restoreIN --seed 42 > /root/autodl-tmp/logs_results/ablfx_restoreIN_s42.log 2>&1
echo ">>> restoreIN s42 done $(date)" >> $LOG
$PY /root/autodl-tmp/ablation_fixed.py --mode restoreIN --seed 123 > /root/autodl-tmp/logs_results/ablfx_restoreIN_s123.log 2>&1
echo ">>> restoreIN s123 done $(date)" >> $LOG
echo "=== ablation fixed 0 DONE: $(date) ===" >> $LOG
