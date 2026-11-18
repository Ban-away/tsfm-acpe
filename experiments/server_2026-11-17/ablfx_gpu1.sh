#!/bin/bash
LOG=/root/autodl-tmp/ablation_fixed.log
echo "=== ablation fixed queue: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
while pgrep -f "e6_tsb_ad.py --gpu 1" > /dev/null; do sleep 60; done
export CUDA_VISIBLE_DEVICES=1
$PY /root/autodl-tmp/ablation_fixed.py --mode noRecon --seed 42 > /root/autodl-tmp/logs_results/ablfx_noRecon_s42.log 2>&1
echo ">>> noRecon s42 done $(date)" >> $LOG
$PY /root/autodl-tmp/ablation_fixed.py --mode noRecon --seed 123 > /root/autodl-tmp/logs_results/ablfx_noRecon_s123.log 2>&1
echo ">>> noRecon s123 done $(date)" >> $LOG
$PY /root/autodl-tmp/ablation_fixed.py --mode noVAE --seed 42 > /root/autodl-tmp/logs_results/ablfx_noVAE_s42.log 2>&1
echo ">>> noVAE s42 done $(date)" >> $LOG
$PY /root/autodl-tmp/ablation_fixed.py --mode noVAE --seed 123 > /root/autodl-tmp/logs_results/ablfx_noVAE_s123.log 2>&1
echo ">>> noVAE s123 done $(date)" >> $LOG
echo "=== ablation fixed 1 DONE: $(date) ===" >> $LOG
