#!/bin/bash
LOG=/root/autodl-tmp/fix_queue.log
echo "=== Fix queue started: $(date) ===" >> $LOG
PY=/root/miniconda3/bin/python
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

echo ">>> E5 synthetic" >> $LOG
$PY /root/autodl-tmp/e5_synthetic.py > /root/autodl-tmp/logs_results/e5_synthetic.log 2>&1
echo "E5 done: $(date)" >> $LOG

echo ">>> E4 recall" >> $LOG
$PY /root/autodl-tmp/e4_recall.py > /root/autodl-tmp/logs_results/e4_recall.log 2>&1
echo "E4 done: $(date)" >> $LOG

echo ">>> Petrobras frozen" >> $LOG
$PY /root/autodl-tmp/petrobras_frozen.py > /root/autodl-tmp/logs_results/petrobras_frozen.log 2>&1
echo "Petrobras frozen done: $(date)" >> $LOG

echo "=== ALL FIX DONE: $(date) ===" >> $LOG
