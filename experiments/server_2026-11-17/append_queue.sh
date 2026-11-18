#!/bin/bash
LOG=/root/autodl-tmp/append_queue.log
echo "=== Append queue: $(date) ===" >> $LOG
while pgrep -f fix_queue.sh > /dev/null 2>&1; do sleep 30; done
echo "Fix queue done: $(date)" >> $LOG
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python

echo ">>> E1-DS02" >> $LOG
$PY /root/autodl-tmp/e1_ds02.py > /root/autodl-tmp/logs_results/e1_ds02.log 2>&1
echo "E1-DS02 done: $(date)" >> $LOG

echo ">>> E4 recall" >> $LOG
$PY /root/autodl-tmp/e4_recall.py > /root/autodl-tmp/logs_results/e4_recall.log 2>&1
echo "E4 done: $(date)" >> $LOG

echo ">>> E2 DS04" >> $LOG
$PY "/root/autodl-tmp/code/experiments/supplement/E2_跨失效模式迁移/e2_transfer.py" --train_ds DS04 --test_ds DS02 --seed 42 --gpu 0 > "/root/autodl-tmp/logs_results/E2_跨失效模式迁移/e2_DS04_to_DS02_seed42.log" 2>&1
echo "E2 done: $(date)" >> $LOG

echo "=== ALL APPEND DONE: $(date) ===" >> $LOG
