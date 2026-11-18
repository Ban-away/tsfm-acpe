#!/bin/bash
LOG=/root/autodl-tmp/cnnae_fair.log
echo "=== CNN-AE fair queue: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export CUDA_VISIBLE_DEVICES=2
PY=/root/miniconda3/bin/python
while pgrep -f "e6_tsb_ad.py --gpu 2" > /dev/null; do sleep 60; done
echo ">>> E6 gpu2 done, starting CNN-AE fair: $(date)" >> $LOG
$PY /root/autodl-tmp/cnn_ae_fair.py > /root/autodl-tmp/logs_results/cnn_ae_fair.log 2>&1
echo "=== CNN-AE fair DONE: $(date) ===" >> $LOG
