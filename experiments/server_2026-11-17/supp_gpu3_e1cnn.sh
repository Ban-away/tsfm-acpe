#!/bin/bash
LOG=/root/autodl-tmp/supp_gpu3_e1cnn.log
echo "=== E1 Chronos + CNN-AE extra: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=3
PY=/root/miniconda3/bin/python
for MODE in raw sigma3 quantile; do
    echo ">>> e1_chronos $MODE s42: $(date)" >> $LOG
    $PY /root/autodl-tmp/e1_chronos.py --clean_mode $MODE --seed 42 > /root/autodl-tmp/logs_results/e1_chronos_${MODE}_s42.log 2>&1
done
echo "E1 Chronos done: $(date)" >> $LOG
$PY /root/autodl-tmp/cnn_ae_single.py 789 > /root/autodl-tmp/logs_results/cnn_fair_s789.log 2>&1
echo "CNN s789 done: $(date)" >> $LOG
$PY /root/autodl-tmp/cnn_ae_single.py 2024 > /root/autodl-tmp/logs_results/cnn_fair_s2024.log 2>&1
echo "CNN s2024 done: $(date)" >> $LOG
echo "ALL DONE: $(date)" >> $LOG
