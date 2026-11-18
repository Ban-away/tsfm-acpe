#!/bin/bash
LOG=/root/autodl-tmp/gpu0_fix2.log
echo "=== GPU0 Fix2: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python

echo ">>> XJTU-SY v3" >> $LOG
CUDA_VISIBLE_DEVICES=0 $PY /root/autodl-tmp/xjtu_fft_v3.py > /root/autodl-tmp/logs_results/sup_xjtu_v3.log 2>&1
echo "XJTU done: $(date)" >> $LOG

echo ">>> Zenodo s123" >> $LOG
CUDA_VISIBLE_DEVICES=0 $PY /root/autodl-tmp/new_dataset_runner.py --dataset zenodo --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 123 > /root/autodl-tmp/logs_results/sup_zenodo_s123_v3.log 2>&1
echo "Zenodo s123 done: $(date)" >> $LOG

echo ">>> Zenodo s456" >> $LOG
CUDA_VISIBLE_DEVICES=0 $PY /root/autodl-tmp/new_dataset_runner.py --dataset zenodo --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 456 > /root/autodl-tmp/logs_results/sup_zenodo_s456_v3.log 2>&1
echo "Zenodo s456 done: $(date)" >> $LOG

echo "=== ALL DONE: $(date) ===" >> $LOG
