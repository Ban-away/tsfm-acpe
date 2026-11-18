#!/bin/bash
LOG=/root/autodl-tmp/gpu0_final2.log
echo "=== GPU0 final: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python

echo ">>> Zenodo T3 s123" >> $LOG
CUDA_VISIBLE_DEVICES=0 $PY /root/autodl-tmp/supplement_runner_v2.py --dataset zenodo_t3 --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 123 > /root/autodl-tmp/logs_results/zenodo_t3_s123.log 2>&1
echo "Zenodo T3 s123 done: $(date)" >> $LOG

echo ">>> HAI s123" >> $LOG
CUDA_VISIBLE_DEVICES=0 $PY /root/autodl-tmp/opt_runner_v3.py --dataset hai --W 30 --EP 200 --BS 32 --n_sensors 14 --seed 123 > /root/autodl-tmp/logs_results/hai_s123.log 2>&1
echo "HAI s123 done: $(date)" >> $LOG

echo ">>> Zenodo T3 s456" >> $LOG
CUDA_VISIBLE_DEVICES=0 $PY /root/autodl-tmp/supplement_runner_v2.py --dataset zenodo_t3 --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 456 > /root/autodl-tmp/logs_results/zenodo_t3_s456.log 2>&1
echo "Zenodo T3 s456 done: $(date)" >> $LOG

echo ">>> Zenodo T2 s456" >> $LOG
CUDA_VISIBLE_DEVICES=0 $PY /root/autodl-tmp/supplement_runner_v2.py --dataset zenodo_t2 --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 456 > /root/autodl-tmp/logs_results/zenodo_t2_s456.log 2>&1
echo "Zenodo T2 s456 done: $(date)" >> $LOG

echo "=== GPU0 ALL DONE: $(date) ===" >> $LOG
