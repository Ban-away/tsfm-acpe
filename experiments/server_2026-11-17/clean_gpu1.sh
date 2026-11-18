#!/bin/bash
LOG=/root/autodl-tmp/clean_gpu1.log
echo "=== clean queue 1: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
export CUDA_VISIBLE_DEVICES=1
for S in 42 123 456; do echo ">>> fd002 s$S $(date)" >> $LOG; $PY /root/autodl-tmp/clean_runner.py --dataset fd002 --W 30 --EP 200 --BS 16 --n_sensors 7 --seed $S > /root/autodl-tmp/logs_results/clean_fd002_s$S.log 2>&1; done
for S in 42 123; do echo ">>> zenodo_t1 s$S $(date)" >> $LOG; $PY /root/autodl-tmp/clean_runner.py --dataset zenodo_t1 --W 30 --EP 200 --BS 16 --n_sensors 8 --seed $S > /root/autodl-tmp/logs_results/clean_zt1_s$S.log 2>&1; done
echo "=== clean queue 1 ALL DONE: $(date) ===" >> $LOG
