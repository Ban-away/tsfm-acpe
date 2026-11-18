#!/bin/bash
LOG=/root/autodl-tmp/clean_gpu2.log
echo "=== clean queue 2: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
export CUDA_VISIBLE_DEVICES=2
for S in 42 123 456; do echo ">>> fd003 s$S $(date)" >> $LOG; $PY /root/autodl-tmp/clean_runner.py --dataset fd003 --W 60 --EP 200 --BS 32 --n_sensors 14 --seed $S > /root/autodl-tmp/logs_results/clean_fd003_s$S.log 2>&1; done
for S in 42 123; do echo ">>> zenodo_t2 s$S $(date)" >> $LOG; $PY /root/autodl-tmp/clean_runner.py --dataset zenodo_t2 --W 15 --EP 200 --BS 16 --n_sensors 8 --seed $S > /root/autodl-tmp/logs_results/clean_zt2_s$S.log 2>&1; done
echo "=== clean queue 2 ALL DONE: $(date) ===" >> $LOG
