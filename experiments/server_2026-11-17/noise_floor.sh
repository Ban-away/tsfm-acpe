#!/bin/bash
LOG=/root/autodl-tmp/noise_floor.log
echo "=== Noise floor: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
R=/root/autodl-tmp/opt_runner.py

# SKAB W=90 frozen s2024
echo ">>> SKAB W=90 frz s2024" >> $LOG
CUDA_VISIBLE_DEVICES=1 $PY $R --dataset skab --W 90 --EP 100 --BS 16 --n_sensors 8 --frozen --seed 2024 > /root/autodl-tmp/logs_results/opt_skab_w90_frz_s2024.log 2>&1
echo "s2024 done: $(date)" >> $LOG

# SKAB W=90 frozen s789
echo ">>> SKAB W=90 frz s789" >> $LOG
CUDA_VISIBLE_DEVICES=1 $PY $R --dataset skab --W 90 --EP 100 --BS 16 --n_sensors 8 --frozen --seed 789 > /root/autodl-tmp/logs_results/opt_skab_w90_frz_s789.log 2>&1
echo "s789 done: $(date)" >> $LOG

echo "=== Noise floor DONE: $(date) ===" >> $LOG
