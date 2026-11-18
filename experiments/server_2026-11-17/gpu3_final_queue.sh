#!/bin/bash
LOG=/root/autodl-tmp/gpu3_final_queue.log
echo "=== GPU3 final queue: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
R=/root/autodl-tmp/opt_runner.py
NR=/root/autodl-tmp/new_dataset_runner.py

# 1. SKAB W=60 seed=123 (多种子)
echo ">>> SKAB W=60 s123" >> $LOG
CUDA_VISIBLE_DEVICES=3 $PY $R --dataset skab --W 60 --EP 100 --BS 16 --n_sensors 8 --seed 123 > /root/autodl-tmp/logs_results/opt_skab_w60_s123.log 2>&1
echo "SKAB s123 done: $(date)" >> $LOG

# 2. SKAB W=60 seed=456
echo ">>> SKAB W=60 s456" >> $LOG
CUDA_VISIBLE_DEVICES=3 $PY $R --dataset skab --W 60 --EP 100 --BS 16 --n_sensors 8 --seed 456 > /root/autodl-tmp/logs_results/opt_skab_w60_s456.log 2>&1
echo "SKAB s456 done: $(date)" >> $LOG

# 3. C-MAPSS FD003
echo ">>> C-MAPss FD003" >> $LOG
CUDA_VISIBLE_DEVICES=3 $PY $NR --dataset cmapss --W 60 --EP 200 --BS 32 --n_sensors 14 --seed 42 > /root/autodl-tmp/logs_results/opt_cmapss_v2.log 2>&1
echo "C-MAPSS v2 done: $(date)" >> $LOG

# 4. Petrobras W=30 frozen seed=123
echo ">>> Petrobras frozen s123" >> $LOG
CUDA_VISIBLE_DEVICES=3 $PY $R --dataset petrobras --W 30 --EP 50 --BS 16 --n_sensors 14 --frozen --seed 123 > /root/autodl-tmp/logs_results/opt_petrobras_w30_frz_s123.log 2>&1
echo "Petrobras frz s123 done: $(date)" >> $LOG

echo "=== GPU3 ALL DONE: $(date) ===" >> $LOG
