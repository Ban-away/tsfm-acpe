#!/bin/bash
LOG=/root/autodl-tmp/gpu3_search.log
echo "=== GPU3 config search: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
NR=/root/autodl-tmp/new_dataset_runner.py
SR=/root/autodl-tmp/supplement_runner_v2.py

# FD001 W=30 (用new_dataset_runner，因为它有load_cmapss加载FD001)
echo ">>> FD001 W=30" >> $LOG
CUDA_VISIBLE_DEVICES=3 $PY $NR --dataset cmapss --W 30 --EP 200 --BS 32 --n_sensors 14 --seed 42 > /root/autodl-tmp/logs_results/sup_fd001_w30.log 2>&1
echo "FD001 W=30 done: $(date)" >> $LOG

# FD003 W=30 (用supplement_runner_v2)
echo ">>> FD003 W=30" >> $LOG
CUDA_VISIBLE_DEVICES=3 $PY $SR --dataset cmapss_fd003 --W 30 --EP 200 --BS 32 --n_sensors 14 --seed 42 > /root/autodl-tmp/logs_results/sup_fd003_w30.log 2>&1
echo "FD003 W=30 done: $(date)" >> $LOG

# CODLAG W=60
echo ">>> CODLAG W=60" >> $LOG
CUDA_VISIBLE_DEVICES=3 $PY $NR --dataset codlag --W 60 --EP 200 --BS 16 --n_sensors 14 --seed 42 > /root/autodl-tmp/logs_results/sup_codlag_w60.log 2>&1
echo "CODLAG W=60 done: $(date)" >> $LOG

# Zenodo W=30
echo ">>> Zenodo W=30" >> $LOG
CUDA_VISIBLE_DEVICES=3 $PY $NR --dataset zenodo --W 30 --EP 200 --BS 16 --n_sensors 8 --seed 42 > /root/autodl-tmp/logs_results/sup_zenodo_w30.log 2>&1
echo "Zenodo W=30 done: $(date)" >> $LOG

echo "=== GPU3 ALL DONE: $(date) ===" >> $LOG
