#!/bin/bash
LOG=/root/autodl-tmp/supp_final_gpu1.log
echo "=== GPU1: FD001 s789: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=1
/root/miniconda3/bin/python /root/autodl-tmp/clean_runner.py --dataset fd001 --W 60 --EP 200 --BS 32 --n_sensors 14 --seed 789 > /root/autodl-tmp/logs_results/clean_fd001_s789.log 2>&1
echo "=== gpu1 ALL DONE: $(date) ===" >> $LOG
