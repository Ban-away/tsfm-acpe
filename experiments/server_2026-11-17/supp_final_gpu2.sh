#!/bin/bash
LOG=/root/autodl-tmp/supp_final_gpu2.log
echo "=== GPU2: FD002+FD004 s789: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=2
/root/miniconda3/bin/python /root/autodl-tmp/clean_runner.py --dataset fd002 --W 30 --EP 200 --BS 16 --n_sensors 7 --seed 789 > /root/autodl-tmp/logs_results/clean_fd002_s789.log 2>&1; /root/miniconda3/bin/python /root/autodl-tmp/clean_runner.py --dataset fd004 --W 30 --EP 200 --BS 16 --n_sensors 7 --seed 789 > /root/autodl-tmp/logs_results/clean_fd004_s789.log 2>&1
echo "=== gpu2 ALL DONE: $(date) ===" >> $LOG
