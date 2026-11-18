#!/bin/bash
LOG=/root/autodl-tmp/supp_final_gpu0.log
echo "=== GPU0: SKAB frozen 4种子: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
for S in 42 123 456 789; do echo ">>> skab frz s$S" >> $LOG; /root/miniconda3/bin/python /root/autodl-tmp/clean_runner.py --dataset skab --W 90 --EP 100 --BS 32 --n_sensors 8 --seed $S --frozen > /root/autodl-tmp/logs_results/clean_skab_frz_s$S.log 2>&1; done
echo "=== gpu0 ALL DONE: $(date) ===" >> $LOG
