#!/bin/bash
LOG=/root/autodl-tmp/clean_gpu0.log
echo "=== clean queue 0: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
export CUDA_VISIBLE_DEVICES=0
while pgrep -f "clean_runner.py --dataset skab" > /dev/null; do sleep 10; done
for S in 123 456 789; do echo ">>> skab s$S $(date)" >> $LOG; $PY /root/autodl-tmp/clean_runner.py --dataset skab --W 90 --EP 100 --BS 32 --n_sensors 8 --seed $S > /root/autodl-tmp/logs_results/clean_skab_s$S.log 2>&1; done
for S in 42 123 456; do echo ">>> uci525_noco s$S $(date)" >> $LOG; $PY /root/autodl-tmp/clean_runner.py --dataset uci525_noco --W 60 --EP 200 --BS 32 --n_sensors 14 --seed $S > /root/autodl-tmp/logs_results/clean_uci525_s$S.log 2>&1; done
echo ">>> codlag s42 $(date)" >> $LOG; $PY /root/autodl-tmp/clean_runner.py --dataset codlag --W 30 --EP 200 --BS 32 --n_sensors 14 --seed 42 > /root/autodl-tmp/logs_results/clean_codlag_s42.log 2>&1
for S in 42 123 456; do echo ">>> fd001 s$S $(date)" >> $LOG; $PY /root/autodl-tmp/clean_runner.py --dataset fd001 --W 60 --EP 200 --BS 32 --n_sensors 14 --seed $S > /root/autodl-tmp/logs_results/clean_fd001_s$S.log 2>&1; done
echo "=== clean queue 0 ALL DONE: $(date) ===" >> $LOG
