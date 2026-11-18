#!/bin/bash
LOG=/root/autodl-tmp/e6_final_gpu1.log
echo "=== E6 final gpu1: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=1
PY=/root/miniconda3/bin/python
E6_DIR=$(find /root/autodl-tmp/code/experiments/supplement -maxdepth 1 -type d -name "E6*" | head -1)
while pgrep -f "clean_runner.py --dataset hai_2204" > /dev/null; do sleep 30; done
$PY /root/autodl-tmp/clean_runner.py --dataset hai_2103 --W 30 --EP 200 --BS 32 --n_sensors 14 --seed 123 > /root/autodl-tmp/logs_results/clean_hai2103_s123.log 2>&1
echo ">>> hai_2103 s123 done $(date)" >> $LOG
for OFF in $(seq 185 5 195); do
    echo ">>> E6 offset=$OFF $(date)" >> $LOG
    $PY "$E6_DIR/e6_tsb_ad.py" --gpu 1 --seed 42 --max_files 5 --offset $OFF > /root/autodl-tmp/logs_results/e6_gpu1_off${OFF}.log 2>&1
    echo "E6 off$OFF done: $(date)" >> $LOG
done
echo "=== E6 final gpu1 ALL DONE: $(date) ===" >> $LOG
