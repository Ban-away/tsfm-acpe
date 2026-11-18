#!/bin/bash
LOG=/root/autodl-tmp/e6_final_gpu2.log
echo "=== E6 final gpu2: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=2
PY=/root/miniconda3/bin/python
E6_DIR=$(find /root/autodl-tmp/code/experiments/supplement -maxdepth 1 -type d -name "E6*" | head -1)

for OFF in $(seq 105 5 130); do
    echo ">>> E6 offset=$OFF $(date)" >> $LOG
    $PY "$E6_DIR/e6_tsb_ad.py" --gpu 2 --seed 42 --max_files 5 --offset $OFF > /root/autodl-tmp/logs_results/e6_gpu2_off${OFF}.log 2>&1
    echo "E6 off$OFF done: $(date)" >> $LOG
done
echo "=== E6 final gpu2 ALL DONE: $(date) ===" >> $LOG
