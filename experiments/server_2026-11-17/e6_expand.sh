#!/bin/bash
LOG=/root/autodl-tmp/e6_expand.log
echo "=== E6 expand: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
E6_SCRIPT="/root/autodl-tmp/code/experiments/supplement/E6_TSB_AD对标/e6_tsb_ad.py"

while true; do
    UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader -i 1 2>/dev/null | tr -d ' %')
    if [ "$UTIL" -lt 10 ]; then break; fi
    sleep 30
done
echo "GPU1 free, starting E6 expansion" >> $LOG

for OFF in $(seq 65 5 100); do
    echo ">>> E6 offset=$OFF" >> $LOG
    CUDA_VISIBLE_DEVICES=1 $PY "$E6_SCRIPT" --gpu 1 --seed 42 --max_files 5 --offset $OFF > /root/autodl-tmp/logs_results/e6_gpu1_off${OFF}.log 2>&1
    echo "E6 off$OFF done: $(date)" >> $LOG
done

echo "=== E6 ALL DONE: $(date) ===" >> $LOG
