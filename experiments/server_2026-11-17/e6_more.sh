#!/bin/bash
LOG=/root/autodl-tmp/e6_more.log
echo "=== E6 more: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
E6_DIR=$(find /root/autodl-tmp/code/experiments/supplement/E6* -type d 2>/dev/null | head -1)

for GPU in 2 3; do
  for OFF in $(seq $((GPU==2 ? 65 : 85)) $((GPU==2 ? 84 : 104))); do
    if [ $OFF -le 195 ]; then
      echo ">>> E6 GPU${GPU} offset=${OFF}" >> $LOG
      CUDA_VISIBLE_DEVICES=${GPU} $PY "$E6_DIR/e6_tsb_ad.py" --gpu ${GPU} --seed 42 --max_files 5 --offset $OFF > /root/autodl-tmp/logs_results/e6_gpu${GPU}_off${OFF}.log 2>&1
      echo "E6 off$OFF done" >> $LOG
    fi
  done
done
echo "=== E6 more ALL DONE: $(date) ===" >> $LOG
