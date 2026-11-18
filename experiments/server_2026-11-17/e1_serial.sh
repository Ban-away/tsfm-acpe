#!/bin/bash
for ARM in a b c; do
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python "/root/autodl-tmp/code/experiments/supplement/E1_清洗增益/e1_cleaning.py" --arm $ARM --gpu 0 --seed 42 > "/root/autodl-tmp/logs_results/E1_清洗增益/e1_arm_$ARM.log" 2>&1
  echo arm_$ARM_done >> /root/autodl-tmp/logs_results/E1_清洗增益/e1_serial.log
done
echo all_done >> /root/autodl-tmp/logs_results/E1_清洗增益/e1_serial.log
