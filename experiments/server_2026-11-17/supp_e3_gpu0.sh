#!/bin/bash
LOG=/root/autodl-tmp/supp_e3_gpu0.log
echo "=== E3-D extra seeds: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
PY=/root/miniconda3/bin/python
E3_SCRIPT="/root/autodl-tmp/code/experiments/supplement/E3_工况处理四臂/e3_four_arm.py"
$PY "$E3_SCRIPT" --arm D --seed 789 > /root/autodl-tmp/logs_results/e3_D_film_seed789.log 2>&1
echo "D s789 done: $(date)" >> $LOG
$PY "$E3_SCRIPT" --arm D --seed 2024 > /root/autodl-tmp/logs_results/e3_D_film_seed2024.log 2>&1
echo "D s2024 done: $(date)" >> $LOG
echo "ALL DONE: $(date)" >> $LOG
