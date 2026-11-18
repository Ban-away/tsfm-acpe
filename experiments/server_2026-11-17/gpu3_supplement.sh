#!/bin/bash
LOG=/root/autodl-tmp/gpu3_supplement.log
echo "=== GPU3 supplement: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python

echo ">>> Zenodo T1 W=30" >> $LOG
CUDA_VISIBLE_DEVICES=3 $PY /root/autodl-tmp/supplement_runner_v2.py --dataset zenodo_t1 --W 30 --EP 200 --BS 16 --n_sensors 8 --seed 42 > /root/autodl-tmp/logs_results/sup_zenodo_t1_w30.log 2>&1
echo "Zenodo T1 W=30 done: $(date)" >> $LOG

echo ">>> GT-SysID" >> $LOG
CUDA_VISIBLE_DEVICES=3 $PY /root/autodl-tmp/gt_sysid.py > /root/autodl-tmp/logs_results/sup_gt_sysid.log 2>&1
echo "GT-SysID done: $(date)" >> $LOG

echo ">>> E6 offset=35-60" >> $LOG
E6_DIR=$(find /root/autodl-tmp/code/experiments/supplement/E6* -type d 2>/dev/null | head -1)
for OFF in 35 40 45 50 55 60; do
  CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/root/autodl-tmp/code/src $PY "$E6_DIR/e6_tsb_ad.py" --gpu 3 --seed 42 --max_files 5 --offset $OFF > /root/autodl-tmp/logs_results/e6_gpu3_off${OFF}.log 2>&1
  echo "E6 off$OFF done" >> $LOG
done

echo "=== GPU3 ALL DONE: $(date) ===" >> $LOG
