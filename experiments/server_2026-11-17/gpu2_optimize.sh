#!/bin/bash
LOG=/root/autodl-tmp/gpu2_optimize.log
echo "=== GPU2 optimize queue: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python

# 1. TEP frozen (用tep_chronos_v2.py但加frozen)
echo ">>> TEP frozen" >> $LOG
# 修改tep_chronos_v2.py加frozen支持
sed -i 's/pipe.model.train()/pipe.model.train()\nFROZEN=True/' /root/autodl-tmp/tep_chronos_v2.py 2>/dev/null
CUDA_VISIBLE_DEVICES=2 $PY /root/autodl-tmp/tep_chronos_v2.py > /root/autodl-tmp/logs_results/tep_chronos_frozen.log 2>&1
echo "TEP frozen done: $(date)" >> $LOG

# 2. Zenodo per-turbine T1
echo ">>> Zenodo T1" >> $LOG
CUDA_VISIBLE_DEVICES=2 $PY /root/autodl-tmp/supplement_runner_v2.py --dataset zenodo_t1 --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 42 > /root/autodl-tmp/logs_results/sup_zenodo_t1.log 2>&1
echo "Zenodo T1 done: $(date)" >> $LOG

# 3. Zenodo per-turbine T2
echo ">>> Zenodo T2" >> $LOG
CUDA_VISIBLE_DEVICES=2 $PY /root/autodl-tmp/supplement_runner_v2.py --dataset zenodo_t2 --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 42 > /root/autodl-tmp/logs_results/sup_zenodo_t2.log 2>&1
echo "Zenodo T2 done: $(date)" >> $LOG

# 4. Zenodo per-turbine T3
echo ">>> Zenodo T3" >> $LOG
CUDA_VISIBLE_DEVICES=2 $PY /root/autodl-tmp/supplement_runner_v2.py --dataset zenodo_t3 --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 42 > /root/autodl-tmp/logs_results/sup_zenodo_t3.log 2>&1
echo "Zenodo T3 done: $(date)" >> $LOG

echo "=== GPU2 ALL DONE: $(date) ===" >> $LOG
