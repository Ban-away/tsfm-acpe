#!/bin/bash
# q29b GPU1：FDI D 补种子 4 个 → C12 next_ps s789 → C12 next s789
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=logs_results/q29b.progress
echo "[$(date +%H:%M:%S)] q29b start (GPU1)" >> $L

for s in 123 456 789 2024; do
  CUDA_VISIBLE_DEVICES=1 $P fdi_armed.py --arm D --seed $s \
      >> logs_results/fdiarmed_D_s${s}.log 2>&1
  echo "[$(date +%H:%M:%S)] DONE fdi_D_s${s} rc=$?" >> $L
done
echo "[$(date +%H:%M:%S)] fdi D block done" >> $L

CUDA_VISIBLE_DEVICES=1 $P c12_shortcut_break.py --mode next_ps --seed 789 --ep 300 \
    > logs_results/c12_next_ps_s789.log 2>&1
echo "[$(date +%H:%M:%S)] DONE c12_next_ps_s789 rc=$?" >> $L

CUDA_VISIBLE_DEVICES=1 $P c12_shortcut_break.py --mode next --seed 789 --ep 300 \
    > logs_results/c12_next_s789.log 2>&1
echo "[$(date +%H:%M:%S)] DONE c12_next_s789 rc=$?" >> $L
echo "[$(date +%H:%M:%S)] q29b ALL DONE" >> $L
