#!/bin/bash
# q29a GPU0：FDI A 补种子 4 个 → C12 next_ps s456/s2024
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=logs_results/q29a.progress
echo "[$(date +%H:%M:%S)] q29a start (GPU0)" >> $L

for s in 123 456 789 2024; do
  CUDA_VISIBLE_DEVICES=0 $P fdi_armed.py --arm A --seed $s \
      >> logs_results/fdiarmed_A_s${s}.log 2>&1
  echo "[$(date +%H:%M:%S)] DONE fdi_A_s${s} rc=$?" >> $L
done
echo "[$(date +%H:%M:%S)] fdi A block done" >> $L

for s in 456 2024; do
  CUDA_VISIBLE_DEVICES=0 $P c12_shortcut_break.py --mode next_ps --seed $s --ep 300 \
      > logs_results/c12_next_ps_s${s}.log 2>&1
  echo "[$(date +%H:%M:%S)] DONE c12_next_ps_s${s} rc=$?" >> $L
done
echo "[$(date +%H:%M:%S)] q29a ALL DONE" >> $L
