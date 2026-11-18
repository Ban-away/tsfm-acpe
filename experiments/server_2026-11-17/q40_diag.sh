#!/bin/bash
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=logs_results/q40.progress
echo "[$(date +%H:%M:%S)] q40 waiter armed (e5b m2 diag s123+s456)" > $L
while ! grep -q "q39 ALL DONE" logs_results/q39.progress 2>/dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] q39 done -> run diag on GPU0" >> $L
CUDA_VISIBLE_DEVICES=0 $P verify0_e5b_m2_diag.py --arm m2 --seed 123 --seed2 456 > logs_results/verify0_e5b_m2_diag.log 2>&1
echo "[$(date +%H:%M:%S)] diag rc=$?" >> $L
echo "[$(date +%H:%M:%S)] q40 ALL DONE" >> $L
