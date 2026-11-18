#!/bin/bash
# q23a：GPU0 立即开跑（不等 E5）→ FD001/003 A 臂 + FDI A 臂
P=/root/miniconda3/bin/python
cd /root/autodl-tmp
echo "[$(date +%H:%M:%S)] q23a start on GPU0" >> logs_results/q23.progress
LOG=fd00xarmed_fd001_A_s42.log; CUDA_VISIBLE_DEVICES=0 $P fd00x_armed.py --dataset fd001 --arm A --seed 42 >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE fd001_A (exit $?)" >> logs_results/q23.progress
LOG=fd00xarmed_fd003_A_s42.log; CUDA_VISIBLE_DEVICES=0 $P fd00x_armed.py --dataset fd003 --arm A --seed 42 >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE fd003_A (exit $?)" >> logs_results/q23.progress
LOG=fdiarmed_A_s42.log;         CUDA_VISIBLE_DEVICES=0 $P fdi_armed.py --arm A --seed 42 >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE fdi_A (exit $?)" >> logs_results/q23.progress
echo "[$(date +%H:%M:%S)] q23a ALL DONE" >> logs_results/q23.progress
