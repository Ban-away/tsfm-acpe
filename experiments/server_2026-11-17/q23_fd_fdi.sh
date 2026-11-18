#!/bin/bash
# q23：等 q22 全部退出后 → FD001/003 (A/D s42) → FDI-Bench (A/D s42)
P=/root/miniconda3/bin/python
cd /root/autodl-tmp
# 等待 q22 训练进程全部退出
while pgrep -f 'python (c4_arms|e5_arms|fd00x_armed)' > /dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] q22 done, q23 start" >> logs_results/q23.progress
LOG=fd00xarmed_fd001_A_s42.log; CUDA_VISIBLE_DEVICES=0 $P fd00x_armed.py --dataset fd001 --arm A --seed 42 >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE fd001_A (exit $?)" >> logs_results/q23.progress
LOG=fd00xarmed_fd001_D_s42.log; CUDA_VISIBLE_DEVICES=0 $P fd00x_armed.py --dataset fd001 --arm D --seed 42 >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE fd001_D (exit $?)" >> logs_results/q23.progress
LOG=fd00xarmed_fd003_A_s42.log; CUDA_VISIBLE_DEVICES=0 $P fd00x_armed.py --dataset fd003 --arm A --seed 42 >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE fd003_A (exit $?)" >> logs_results/q23.progress
LOG=fd00xarmed_fd003_D_s42.log; CUDA_VISIBLE_DEVICES=0 $P fd00x_armed.py --dataset fd003 --arm D --seed 42 >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE fd003_D (exit $?)" >> logs_results/q23.progress
LOG=fdiarmed_A_s42.log;         CUDA_VISIBLE_DEVICES=0 $P fdi_armed.py --arm A --seed 42 >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE fdi_A (exit $?)" >> logs_results/q23.progress
LOG=fdiarmed_D_s42.log;         CUDA_VISIBLE_DEVICES=0 $P fdi_armed.py --arm D --seed 42 >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE fdi_D (exit $?)" >> logs_results/q23.progress
echo "[$(date +%H:%M:%S)] q23 ALL DONE" >> logs_results/q23.progress
