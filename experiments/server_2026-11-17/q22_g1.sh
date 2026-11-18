#!/bin/bash
# GPU1 链：C16 EP80 a0 → C16 W=120 a0
P=/root/miniconda3/bin/python
cd /root/autodl-tmp
LOG=c4_a0_s42_ep80.log;      CUDA_VISIBLE_DEVICES=1 $P c4_arms.py --arm a0 --ep 80 --bs 8 --acc 4 --per-epoch 2048 --seed 42 --out /root/autodl-tmp/logs_results/c4_a0_s42_ep80.json >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE c16_ep80_a0 (exit $?)" >> logs_results/q22_g1.progress
LOG=c4_a0_s42_W120.log;      CUDA_VISIBLE_DEVICES=1 $P c4_arms.py --arm a0 --win 120 --str 60 --ep 40 --bs 8 --acc 4 --per-epoch 2048 --seed 42 --out /root/autodl-tmp/logs_results/c4_a0_s42_W120.json >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE c16_W120_a0 (exit $?)" >> logs_results/q22_g1.progress
echo "[$(date +%H:%M:%S)] GPU1 CHAIN ALL DONE" >> logs_results/q22_g1.progress
