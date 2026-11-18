#!/bin/bash
# GPU0 链：C16 EP80 a1 → E5 m2(裁剪修复) → FD002 A s789
P=/root/miniconda3/bin/python
cd /root/autodl-tmp
run(){ echo "[$(date +%H:%M:%S)] START $1" >> logs_results/q22_g0.progress; shift; "$@" >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE $1 (exit $?)" >> logs_results/q22_g0.progress; }
LOG=c4_a1_s42_ep80.log;      CUDA_VISIBLE_DEVICES=0 $P c4_arms.py --arm a1 --ep 80 --bs 8 --acc 4 --per-epoch 2048 --seed 42 --out /root/autodl-tmp/logs_results/c4_a1_s42_ep80.json >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE c16_ep80_a1 (exit $?)" >> logs_results/q22_g0.progress
LOG=e5_m2_clip_s42.log;      CUDA_VISIBLE_DEVICES=0 $P e5_arms.py --arm m2 --ep 40 --bs 16 --acc 2 --per-epoch 2048 --seed 42 >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE e5_m2_clip (exit $?)" >> logs_results/q22_g0.progress
LOG=fd00xarmed_fd002_A_s789.log; CUDA_VISIBLE_DEVICES=0 $P fd00x_armed.py --dataset fd002 --arm A --seed 789 >> logs_results/$LOG 2>&1; echo "[$(date +%H:%M:%S)] DONE fd002_A_s789 (exit $?)" >> logs_results/q22_g0.progress
echo "[$(date +%H:%M:%S)] GPU0 CHAIN ALL DONE" >> logs_results/q22_g0.progress
