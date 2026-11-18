#!/bin/bash
cd /root/autodl-tmp
export CUDA_VISIBLE_DEVICES=0
for seed in 42 123 456 789 2024; do
  /root/miniconda3/bin/python aero_e12.py --arm E1_film --seed $seed > logs_results/aero_E1_film_s${seed}.log 2>&1
done
echo done > logs_results/gpu0_aero_v2_done.txt
