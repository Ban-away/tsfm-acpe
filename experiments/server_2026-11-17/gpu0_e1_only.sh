#!/bin/bash
cd /root/autodl-tmp
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for seed in 42 123 456 789 2024; do
  /root/miniconda3/bin/python aero_e12_v4.py --arm E1_film --seed $seed > logs_results/aero_E1_film_s${seed}.log 2>&1
done
echo done > logs_results/gpu0_aero_v4_done.txt
