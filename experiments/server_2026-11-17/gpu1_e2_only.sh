#!/bin/bash
cd /root/autodl-tmp
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for seed in 42 123 456 789 2024; do
  /root/miniconda3/bin/python aero_e12_v4.py --arm E2_nofcond --seed $seed > logs_results/aero_E2_nofcond_s${seed}.log 2>&1
done
echo done > logs_results/gpu1_aero_v4_done.txt
