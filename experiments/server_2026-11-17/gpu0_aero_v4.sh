#!/bin/bash
cd /root/autodl-tmp
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rm -f aero_features.pt
/root/miniconda3/bin/python aero_e12_v4.py --arm cache > logs_results/aero_cache.log 2>&1
if [ ! -f aero_features.pt ]; then echo CACHE_FAIL > logs_results/gpu0_aero_v4_done.txt; exit 1; fi
for seed in 42 123 456 789 2024; do
  /root/miniconda3/bin/python aero_e12_v4.py --arm E1_film --seed $seed > logs_results/aero_E1_film_s${seed}.log 2>&1
done
echo done > logs_results/gpu0_aero_v4_done.txt
