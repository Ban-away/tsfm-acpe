#!/bin/bash
cd /root/autodl-tmp
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 等主链完成(最长40分)
n=0
while [ ! -f logs_results/gpu0_aero_v4_done.txt ]; do
  sleep 30; n=$((n+1))
  if [ $n -gt 80 ]; then echo TIMEOUT > logs_results/gpu0_e1_fixup_done.txt; exit 1; fi
done
for seed in 42 123; do
  /root/miniconda3/bin/python aero_e12_v4.py --arm E1_film --seed $seed > logs_results/aero_E1_film_s${seed}.log 2>&1
done
echo done > logs_results/gpu0_e1_fixup_done.txt
