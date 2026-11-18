#!/bin/bash
cd /root/autodl-tmp
export CUDA_VISIBLE_DEVICES=0
for arm in G6_concat G7_meanstd; do
  for seed in 42 123 456 789 2024; do
    /root/miniconda3/bin/python f2c_g6g7.py --dataset fd002 --arm $arm --seed $seed > logs_results/t1_${arm}_fd002_s${seed}.log 2>&1
  done
done
echo done > logs_results/gpu0_t1_done.txt
