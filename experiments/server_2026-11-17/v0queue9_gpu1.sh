#!/bin/bash
cd /root/autodl-tmp
for s in 42 123 456 789 2024; do
  CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /root/miniconda3/bin/python verify0_condnorm_ds02_fixed.py --arm A --seed $s --norm global --bs 32 --acc 2 --tag _fixed99 > logs_results/v0fd_A_s${s}_fixed99.log 2>&1
done
echo FINISHED > logs_results/v0queue9_gpu1_done.txt
