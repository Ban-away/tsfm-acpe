#!/bin/bash
cd /root/autodl-tmp
for s in 42 123 456 789 2024; do
  CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /root/miniconda3/bin/python verify0_condnorm_ds02_fixed.py --arm D --seed $s --norm global --tag _fixed99 > logs_results/v0fd_D_s${s}_fixed99.log 2>&1
done
echo FINISHED > logs_results/v0queue8_gpu0_done.txt
