#!/bin/bash
cd /root/autodl-tmp
# C0：B 臂 fixed99 后两 seed（等 GPU1 上 A 臂队列跑完）
while [ ! -f logs_results/v0queue9_gpu1_done.txt ]; do sleep 60; done
for s in 789 2024; do
  CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /root/miniconda3/bin/python verify0_condnorm_ds02_fixed.py --arm B --seed $s --norm global --tag _fixed99 > logs_results/v0fd_B_s${s}_fixed99.log 2>&1
done
echo FINISHED > logs_results/v0queue11_gpu1_done.txt
