#!/bin/bash
cd /root/autodl-tmp
# C0：补齐 B 臂 fixed99 口径（等 GPU0 上 D 臂队列跑完，不抢占）
while [ ! -f logs_results/v0queue8_gpu0_done.txt ]; do sleep 60; done
for s in 42 123 456; do
  CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /root/miniconda3/bin/python verify0_condnorm_ds02_fixed.py --arm B --seed $s --norm global --tag _fixed99 > logs_results/v0fd_B_s${s}_fixed99.log 2>&1
done
echo FINISHED > logs_results/v0queue10_gpu0_done.txt
