#!/bin/bash
# C2 条件置换对照：D-shuf / D-const × 3 种子，GPU1 串行（协议 §6.3 C2，判据 D_shuf−D 与 D_const−D）
cd /root/autodl-tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for arm in D-shuf D-const; do
  for seed in 42 123 456; do
    echo "[$(date +%H:%M:%S)] start $arm s$seed" >> logs_results/v0queue13.progress
    CUDA_VISIBLE_DEVICES=1 /root/miniconda3/bin/python verify0_condnorm_ds02_fixed.py --arm $arm --seed $seed --norm global --tag _fixed99 > logs_results/v0fd_${arm}_s${seed}_fixed99.log 2>&1
    echo "[$(date +%H:%M:%S)] done $arm s$seed rc=$?" >> logs_results/v0queue13.progress
  done
done
echo QUEUE13_ALL_DONE >> logs_results/v0queue13.progress
