#!/bin/bash
# v0queue17: DS02 D-shuf 补种子（s789/s2024），GPU1（空闲）
cd /root/autodl-tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() {
  echo "[$(date +%H:%M:%S)] start $1 s$2" >> logs_results/v0queue17.progress
  CUDA_VISIBLE_DEVICES=1 /root/miniconda3/bin/python verify0_condnorm_ds02_fixed.py --arm $1 --seed $2 --norm global --tag _fixed99 > logs_results/v0fd_${1}_s${2}_fixed99.log 2>&1
  echo "[$(date +%H:%M:%S)] done $1 s$2 rc=$?" >> logs_results/v0queue17.progress
}
run D-shuf 789
run D-shuf 2024
echo QUEUE17_ALL_DONE >> logs_results/v0queue17.progress
