#!/bin/bash
# v0queue16: DS02 D-const 消融补种子（s789/s2024），GPU0，等 D-const s456 退出后启动
cd /root/autodl-tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while kill -0 109352 2>/dev/null; do sleep 15; done
sleep 20
run() {
  echo "[$(date +%H:%M:%S)] start $1 s$2" >> logs_results/v0queue16.progress
  CUDA_VISIBLE_DEVICES=0 /root/miniconda3/bin/python verify0_condnorm_ds02_fixed.py --arm $1 --seed $2 --norm global --tag _fixed99 > logs_results/v0fd_${1}_s${2}_fixed99.log 2>&1
  echo "[$(date +%H:%M:%S)] done $1 s$2 rc=$?" >> logs_results/v0queue16.progress
}
run D-const 789
run D-const 2024
echo QUEUE16_ALL_DONE >> logs_results/v0queue16.progress
