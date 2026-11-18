#!/bin/bash
# FD00x 三臂对照：FD004 优先（失败案例），D/B 各4种子；FD002 随后；A 交叉校验殿后
cd /root/autodl-tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() {
  echo "[$(date +%H:%M:%S)] start $1 $2 s$3" >> logs_results/v0queue15.progress
  /root/miniconda3/bin/python fd00x_armed.py --dataset $1 --arm $2 --seed $3 > logs_results/fd00xarmed_${1}_${2}_s${3}.log 2>&1
  echo "[$(date +%H:%M:%S)] done $1 $2 s$3 rc=$?" >> logs_results/v0queue15.progress
}
for s in 42 123 456 789; do run fd004 D $s; done
for s in 42 123 456 789; do run fd004 B $s; done
for s in 42 123 456 789; do run fd002 D $s; done
for s in 42 123 456 789; do run fd002 B $s; done
for s in 42 123 456 789; do run fd004 A $s; done
echo QUEUE15_ALL_DONE >> logs_results/v0queue15.progress
