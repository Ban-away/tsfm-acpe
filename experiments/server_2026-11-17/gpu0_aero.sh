#!/bin/bash
cd /root/autodl-tmp
P=/root/miniconda3/bin/python
# 等F2c完成
while [ ! -f logs_results/gpu0_f2c_done.txt ]; do sleep 60; done
export CUDA_VISIBLE_DEVICES=0
for arm in E1_film E2_nofcond; do
  for seed in 42 123 456; do
    $P aero_e12.py --arm $arm --seed $seed > logs_results/aero_${arm}_s${seed}.log 2>&1
  done
done
echo done > logs_results/gpu0_aero_done.txt
