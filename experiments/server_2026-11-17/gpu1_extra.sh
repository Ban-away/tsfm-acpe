#!/bin/bash
cd /root/autodl-tmp
export CUDA_VISIBLE_DEVICES=1
P=/root/miniconda3/bin/python
while [ ! -f logs_results/gpu1_chain_done.txt ]; do sleep 60; done
$P fd004_attribution_v2.py --seed 42 > logs_results/w2v2_fd004_s42.log 2>&1
$P fd004_attribution_v2.py --seed 789 > logs_results/w2v2_fd004_s789.log 2>&1
echo done > logs_results/gpu1_extra_done.txt
