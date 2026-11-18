#!/bin/bash
cd /root/autodl-tmp
# C3 前置：跑一次带权重的 D 臂（GPU1，等 B 臂队列结束），供稳态偏移注入探针复用
while [ ! -f logs_results/v0queue11_gpu1_done.txt ]; do sleep 60; done
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /root/miniconda3/bin/python verify0_condnorm_ds02_ckpt.py --arm D --seed 42 --norm global --tag _fixed99_ck --save_ckpt > logs_results/v0fd_D_s42_fixed99_ck.log 2>&1
echo FINISHED > logs_results/v0queue12_gpu1_done.txt
