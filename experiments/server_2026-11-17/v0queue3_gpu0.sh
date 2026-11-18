#!/bin/bash
cd /root/autodl-tmp
while [ ! -f logs_results/v0queue2_gpu0_done.txt ]; do sleep 20; done
sleep 10
CUDA_VISIBLE_DEVICES=0 /root/miniconda3/bin/python verify0_condnorm_ds02.py --arm D --seed 42 --norm cond > logs_results/v0ds02_D_s42_cond.log 2>&1
echo FINISHED > logs_results/v0queue3_gpu0_done.txt
