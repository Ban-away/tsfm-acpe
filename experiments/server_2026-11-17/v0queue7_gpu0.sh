#!/bin/bash
cd /root/autodl-tmp
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /root/miniconda3/bin/python verify0_condnorm_main.py --dataset fd004 --arm G5_freq --seed 456 --norm cond > logs_results/v0_fd004_G5_s456_cond.log 2>&1
echo FINISHED > logs_results/v0queue7_gpu0_done.txt
