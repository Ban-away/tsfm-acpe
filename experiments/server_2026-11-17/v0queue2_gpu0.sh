#!/bin/bash
cd /root/autodl-tmp
CUDA_VISIBLE_DEVICES=0 /root/miniconda3/bin/python verify0_condnorm_main.py --dataset fd004 --arm G1_mean --seed 456 --norm cond > logs_results/v0main_fd004_G1_s456_cond.log 2>&1
CUDA_VISIBLE_DEVICES=0 /root/miniconda3/bin/python verify0_condnorm_main.py --dataset fd004 --arm G5_freq --seed 123 --norm cond > logs_results/v0main_fd004_G5_s123_cond.log 2>&1
echo FINISHED > logs_results/v0queue2_gpu0_done.txt
