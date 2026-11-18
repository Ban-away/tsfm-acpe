#!/bin/bash
# GPU1: fd002 G5 s123 -> fd004 G5 s42
cd /root/autodl-tmp
CUDA_VISIBLE_DEVICES=1 /root/miniconda3/bin/python verify0_condnorm_main.py --dataset fd002 --arm G5_freq --seed 123 --norm cond > logs_results/v0main_fd002_G5_s123_cond.log 2>&1
CUDA_VISIBLE_DEVICES=1 /root/miniconda3/bin/python verify0_condnorm_main.py --dataset fd004 --arm G5_freq --seed 42 --norm cond > logs_results/v0main_fd004_G5_s42_cond.log 2>&1
echo FINISHED > logs_results/v0queue_gpu1_done.txt
