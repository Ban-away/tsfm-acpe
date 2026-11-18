#!/bin/bash
# GPU0: fd004 G1 s123 -> fd002 G1 s123
cd /root/autodl-tmp
CUDA_VISIBLE_DEVICES=0 /root/miniconda3/bin/python verify0_condnorm_main.py --dataset fd004 --arm G1_mean --seed 123 --norm cond > logs_results/v0main_fd004_G1_s123_cond.log 2>&1
CUDA_VISIBLE_DEVICES=0 /root/miniconda3/bin/python verify0_condnorm_main.py --dataset fd002 --arm G1_mean --seed 123 --norm cond > logs_results/v0main_fd002_G1_s123_cond.log 2>&1
echo FINISHED > logs_results/v0queue_gpu0_done.txt
