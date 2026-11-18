#!/bin/bash
cd /root/autodl-tmp
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /root/miniconda3/bin/python verify0_condnorm_ds02.py --arm A --seed 42 --norm cond --bs 32 --acc 2 > logs_results/v0ds02_A_s42_cond_bs32.log 2>&1
touch logs_results/v0q4_A_done.txt
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /root/miniconda3/bin/python verify0_condnorm_ds02.py --arm D --seed 123 --norm cond > logs_results/v0ds02_D_s123_cond.log 2>&1
echo FINISHED > logs_results/v0queue4_gpu1_done.txt
