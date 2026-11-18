#!/bin/bash
cd /root/autodl-tmp
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /root/miniconda3/bin/python verify0_condnorm_ds02.py --arm A --seed 456 --norm cond --bs 32 --acc 2 > logs_results/v0ds02_A_s456_cond_bs32.log 2>&1
echo FINISHED > logs_results/v0queue6_gpu1_done.txt
