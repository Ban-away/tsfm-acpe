#!/bin/bash
cd /root/autodl-tmp
while [ ! -f logs_results/v0queue3_gpu0_done.txt ]; do sleep 20; done
sleep 10
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /root/miniconda3/bin/python verify0_condnorm_ds02.py --arm A --seed 123 --norm cond --bs 32 --acc 2 > logs_results/v0ds02_A_s123_cond_bs32.log 2>&1
touch logs_results/v0q5_A123_done.txt
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /root/miniconda3/bin/python verify0_condnorm_ds02.py --arm D --seed 456 --norm cond > logs_results/v0ds02_D_s456_cond.log 2>&1
echo FINISHED > logs_results/v0queue5_gpu0_done.txt
