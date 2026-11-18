#!/bin/bash
cd /root/autodl-tmp
export CUDA_VISIBLE_DEVICES=0
while [ ! -f logs_results/gpu0_chain_done.txt ]; do sleep 60; done
/root/miniconda3/bin/python deep_baselines_fair_v2.py --arch lstm_vae > logs_results/w3c_lstm_vae.log 2>&1
echo done > logs_results/gpu0_extra_done.txt
