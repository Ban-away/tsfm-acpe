#!/bin/bash
cd /root/autodl-tmp
export CUDA_VISIBLE_DEVICES=1
n=0
while [ ! -f logs_results/gpu1_t1_done.txt ]; do
  sleep 60; n=$((n+1)); if [ $n -gt 300 ]; then echo TIMEOUT > logs_results/gpu1_t2_done.txt; exit 1; fi
done
/root/miniconda3/bin/python t2_probe_fd00x.py --dataset fd002 > logs_results/t2_fd002.log 2>&1
/root/miniconda3/bin/python t2_probe_fd00x.py --dataset fd004 > logs_results/t2_fd004.log 2>&1
echo done > logs_results/gpu1_t2_done.txt
