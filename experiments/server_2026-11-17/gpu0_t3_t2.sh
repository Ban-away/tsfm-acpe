#!/bin/bash
cd /root/autodl-tmp
export CUDA_VISIBLE_DEVICES=0
n=0
while [ ! -f logs_results/gpu0_t1_done.txt ]; do
  sleep 60; n=$((n+1)); if [ $n -gt 300 ]; then echo TIMEOUT > logs_results/gpu0_t3_t2_done.txt; exit 1; fi
done
/root/miniconda3/bin/python t3_transition_curve.py > logs_results/t3.log 2>&1
/root/miniconda3/bin/python t2_probe_ds02.py > logs_results/t2_ds02.log 2>&1
echo done > logs_results/gpu0_t3_t2_done.txt
