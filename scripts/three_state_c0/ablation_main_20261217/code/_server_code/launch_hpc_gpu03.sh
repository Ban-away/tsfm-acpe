#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T19_unit_holdout
PY=/root/miniconda3/bin/python
export PYTHONPATH=/root/autodl-tmp/code/src
nohup $PY "$S/t19_channel_recovery.py" --variant HPC --arm full --gpu 0 > "$B/channel_recovery/HPC_full_gpu0.log" 2>&1 &
echo "hpc_full_gpu0_pid=$!"
nohup $PY "$S/t19_channel_recovery.py" --variant HPC --arm no --gpu 3 > "$B/channel_recovery/HPC_no_gpu3.log" 2>&1 &
echo "hpc_no_gpu3_pid=$!"
sleep 50
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== recovery进程 ==="; ps aux | grep t19_channel_recovery.py | grep -v grep | awk '{print $2, $13, $14, $15, $16}'
echo "=== schedule ==="; tail -8 "$B/channel_recovery/schedule.log"
echo HPC_GPU03_LAUNCHED
