#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T19_unit_holdout
PY=/root/miniconda3/bin/python
export PYTHONPATH=/root/autodl-tmp/code/src
echo "=== HPC full encoder SHA ==="; $PY -c "import hashlib;print(hashlib.sha256(open('$B/checkpoints/t19_HPC_full_s42.encoder.pt','rb').read()).hexdigest())"
nohup $PY "$S/t19_channel_recovery.py" --variant HPC --arm full --gpu 0 > "$B/channel_recovery/HPC_full_gpu0_retry.log" 2>&1 &
echo "hpc_full_gpu0_pid=$!"
sleep 50
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== recovery进程 ==="; ps aux | grep t19_channel_recovery.py | grep -v grep | awk '{print $2, $13, $14, $15, $16}'
echo "=== HPC full gpu0 retry ==="; tail -2 "$B/channel_recovery/HPC_full_gpu0_retry.log"
echo HPC_FULL_GPU0_RETRY
