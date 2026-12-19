#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T18_pointwise
mkdir -p "$OUT/logs"
# GPU2 interp full s42 试跑 + 门控
nohup bash "$S/t18_arm_queue.sh" 2 interp full 42 >/dev/null 2>&1 &
echo "gpu2_trial_pid=$!"
nohup bash "$S/t18_gate.sh" 2 interp >/dev/null 2>&1 &
echo "gpu2_gate_pid=$!"
# GPU1 extrap full s42 试跑 + 门控
nohup bash "$S/t18_arm_queue.sh" 1 extrap full 42 >/dev/null 2>&1 &
echo "gpu1_trial_pid=$!"
nohup bash "$S/t18_gate.sh" 1 extrap >/dev/null 2>&1 &
echo "gpu1_gate_pid=$!"
sleep 6
tail -1 "$OUT/logs/queue_gpu2.log"; tail -1 "$OUT/logs/queue_gpu1.log"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo T18_LAUNCHED
