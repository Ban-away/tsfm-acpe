#!/bin/bash
# P1-A 启动：三卡试跑（GPU0 full s42 / GPU1 no s42 / GPU2 CNN-AE s42）+ CPU传统基线
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict
PY=/root/miniconda3/bin/python
mkdir -p "$OUT/logs"
export PYTHONPATH=/root/autodl-tmp/code/src
nohup bash "$S/p1a_arm_queue.sh" 0 full 42 >/dev/null 2>&1 &
echo "gpu0_full_pid=$!"
nohup bash "$S/p1a_arm_queue.sh" 1 no 42 >/dev/null 2>&1 &
echo "gpu1_no_pid=$!"
nohup bash -c "CUDA_VISIBLE_DEVICES=2 $PY $S/p1a_cnnae.py --seed 42 --gpu 2 --out-dir $OUT > $OUT/logs/p1a_cnnae_s42.log 2>&1; echo done >> $OUT/logs/queue_gpu2.log" >/dev/null 2>&1 &
echo "gpu2_cnnae_pid=$!"
nohup bash -c "$PY $S/p1a_traditional.py --out-dir $OUT > $OUT/logs/traditional.log 2>&1" >/dev/null 2>&1 &
echo "cpu_trad_pid=$!"
sleep 6
tail -1 "$OUT/logs/queue_gpu0.log" 2>/dev/null; tail -1 "$OUT/logs/queue_gpu1.log" 2>/dev/null
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
echo P1A_LAUNCHED
