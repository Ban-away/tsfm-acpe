#!/bin/bash
Q=/root/autodl-tmp/logs_results/program_queue.log
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/root/autodl-tmp/code/src
PY=/root/miniconda3/bin/python
UNI=/root/autodl-tmp/scripts/p0_unified.py
LOG=/root/autodl-tmp/logs_results/ea5_gpu1.log
echo "[ea5-1] armed $(date), waiting corr_rd to finish" >> "$Q"
while pgrep -f 'corr_rd_s789' >/dev/null 2>&1; do sleep 30; done
echo "[ea5-1] start $(date) (E-A random n=5)" >> "$Q"
run(){ local tag=$1; shift; echo "[ea5-1] $tag start $(date)" >> "$Q"; $PY $UNI --tag "$tag" "$@" >> "$LOG" 2>&1; echo "[ea5-1] $tag exit=$? $(date)" >> "$Q"; }
for w in 300 600; do for s in 42 123 456 789 2024; do run ea5_rd_w${w}_s$s --exp random_init --seed $s --train-windows $w; done; done
echo "[ea5-1] DONE $(date)" >> "$Q"
