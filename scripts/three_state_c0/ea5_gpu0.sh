#!/bin/bash
Q=/root/autodl-tmp/logs_results/program_queue.log
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/root/autodl-tmp/code/src
PY=/root/miniconda3/bin/python
UNI=/root/autodl-tmp/scripts/p0_unified.py
LOG=/root/autodl-tmp/logs_results/ea5_gpu0.log
echo "[ea5-0] start $(date) (E-A n=5, full PR-AUC + auc_early)" >> "$Q"
run(){ local tag=$1; shift; echo "[ea5-0] $tag start $(date)" >> "$Q"; $PY $UNI --tag "$tag" "$@" >> "$LOG" 2>&1; echo "[ea5-0] $tag exit=$? $(date)" >> "$Q"; }
for w in 300 600; do for s in 42 123 456 789 2024; do run ea5_ft_w${w}_s$s --exp finetune --seed $s --train-windows $w; done; done
for w in 300 600; do for s in 42 123 456 789 2024; do run ea5_fz_w${w}_s$s --exp freeze --seed $s --train-windows $w; done; done
echo "[ea5-0] DONE $(date)" >> "$Q"
