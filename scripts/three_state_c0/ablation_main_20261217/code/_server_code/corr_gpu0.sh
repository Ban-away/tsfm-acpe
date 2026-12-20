#!/bin/bash
Q=/root/autodl-tmp/logs_results/program_queue.log
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/root/autodl-tmp/code/src
PY=/root/miniconda3/bin/python
UNI=/root/autodl-tmp/scripts/p0_unified.py
LOG=/root/autodl-tmp/logs_results/corr_gpu0.log
echo "[corr0] start $(date) (full PR-AUC alignment)" >> "$Q"
run(){ local tag=$1; shift; echo "[corr0] $tag start $(date)" >> "$Q"; $PY $UNI --tag "$tag" "$@" >> "$LOG" 2>&1; echo "[corr0] $tag exit=$? $(date)" >> "$Q"; }
run verify_ft_s42 --exp finetune --seed 42
for s in 42 456 789 2024; do run corr_fz_s$s --exp freeze --seed $s; done
echo "[corr0] DONE $(date)" >> "$Q"
