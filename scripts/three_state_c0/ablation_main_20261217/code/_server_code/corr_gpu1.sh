#!/bin/bash
Q=/root/autodl-tmp/logs_results/program_queue.log
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/root/autodl-tmp/code/src
PY=/root/miniconda3/bin/python
UNI=/root/autodl-tmp/scripts/p0_unified.py
LOG=/root/autodl-tmp/logs_results/corr_gpu1.log
echo "[corr1] start $(date) (full PR-AUC alignment)" >> "$Q"
run(){ local tag=$1; shift; echo "[corr1] $tag start $(date)" >> "$Q"; $PY $UNI --tag "$tag" "$@" >> "$LOG" 2>&1; echo "[corr1] $tag exit=$? $(date)" >> "$Q"; }
for s in 42 456 789; do run corr_rd_s$s --exp random_init --seed $s; done
echo "[corr1] DONE $(date)" >> "$Q"
