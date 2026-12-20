#!/bin/bash
Q=/root/autodl-tmp/logs_results/program_queue.log
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/root/autodl-tmp/code/src
PY=/root/miniconda3/bin/python
UNI=/root/autodl-tmp/scripts/p0_unified.py
LOG=/root/autodl-tmp/logs_results/program_gpu1.log
echo "[gpu1] master v2 (standard C0, no head-clip) armed $(date)" >> "$Q"
while pgrep -f 'track_random_c0.sh' >/dev/null 2>&1 || ps -eo comm,args | awk '$1=="python" && /p0_gap_random_lowLR|p0_gap_random_c0/' | grep -q .; do sleep 30; done
run(){ local tag=$1; shift; echo "[gpu1] $tag start $(date)" >> "$Q"; $PY $UNI --tag "$tag" "$@" >> "$LOG" 2>&1; echo "[gpu1] $tag exit=$? $(date)" >> "$Q"; }
for s in 42 123 456 789 2024; do run ts_rd_s$s --exp random_init --seed $s; done
for w in 300 600; do for s in 42 123 456; do run ea_rd_w${w}_s$s --exp random_init --seed $s --train-windows $w; done; done
for lr in 1e-3 5e-4 1e-4; do for s in 42 123 456; do run eb_rd_lr${lr}_s$s --exp random_init --seed $s --ep 100 --lr-enc $lr; done; done
echo "[gpu1] ALL PHASES DONE $(date)" >> "$Q"
