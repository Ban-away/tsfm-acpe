#!/bin/bash
Q=/root/autodl-tmp/logs_results/program_queue.log
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/root/autodl-tmp/code/src
PY=/root/miniconda3/bin/python
UNI=/root/autodl-tmp/scripts/p0_unified.py
LOG=/root/autodl-tmp/logs_results/program_gpu0.log
echo "[gpu0] master v4 (consistent C0 no-head-clip, reuse history) armed $(date)" >> "$Q"
run(){ local tag=$1; shift; echo "[gpu0] $tag start $(date)" >> "$Q"; $PY $UNI --tag "$tag" "$@" >> "$LOG" 2>&1; echo "[gpu0] $tag exit=$? $(date)" >> "$Q"; }
# 冻结补缺失种子（s42/s456/s789 复用历史 fzC0），标准 C0 无 head-clip
run ts_fz_s2024 --exp freeze --seed 2024
run ts_fz_s123 --exp freeze --seed 123
# E-A 数据效率：冻结/微调 × 训练窗{300,600} × 3种子（全量1715复用历史）
for w in 300 600; do for s in 42 123 456; do run ea_fz_w${w}_s$s --exp freeze --seed $s --train-windows $w; done; done
for w in 300 600; do for s in 42 123 456; do run ea_ft_w${w}_s$s --exp finetune --seed $s --train-windows $w; done; done
# E-B 学习率鲁棒性：微调 enc LR{1e-3,5e-4,1e-4} × 3种子 EP100（随机臂在 GPU1）
for lr in 1e-3 5e-4 1e-4; do for s in 42 123 456; do run eb_ft_lr${lr}_s$s --exp finetune --seed $s --ep 100 --lr-enc $lr; done; done
echo "[gpu0] ALL PHASES DONE $(date)" >> "$Q"
