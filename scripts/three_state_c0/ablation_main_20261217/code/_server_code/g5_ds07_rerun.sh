#!/bin/bash
# t8前置（captain批准组间重叠）：DS07 D_s456 重跑，GPU1，按DS07 D系列协议(head_clip=True)
PY=/root/miniconda3/bin/python
NCM=/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G5_cross_dataset
Q=$OUT/logs/queue_gpu1.log
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/root/autodl-tmp/code/src
mkdir -p "$OUT/logs"
TAG=ncm_DS07_D_s456
echo "[$TAG] start $(date '+%F %T') (DS07 D系列协议head_clip=True, 重跑发散s456)" >> "$Q"
$PY $NCM --exp finetune --dataset DS07 --head-clip --ep 300 --seed 456 --tag "$TAG" --out-dir "$OUT" > "$OUT/logs/$TAG.log" 2>&1
rc=$?
echo "[$TAG] exit=$rc $(date '+%F %T')" >> "$Q"
echo "[gpu1 ds07rerun] ALL_DONE $(date '+%F %T')" >> "$Q"
