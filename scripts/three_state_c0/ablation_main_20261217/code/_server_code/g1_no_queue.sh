#!/bin/bash
# G1 补跑: noFiLM seed456 按主协议 BS64（captain 批准选项A，2026-12-17）。
# 原 BS8 归档保留作敏感性对照。用法: g1_no_queue.sh <gpu>
GPU=$1
PY=/root/miniconda3/bin/python
NCM=/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G1_film_branch
Q=$OUT/logs/queue_gpu$GPU.log
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=/root/autodl-tmp/code/src
TAG=g1_no_s456
# 防重入：已完成或已有同tag进程在跑则跳过（GPU1提前并行时GPU0队尾调用会命中此守卫）
if [ -f "$OUT/per_seed/$TAG.json" ] || [ -f "$OUT/per_seed/$TAG.FAILED.json" ]; then
  echo "[$TAG] skip: already terminal $(date '+%F %T')" >> "$Q"; exit 0
fi
if ps aux | grep p0_ncm | grep -v grep | grep -q -- "--tag $TAG"; then
  echo "[$TAG] skip: already running $(date '+%F %T')" >> "$Q"; exit 0
fi
echo "[$TAG] start $(date '+%F %T') (noFiLM BS64 补跑, 替换BS8归档入F1aux)" >> "$Q"
$PY $NCM --exp finetune --ep 300 --seed 456 --tag "$TAG" --no-film --out-dir "$OUT" > "$OUT/logs/$TAG.log" 2>&1
rc=$?
echo "[$TAG] exit=$rc $(date '+%F %T')" >> "$Q"
echo "[gpu$GPU no456] ALL_DONE $(date '+%F %T')" >> "$Q"
