#!/bin/bash
# P1-A CNN-AE 其余种子队列（GPU2）+ 收尾统计链
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict
PY=/root/miniconda3/bin/python
export PYTHONPATH=/root/autodl-tmp/code/src
for s in 123 456 789 2024; do
  TAG=p1a_cnnae_s${s}
  echo "[$TAG] start $(date '+%F %T')" >> "$OUT/logs/queue_gpu2.log"
  CUDA_VISIBLE_DEVICES=2 $PY $S/p1a_cnnae.py --seed "$s" --gpu 2 --out-dir "$OUT" > "$OUT/logs/$TAG.log" 2>&1
  echo "[$TAG] exit=$? $(date '+%F %T')" >> "$OUT/logs/queue_gpu2.log"
done
echo "[gpu2 cnnae] ALL_DONE $(date '+%F %T')" >> "$OUT/logs/queue_gpu2.log"
