#!/bin/bash
# G2 单臂顺序队列: g2_arm_queue.sh <gpu> <det|sampnokl> <seeds...>
GPU=$1; ARM=$2; shift 2
case $ARM in
  det) MODE=deterministic ;;
  sampnokl) MODE=sample_nokl ;;
  *) echo "bad arm $ARM"; exit 1 ;;
esac
PY=/root/miniconda3/bin/python
NCM=/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G2_strict_vae
Q=$OUT/logs/queue_gpu$GPU.log
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=/root/autodl-tmp/code/src
mkdir -p "$OUT/logs"
for s in "$@"; do
  TAG=g2_${ARM}_s${s}
  echo "[$TAG] start $(date '+%F %T')" >> "$Q"
  $PY $NCM --exp finetune --ep 300 --seed "$s" --tag "$TAG" --vae-mode "$MODE" --out-dir "$OUT" > "$OUT/logs/$TAG.log" 2>&1
  rc=$?
  echo "[$TAG] exit=$rc $(date '+%F %T')" >> "$Q"
done
echo "[gpu$GPU $ARM] ALL_DONE $(date '+%F %T')" >> "$Q"
