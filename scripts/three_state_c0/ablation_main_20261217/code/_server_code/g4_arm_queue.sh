#!/bin/bash
# G4 单臂顺序队列: g4_arm_queue.sh <gpu> <concat|repr|resid> <seeds...>
GPU=$1; ARM=$2; shift 2
case $ARM in
  concat) MODE=input-concat ;;
  repr) MODE=repr-film ;;
  resid) MODE=output-residual ;;
  *) echo "bad arm $ARM"; exit 1 ;;
esac
PY=/root/miniconda3/bin/python
NCM=/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G4_mod_position
Q=$OUT/logs/queue_gpu$GPU.log
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=/root/autodl-tmp/code/src
mkdir -p "$OUT/logs"
for s in "$@"; do
  TAG=g4_${ARM}_s${s}
  echo "[$TAG] start $(date '+%F %T')" >> "$Q"
  $PY $NCM --exp finetune --ep 300 --seed "$s" --tag "$TAG" --mod-position "$MODE" --out-dir "$OUT" > "$OUT/logs/$TAG.log" 2>&1
  rc=$?
  echo "[$TAG] exit=$rc $(date '+%F %T')" >> "$Q"
done
echo "[gpu$GPU $ARM] ALL_DONE $(date '+%F %T')" >> "$Q"
