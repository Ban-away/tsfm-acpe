#!/bin/bash
# t8: CNN-AE 修复后重试（GPU1与G6共享，模型极小<1GB）；s42试跑合格→123/456
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G5_cross_dataset
Q=$OUT/logs/queue_gpu1.log
export PYTHONPATH=/root/autodl-tmp/code/src
for s in 42 123 456; do
  TAG=g5_uci525_cnnae_s${s}
  if [ "$s" != "42" ]; then
    if ! $PY -c "import json; j=json.load(open('$OUT/per_seed/g5_uci525_cnnae_s42.json')); assert j['converged'] and j['primary']['paper5_full_late']>0" 2>/dev/null; then
      echo "[cnnae-retry] s42 不合格，停止 $(date '+%F %T')" >> "$Q"; break
    fi
  fi
  echo "[$TAG] start $(date '+%F %T') (布局修复后)" >> "$Q"
  $PY $S/g5_uci525_cnnae.py --seed "$s" --gpu 1 --out-dir "$OUT" > "$OUT/logs/$TAG.log" 2>&1
  echo "[$TAG] exit=$? $(date '+%F %T')" >> "$Q"
done
echo "[cnnae-retry] ALL_DONE $(date '+%F %T')" >> "$Q"
