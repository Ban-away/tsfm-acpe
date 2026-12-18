#!/bin/bash
# t8 GPU1链：等DS07重跑终态→UCI525 CNN-AE s42试跑→合格跑123/456→EXTRAP full s42试跑→门控其余19
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
OUT5=/root/autodl-tmp/code/runs/ablation_main_20261217/G5_cross_dataset
Q=$OUT5/logs/queue_gpu1.log
while [ ! -f "$OUT5/per_seed/ncm_DS07_D_s456.json" ] && [ ! -f "$OUT5/per_seed/ncm_DS07_D_s456.FAILED.json" ]; do sleep 120; done
echo "[chain] DS07 terminal $(date '+%F %T')" >> "$Q"
export PYTHONPATH=/root/autodl-tmp/code/src
for s in 42 123 456; do
  TAG=g5_uci525_cnnae_s${s}
  if [ "$s" != "42" ]; then
    if ! $PY -c "import json; j=json.load(open('$OUT5/per_seed/g5_uci525_cnnae_s42.json')); assert j['converged'] and j['primary']['paper5_full_late']>0" 2>/dev/null; then
      echo "[chain] CNN-AE s42 试跑不合格，停止排队 $(date '+%F %T')" >> "$Q"; break
    fi
  fi
  echo "[$TAG] start $(date '+%F %T')" >> "$Q"
  $PY $S/g5_uci525_cnnae.py --seed "$s" --gpu 1 --out-dir "$OUT5" > "$OUT5/logs/$TAG.log" 2>&1
  echo "[$TAG] exit=$? $(date '+%F %T')" >> "$Q"
done
bash "$S/g6_arm_queue.sh" 1 extrap full 42
bash "$S/g6_extrap_gate.sh" 1
