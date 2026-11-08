#!/bin/bash
PY=/root/miniconda3/bin/python
E2="/root/autodl-tmp/code/experiments/supplement/E2_跨失效模式迁移/e2_transfer.py"
L2="/root/autodl-tmp/logs_results/E2_跨失效模式迁移"
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

run() {
  local DS=$1 SEED=$2 GPU=$3
  local R="$L2/e2_${DS}_to_DS02_seed${SEED}.json"
  if [ -f "$R" ]; then
    local V=$($PY -c "import json;d=json.load(open('$R'));print('OK' if d.get('best_composite_5',0)>0.3 else 'BAD')" 2>/dev/null)
    [ "$V" = "OK" ] && { echo "[$(date)] GPU${GPU}: ${DS}->DS02 s${SEED} skip(done)"; return; }
  fi
  echo "[$(date)] GPU${GPU}: ${DS}->DS02 s${SEED} start"
  CUDA_VISIBLE_DEVICES=$GPU $PY "$E2" --train_ds $DS --test_ds DS02 --seed $SEED > "$L2/e2_${DS}_to_DS02_seed${SEED}.log" 2>&1
  echo "[$(date)] GPU${GPU}: ${DS}->DS02 s${SEED} done"
}

run DS08a 42 3
run DS08a 123 3
run DS08a 456 3
run DS08c 42 3
run DS08c 123 3
run DS08c 456 3
echo "[$(date)] GPU3 ALL DONE"
