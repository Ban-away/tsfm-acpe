#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T17_loo
PY=/root/miniconda3/bin/python
export PYTHONPATH=/root/autodl-tmp/code/src
mkdir -p "$B/supplement_eval"
run_supp () {
  local gpu=$1; shift
  for u in "$@"; do
    $PY "$S/t17_supplement_eval.py" --fold-unit "$u" --gpu "$gpu" > "$B/supplement_eval/leave${u}.log" 2>&1
    echo "[gpu$gpu leave$u supp] exit=$? $(date '+%F %T')" >> "$B/supplement_eval/schedule.log"
  done
}
nohup bash -c "$(declare -f run_supp); S=$S; B=$B; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_supp 0 2 5" >/dev/null 2>&1 &
echo "supp_gpu0_pid=$!"
nohup bash -c "$(declare -f run_supp); S=$S; B=$B; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_supp 1 10 16" >/dev/null 2>&1 &
echo "supp_gpu1_pid=$!"
nohup bash -c "$(declare -f run_supp); S=$S; B=$B; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_supp 3 18" >/dev/null 2>&1 &
echo "supp_gpu3_pid=$!"
sleep 70
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== 补评进程 ==="; ps aux | grep t17_supplement_eval | grep -v grep | awk '{print $2, $13, $14, $15, $16}'
echo "=== leave2 log ==="; tail -3 "$B/supplement_eval/leave2.log"
echo "=== T17训练15/15? ==="; ls "$B"/per_seed/*.json 2>/dev/null | grep -v FAILED | grep -v p1a_eval | grep -v outer_exit | wc -l
echo T17_SUPP_LAUNCHED
