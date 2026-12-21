#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T17_loo
PY=/root/miniconda3/bin/python
export PYTHONPATH=/root/autodl-tmp/code/src
$PY -m py_compile "$S/t17_supplement_eval.py" && echo COMPILE_OK
run_ext () {
  local gpu=$1; shift
  for us in "$@"; do
    u=${us%%:*}; s=${us##*:}
    $PY "$S/t17_supplement_eval.py" --fold-unit "$u" --seed "$s" --gpu "$gpu" > "$B/supplement_eval/leave${u}_s${s}.log" 2>&1
    echo "[gpu$gpu leave$u s$s supp] exit=$? $(date '+%F %T')" >> "$B/supplement_eval/schedule_ext.log"
  done
}
nohup bash -c "$(declare -f run_ext); S=$S; B=$B; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_ext 0 2:123 2:456 5:123" >/dev/null 2>&1 &
echo "ext_gpu0_pid=$!"
nohup bash -c "$(declare -f run_ext); S=$S; B=$B; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_ext 1 5:456 10:123 10:456" >/dev/null 2>&1 &
echo "ext_gpu1_pid=$!"
nohup bash -c "$(declare -f run_ext); S=$S; B=$B; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_ext 2 16:123 16:456" >/dev/null 2>&1 &
echo "ext_gpu2_pid=$!"
nohup bash -c "$(declare -f run_ext); S=$S; B=$B; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_ext 3 18:123 18:456" >/dev/null 2>&1 &
echo "ext_gpu3_pid=$!"
sleep 70
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== 补评进程 ==="; ps aux | grep t17_supplement_eval | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17, $18}'
echo "=== leave2_s123 log ==="; tail -2 "$B/supplement_eval/leave2_s123.log"
echo T17_SUPP_EXT_LAUNCHED
