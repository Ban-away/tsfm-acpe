#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T17_loo
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t17_loo_runner.py" && echo COMPILE_OK
export PYTHONPATH=/root/autodl-tmp/code/src
run_chain () {
  local gpu=$1; shift
  for fu in "$@"; do
    u=${fu%%:*}; s=${fu##*:}
    $PY "$S/t17_loo_runner.py" --fold-unit "$u" --seed "$s" --gpu "$gpu" > "$B/logs/leave${u}_s${s}.outer.log" 2>&1
    echo "[gpu$gpu leave$u s$s] exit=$? $(date '+%F %T')" >> "$B/logs/schedule.log"
  done
}
nohup bash -c "$(declare -f run_chain); S=$S; B=$B; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_chain 2 10:456 16:456 18:123 18:456" >/dev/null 2>&1 &
echo "t17_gpu2_pid=$!"
sleep 60
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== T17进程 ==="; ps aux | grep t17_loo_runner.py | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17, $18}'
echo "=== T17 locks ==="; ls -d "$B"/.lock_* 2>/dev/null | wc -l
echo "=== schedule ==="; tail -6 "$B/logs/schedule.log"
echo T17_GPU2_LAUNCHED
