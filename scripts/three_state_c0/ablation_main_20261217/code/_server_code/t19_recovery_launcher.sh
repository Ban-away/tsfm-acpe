#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T19_unit_holdout
PY=/root/miniconda3/bin/python
export PYTHONPATH=/root/autodl-tmp/code/src
$PY -m py_compile "$S/t19_channel_recovery.py" && echo COMPILE_OK
mkdir -p "$B/channel_recovery"
run_chain () {
  local gpu=$1; shift
  for va in "$@"; do
    v=${va%%:*}; a=${va##*:}
    $PY "$S/t19_channel_recovery.py" --variant "$v" --arm "$a" --gpu "$gpu" > "$B/channel_recovery/${v}_${a}.log" 2>&1
    echo "[gpu$gpu $v $a] exit=$? $(date '+%F %T')" >> "$B/channel_recovery/schedule.log"
  done
}
nohup bash -c "$(declare -f run_chain); S=$S; B=$B; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_chain 1 HPTLPT:full HPT:full LPCHPC:full HPC:full" >/dev/null 2>&1 &
echo "gpu1_pid=$!"
nohup bash -c "$(declare -f run_chain); S=$S; B=$B; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_chain 2 HPTLPT:no HPT:no LPCHPC:no HPC:no" >/dev/null 2>&1 &
echo "gpu2_pid=$!"
nohup bash -c "$(declare -f run_chain); S=$S; B=$B; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_chain 3 ALL:full ALL:no" >/dev/null 2>&1 &
echo "gpu3_pid=$!"
sleep 60
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== recovery进程 ==="; ps aux | grep t19_channel_recovery | grep -v grep | awk '{print $2, $13, $14, $15, $16}'
echo "=== schedule log ==="; tail -5 "$B/channel_recovery/schedule.log" 2>/dev/null
echo "=== HPTLPT full recovery ==="; tail -2 "$B/channel_recovery/HPTLPT_full.log" 2>/dev/null
echo RECOVERY_LAUNCHED
