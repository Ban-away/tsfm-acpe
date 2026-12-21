#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T17_loo
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t17_loo_runner.py" && echo COMPILE_OK
# kill T17 OOM进程（HPC full恢复t19_channel_recovery不动）
pkill -f 't17_loo_runner.py'
kill 147956 147957 147959 2>/dev/null
sleep 3
# 清T17 OOM partial（无有效结果,OOM非真实发散,重跑）
rm -f "$B"/per_seed/*.json "$B"/configs/*.json "$B"/checkpoints/*.pt "$B"/raw_scores/*.npz 2>/dev/null
echo "cleared T17 partial"
export PYTHONPATH=/root/autodl-tmp/code/src
run_chain () {
  local gpu=$1; shift
  for fu in "$@"; do
    u=${fu%%:*}; s=${fu##*:}
    $PY "$S/t17_loo_runner.py" --fold-unit "$u" --seed "$s" --gpu "$gpu" > "$B/logs/leave${u}_s${s}.outer.log" 2>&1
    echo "[gpu$gpu leave$u s$s] exit=$? $(date '+%F %T')" >> "$B/logs/schedule.log"
  done
}
wait_free () { local gpu=$1; while true; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu"); if [ "$m" -lt 500 ]; then break; fi; sleep 30; done; }
nohup bash -c "$(declare -f run_chain); S=$S; B=$B; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_chain 1 2:42 2:123 2:456 5:42 5:123" >/dev/null 2>&1 &
echo "t17_gpu1_pid=$!"
nohup bash -c "$(declare -f run_chain); S=$S; B=$B; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_chain 3 5:456 10:42 10:123 10:456 16:42" >/dev/null 2>&1 &
echo "t17_gpu3_pid=$!"
nohup bash -c "$(declare -f run_chain wait_free); S=$S; B=$B; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; wait_free 0; run_chain 0 16:123 16:456 18:42 18:123 18:456" >/dev/null 2>&1 &
echo "t17_gpu0_pid=$!"
sleep 70
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== T17进程 ==="; ps aux | grep t17_loo_runner.py | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17, $18}'
echo "=== leave2_s42 log ==="; tail -3 "$B/logs/leave2_s42.outer.log"
echo T17_FIX_RELAUNCHED
