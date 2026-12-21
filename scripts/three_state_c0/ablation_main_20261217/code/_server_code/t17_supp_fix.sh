#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T17_loo
PY=/root/miniconda3/bin/python
export PYTHONPATH=/root/autodl-tmp/code/src
$PY -m py_compile "$S/t17_supplement_eval.py" "$S/t17_supp_reeval.py" && echo COMPILE_OK
# ①GPU2 rebalance leave10补评（GPU1链leave10锁?补评无锁,但GPU1链leave16在跑leave10未启动,派GPU2）
nohup $PY "$S/t17_supplement_eval.py" --fold-unit 10 --gpu 2 > "$B/supplement_eval/leave10_gpu2.log" 2>&1 &
echo "supp_leave10_gpu2_pid=$!"
# ②指标重算（head.pt阈值）+③授权纠正
echo "=== reeval ==="; $PY "$S/t17_supp_reeval.py"
sleep 30
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== 补评进程 ==="; ps aux | grep t17_supplement_eval | grep -v grep | awk '{print $2, $13, $14, $15, $16}'
echo T17_SUPP_FIX_DONE
