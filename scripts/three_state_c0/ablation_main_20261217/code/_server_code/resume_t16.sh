#!/bin/bash
# 恢复t16管线（第4卡机会已过）+P1-B等待器
S=/root/autodl-tmp/code/scripts/three_state_c0
O=/root/autodl-tmp/code/runs/ablation_main_20261217/T16_matched
rm -f "$O/PAUSED"
echo "=== resume $(date '+%F %T') ===" >> "$O/logs/pause.log"
# GPU0: extrap full 剩余（跳过已终态）
nohup bash "$S/t16_arm_queue.sh" 0 extrap full 42 123 456 789 2024 >/dev/null 2>&1 &
echo "gpu0_pid=$!"
# GPU2: interp nofilm 剩余 + interp full（跳过）
nohup bash -c "bash $S/t16_arm_queue.sh 2 interp nofilm 42 123 456 789 2024; bash $S/t16_arm_queue.sh 2 interp full 42 123 456 789 2024" >/dev/null 2>&1 &
echo "gpu2_pid=$!"
# GPU1: 等当前extrap nofilm s456完成（避免显存冲突）再续跑剩余
nohup bash -c "while [ ! -f $O/per_seed/t16_extrap_nofilm_s456.json ] && [ ! -f $O/per_seed/t16_extrap_nofilm_s456.FAILED.json ]; do sleep 30; done; bash $S/t16_arm_queue.sh 1 extrap nofilm 42 123 456 789 2024" >/dev/null 2>&1 &
echo "gpu1_waiter_pid=$!"
# P1-B 等待器+收尾（修复版）
if ! ps aux | grep -v grep | grep -q 'p1b_wait_launch.sh'; then
  nohup bash "$S/p1b_wait_launch.sh" >/dev/null 2>&1 &
  echo "p1b_waiter_pid=$!"
fi
if ! ps aux | grep -v grep | grep -q 'p1b_autofinish.sh'; then
  nohup bash "$S/p1b_autofinish.sh" >/dev/null 2>&1 &
  echo "p1b_autofinish_pid=$!"
fi
sleep 6
for g in 0 1 2; do echo "[gpu$g] $(tail -1 $O/logs/queue_gpu$g.log 2>/dev/null)"; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo T16_RESUMED
