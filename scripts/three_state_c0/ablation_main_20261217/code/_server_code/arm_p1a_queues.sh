#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
if ! ps aux | grep -v grep | grep -q 'p1a_cnnae_queue.sh'; then
  nohup bash "$S/p1a_cnnae_queue.sh" >/dev/null 2>&1 &
  echo "cnnae_queue_pid=$!"
fi
if ! ps aux | grep -v grep | grep -q 'p1a_autofinish.sh'; then
  nohup bash "$S/p1a_autofinish.sh" >/dev/null 2>&1 &
  echo "autofinish_pid=$!"
fi
sleep 3
ps aux | grep -E 'p1a_cnnae_queue|p1a_autofinish' | grep -v grep | awk '{print $2, $12}'
tail -1 /root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict/logs/queue_gpu2.log
echo P1A_QUEUES_ARMED
