#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
if ! ps aux | grep -v grep | grep -q 'p1b_wait_launch.sh'; then
  nohup bash "$S/p1b_wait_launch.sh" >/dev/null 2>&1 &
  echo "p1b_waiter_pid=$!"
fi
if ! ps aux | grep -v grep | grep -q 'p1b_autofinish.sh'; then
  nohup bash "$S/p1b_autofinish.sh" >/dev/null 2>&1 &
  echo "p1b_autofinish_pid=$!"
fi
sleep 2
ps aux | grep -E 'p1b_wait_launch|p1b_autofinish' | grep -v grep | awk '{print $2, $12}'
echo P1B_ARMED
