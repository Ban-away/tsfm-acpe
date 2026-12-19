#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
if ! ps aux | grep -v grep | grep -q 't16_autofinish.sh'; then
  nohup bash "$S/t16_autofinish.sh" >/dev/null 2>&1 &
  echo "t16_autofinish_pid=$!"
fi
sleep 2
ps aux | grep -E 't16_autofinish|t16_arm_queue|p1b_wait' | grep -v grep | awk '{print $2, $12, $13, $14}'
echo ARMED
