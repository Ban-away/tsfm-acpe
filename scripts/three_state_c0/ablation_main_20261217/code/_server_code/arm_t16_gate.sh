#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
if ! ps aux | grep -v grep | grep -q 't16_gate.sh'; then
  nohup bash "$S/t16_gate.sh" >/dev/null 2>&1 &
  echo "t16_gate_pid=$!"
fi
sleep 2
ps aux | grep 't16_gate' | grep -v grep | awk '{print $2, $12}'
echo T16_GATE_ARMED
