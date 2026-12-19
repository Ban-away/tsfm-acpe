#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
if ! ps aux | grep -v grep | grep -q 'p1a_chronos_gate.sh 0'; then
  nohup bash "$S/p1a_chronos_gate.sh" 0 full >/dev/null 2>&1 &
  echo "gate_full_pid=$!"
fi
if ! ps aux | grep -v grep | grep -q 'p1a_chronos_gate.sh 1'; then
  nohup bash "$S/p1a_chronos_gate.sh" 1 no >/dev/null 2>&1 &
  echo "gate_no_pid=$!"
fi
sleep 2
ps aux | grep 'p1a_chronos_gate' | grep -v grep | awk '{print $2, $12, $13, $14}'
echo P1A_GATES_ARMED
