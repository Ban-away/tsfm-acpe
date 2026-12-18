#!/bin/bash
# t8: 挂载GPU1链与GPU0门控（幂等：已在跑则跳过）
S=/root/autodl-tmp/code/scripts/three_state_c0
if ! ps aux | grep -v grep | grep -q 'g5_g6_gpu1_chain.sh'; then
  nohup bash "$S/g5_g6_gpu1_chain.sh" >/dev/null 2>&1 &
  echo "gpu1_chain_pid=$!"
else
  echo "gpu1_chain already running"
fi
if ! ps aux | grep -v grep | grep -q 'g6_interp_gate.sh'; then
  nohup bash "$S/g6_interp_gate.sh" >/dev/null 2>&1 &
  echo "gpu0_gate_pid=$!"
else
  echo "gpu0_gate already running"
fi
sleep 2
ps aux | grep -E 'g5_g6_gpu1_chain|g6_interp_gate' | grep -v grep | awk '{print $2, $12}'
echo GATES_ARMED
