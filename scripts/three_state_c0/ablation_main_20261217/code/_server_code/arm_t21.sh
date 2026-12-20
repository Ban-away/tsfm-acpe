#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
if ! ps aux | grep -v grep | grep -q 't21_wait_launch.sh'; then
  nohup bash "$S/t21_wait_launch.sh" >/dev/null 2>&1 &
  echo "t21_waiter_pid=$!"
fi
cd /root/autodl-tmp/code || exit 1
cp /root/autodl-tmp/_sec_put/t21_wait_launch.sh scripts/three_state_c0/ 2>/dev/null
git add scripts/three_state_c0/p0_ncm.py scripts/three_state_c0/t21_runner.py scripts/three_state_c0/t21_wait_launch.sh
git commit -m 't21就绪: p0_ncm --official-split官方分区+t21_runner拒非42硬门控+first42_expected冻结清单+AWAITING_CODEX_RELEASE+GPU0自然释放等待器'
git rev-parse HEAD
