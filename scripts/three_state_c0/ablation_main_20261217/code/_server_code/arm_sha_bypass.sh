#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t21_round6_n1_waiter.py" "$S/t21_sha_bypass_monitor.py" && echo COMPILE_OK
# 挂SHA只读旁路（round6 PID90281不重启）
if ! ps aux | grep -v grep | grep -q t21_sha_bypass_monitor; then
  nohup $PY "$S/t21_sha_bypass_monitor.py" >/dev/null 2>&1 & echo "sha_bypass_pid=$!"
fi
sleep 6
echo "=== SHA旁路首核+跨队列容量算例 ==="; tail -2 "$B/sha_bypass_monitor.log"
echo "=== round6 PID90281不重启确认 ==="; ps aux | grep t21_round6_n1_waiter | grep -v grep | awk '{print $2}'
echo "=== round6 waiter SHA(更新待下次加载) ==="; $PY -c "import hashlib;print('round6 file SHA=',hashlib.sha256(open('$S/t21_round6_n1_waiter.py','rb').read()).hexdigest()[:16])"
echo "=== 失败分列(round6 per_seed FAILED vs json) ==="; ls "$B/T21_noncross_round6_N1/per_seed/"*.FAILED.json 2>/dev/null | wc -l; ls "$B/T21_noncross_round6_N1/per_seed/"*.json 2>/dev/null | grep -v FAILED | grep -v p1a_eval | wc -l
echo SHA_BYPASS_DONE
