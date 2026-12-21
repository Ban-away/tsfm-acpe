#!/bin/bash
cd /root/autodl-tmp/code/scripts/three_state_c0 || exit 1
# 文件写替换live脚本（不重启在跑PID44178,修复版下次自然启动生效）
cp t21_unified_scheduler_fix.py t21_unified_scheduler.py
echo "--- live SHA ---"
/root/miniconda3/bin/python -c "import hashlib;print('t21_unified_scheduler.py SHA=',hashlib.sha256(open('t21_unified_scheduler.py','rb').read()).hexdigest())"
/root/miniconda3/bin/python -m py_compile t21_unified_scheduler.py && echo COMPILE_OK
echo "--- HEAD/p0 unchanged ---"
cd /root/autodl-tmp/code
git rev-parse HEAD
/root/miniconda3/bin/python -c "import hashlib;print('p0_ncm SHA=',hashlib.sha256(open('scripts/three_state_c0/p0_ncm.py','rb').read()).hexdigest())"
echo "--- PID44178 still running (old logic in memory) ---"
ps aux | grep 't21_unified_scheduler.py' | grep -v grep | grep -v _fix | awk '{print $2}'
echo "--- boundary fix grep live ---"
grep -c "full_dependency_failed" scripts/three_state_c0/t21_unified_scheduler.py
grep -c "no_product" scripts/three_state_c0/t21_unified_scheduler.py
echo LIVE_WRITE_DONE
