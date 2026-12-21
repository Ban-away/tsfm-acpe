#!/bin/bash
cd /root/autodl-tmp/code || exit 1
/root/miniconda3/bin/python -m py_compile scripts/three_state_c0/t21_unified_scheduler_fix.py && echo COMPILE_OK
echo "--- boundary fix grep ---"
grep -c "blocked.json" scripts/three_state_c0/t21_unified_scheduler_fix.py
grep -c "no_product" scripts/three_state_c0/t21_unified_scheduler_fix.py
grep -c "full_dependency_failed" scripts/three_state_c0/t21_unified_scheduler_fix.py
echo "--- live PID44178 untouched ---"
ps aux | grep 't21_unified_scheduler.py' | grep -v grep | grep -v _fix | awk '{print $2}'
echo FIX_COMPILE_DONE
