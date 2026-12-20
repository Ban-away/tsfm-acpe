#!/bin/bash
cd /root/autodl-tmp/code || exit 1
/root/miniconda3/bin/python -m py_compile scripts/three_state_c0/verify_first42.py scripts/three_state_c0/p0_ncm.py scripts/three_state_c0/t21_runner.py
echo "COMPILE_EXIT=$?"
bash -n scripts/three_state_c0/t21_first42_4gpu.sh && echo "BASH_SYNTAX_OK"
git add scripts/three_state_c0/verify_first42.py scripts/three_state_c0/p0_ncm.py scripts/three_state_c0/t21_runner.py scripts/three_state_c0/t21_first42_4gpu.sh
git commit -m 'Codex①②修复: verify_first42真NPZ核验(scores有限/units/wt/y/yl/val_scores一致/分区哈希/拒FAILED/唯一tag)+p0_ncm写test_windows+t21 CODEX_RELEASED范围限定(task/seeds/datasets/arms)+per-tag原子mkdir锁+launcher wait子进程退出传播验收码'
git rev-parse HEAD
