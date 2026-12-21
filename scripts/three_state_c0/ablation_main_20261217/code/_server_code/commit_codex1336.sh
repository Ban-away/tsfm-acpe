#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t19_runner.py" && echo COMPILE_OK
cd /root/autodl-tmp/code || exit 1
git add scripts/three_state_c0/t21_noncross_runner.py scripts/three_state_c0/p1a_cnnae.py scripts/three_state_c0/verify_noncross.py scripts/three_state_c0/prefreeze_noncross_manifest.py scripts/three_state_c0/t21_noncross_scheduler.py scripts/three_state_c0/verify_noncross_selftest.py scripts/three_state_c0/t19_runner.py scripts/three_state_c0/run_codex1336.sh runs/ablation_main_20261217/T21_noncross_round1/first42_expected.json runs/ablation_main_20261217/T21_noncross_round1/first42_expected.round1.json
git commit -m 'Codex13:36验收遗漏修复: ①调度器监控子进程退出码非零标FAILED不重训+末项verify_noncross;②t21_noncross_runner FAILED终态非零退出+样本数不符FAILED非零;③verify_noncross固定9项清单分组验收(缺失/失败/数不符/串门/错版拒)+round1清单补全9项+CNN-AE写清单条目;④T19/T21 released版本绑定(git commit错版拒)+task隔离;自检6路径ALL_PASS(缺失/全成功/失败/数不符/串门/错版)'
git rev-parse HEAD
