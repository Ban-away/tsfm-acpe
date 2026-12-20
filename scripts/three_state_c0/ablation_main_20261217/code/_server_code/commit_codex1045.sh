#!/bin/bash
cd /root/autodl-tmp/code || exit 1
git add scripts/three_state_c0/t19_runner.py scripts/three_state_c0/t19_first42_4gpu.sh scripts/three_state_c0/t19_lastwindow_eval.py scripts/three_state_c0/t19_release_selftest.py runs/ablation_main_20261217/T19_AGTF30/summary/t19_lastwindow_eval.json
git commit -m 'Codex10:45修复: T19 CODEX_RELEASED范围限定(task/seeds/variants/arms结构化匹配,拒绝自检6路径PASS)+首轮清单round1备份隔离+run_queue失败传播(qfail捕获每run exit)+末窗评估(wt+1==len剔除影响≈0,HPTLPT/ALL delta0,原件保留待用户核定)+HPC no发散保留'
git rev-parse HEAD
