#!/bin/bash
cd /root/autodl-tmp/code || exit 1
git add scripts/three_state_c0/noncrossflight_prep_v2.py scripts/three_state_c0/t22_t19_crosscount.py scripts/three_state_c0/t21_runner.py scripts/three_state_c0/t21_intercept_selftest.py runs/ablation_main_20261217/noncrossflight_prep_v2.json runs/ablation_main_20261217/t22_t19_crosscount.json
git commit -m 'Codex11:03: ①不跨航班修正(原网格test119起+冻结原train/val再滤除,DS04 test59700/59697 DS07 47488/47484 DS02 1715/427/33692 cross5/0/259含u20)②T22八目标cal跨窗6/9+T19五变体cross计数③T21放行前版本/分区拦截(released校验version/partition_hash错配启动前拒)+拦截自检4路径PASS'
git rev-parse HEAD
