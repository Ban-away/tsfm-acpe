#!/bin/bash
cd /root/autodl-tmp/code || exit 1
git add scripts/three_state_c0/p1a_cnnae.py scripts/three_state_c0/p0_ncm.py scripts/three_state_c0/relaunch_cnnae.sh scripts/three_state_c0/diag_cnnae.py scripts/three_state_c0/check_cnnae_result.py runs/ablation_main_20261217/T21_noncross_round1/configs/nc_DS02_full_s42.json runs/ablation_main_20261217/T21_noncross_round1/configs/nc_DS02_cnnae_s42.json runs/ablation_main_20261217/T21_noncross_round1/per_seed/nc_DS02_cnnae_s42.json runs/ablation_main_20261217/T21_noncross_round1/first42_expected.json
git commit -m '修CNN-AE静默失败: KEY_CHECK_FAIL根因nc_DS02_full config test_windows=None(p0_ncm config未写)→KEY_CHECK改读full per_seed test_windows权威值+p0_ncm config补test_windows+KEY_CHECK_FAIL写FAILED非零(勿静默)+p1a_cnnae per-tag锁+终态跳过;补nc_DS02_full config test_windows33428;CNN-AE重接GPU0 PID34922 KEY_CHECK_PASS composite5=0.9036 1710/427/33428 hash匹配清单条目✓'
git rev-parse HEAD
