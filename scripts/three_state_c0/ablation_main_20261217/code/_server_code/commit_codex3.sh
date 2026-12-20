#!/bin/bash
cd /root/autodl-tmp/code || exit 1
git add scripts/three_state_c0/t19_runner.py scripts/three_state_c0/t19_first42_4gpu.sh scripts/three_state_c0/verify_selftest.py
git commit -m 'Codex③T19修复: 边界断言(wt+1<=len/窗首>=0)+跨航班口径计数+first42_expected清单生成(fcntl锁+downsample_protocol)+per-tag重入锁+t19_first42_4gpu必填variant循环5变体2臂;verify_first42真实NPZ自检8路径ALL_PASS(成功/hash错配/FAILED冲突/重复tag/缺npz/非有限/窗数错配/空清单)'
git rev-parse HEAD
