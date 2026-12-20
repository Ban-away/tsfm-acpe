#!/bin/bash
cd /root/autodl-tmp/code || exit 1
git add scripts/three_state_c0/t21_runner.py scripts/three_state_c0/verify_first42.py
git commit -m 'Codex10:52③: T21 runner记录version(git commit)+n_windows权威NPZ+round1批次清单隔离备份;verify_first42加版本实际校验(manifest version vs config commit)+窗索引分区校验(NPZ机组⊆官方test);真实NPZ自检8路径仍ALL_PASS'
git rev-parse HEAD
