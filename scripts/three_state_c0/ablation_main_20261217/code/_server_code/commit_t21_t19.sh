#!/bin/bash
cd /root/autodl-tmp/code || exit 1
cp /root/autodl-tmp/_sec_put/launch_t21_4gpu.sh /root/autodl-tmp/_sec_put/launch_t21_first42.sh scripts/three_state_c0/ 2>/dev/null
git add scripts/three_state_c0/t21_runner.py scripts/three_state_c0/t19_runner.py scripts/three_state_c0/t21_first42_4gpu.sh scripts/three_state_c0/launch_t21_4gpu.sh scripts/three_state_c0/launch_t21_first42.sh
git commit -m 'T21四卡并行首种子42(--arm单项+--no-manifest-reset+fcntl原子锁+预冻结4tag+verify_first42)+T19下采样协议a(Fc分层至2142健康窗+DOWNSAMPLE_META+全量索引可回退)+四卡启动器'
git rev-parse HEAD
