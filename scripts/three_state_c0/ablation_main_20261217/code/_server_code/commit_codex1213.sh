#!/bin/bash
cd /root/autodl-tmp/code || exit 1
git add scripts/three_state_c0/p1a_cnnae.py scripts/three_state_c0/t21_noncross_runner.py scripts/three_state_c0/t19_runner.py scripts/three_state_c0/t21_noncross_scheduler.py scripts/three_state_c0/arm_noncross_sched.sh
git commit -m 'Codex12:13: CNN-AE独立入口p1a_cnnae --noncross-flight+键一致性预检(stats_sha256/train/test名单/窗数/通道vs nc_DS02_full_s42,错配exit2)+修t21_noncross_runner cnnae bug(移除--cnnae);t19_runner --noncross-flight复用原抽样索引筛除不补抽+test滤波;动态接续调度器9项各一次seed42(DS07/DS02/CNN-AE/T19 HPTLPT,空卡接续per-tag锁,CNN-AE须full config存在);DS07 GPU0/1接续(T19旧队列自然退出)'
git rev-parse HEAD
echo "--- DS04 progress ---"
ls runs/ablation_main_20261217/T21_noncross_round1/per_seed/*.json 2>/dev/null
df -h /root/autodl-tmp | tail -1
