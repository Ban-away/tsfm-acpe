#!/bin/bash
cd /root/autodl-tmp/code || exit 1
git add scripts/three_state_c0/t19_wait_launch.sh scripts/three_state_c0/t20_muse_inventory.py runs/ablation_main_20261217/t20_muse_inventory.json
git commit -m 'T19首种子等待器(T21首轮AWAITING+4卡空闲→t19_first42下采样10run)+T20 MUSE数据清点(5仿真CF/TF/TE/CFTF/CFTE+1真实,Sheet1结构/列/行数登记)'
git rev-parse HEAD
echo "--- T21 progress ---"
ls runs/ablation_main_20261217/T21_N1/per_seed/*.json 2>/dev/null | wc -l
tail -1 runs/ablation_main_20261217/T21_N1/logs/first42.log 2>/dev/null
