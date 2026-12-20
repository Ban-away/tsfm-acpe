#!/bin/bash
cd /root/autodl-tmp/code || exit 1
git add scripts/three_state_c0/p0_ncm.py scripts/three_state_c0/t21_noncross_runner.py scripts/three_state_c0/launch_noncross_ds04.sh
git commit -m '用户12:09授权严格航班隔离首轮: p0_ncm --noncross-flight(原网格test119起+冻结原train/val再剔跨航班输入窗+wt1越界/不同航班,统计仅保留训练集,additive默认关)+t21_noncross_runner独立版(seed42门控+per-tag锁+round1清单+样本数预检DS04 2089/520/59697)+DS04 full/no GPU2/3启动'
git rev-parse HEAD
