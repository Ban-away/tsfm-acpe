#!/bin/bash
cd /root/autodl-tmp/code || exit 1
git add scripts/three_state_c0/t19_runner.py scripts/three_state_c0/t19_noncross_precheck.py runs/ablation_main_20261217/t19_noncross_precheck.json
git commit -m 'T19不跨航班修复(先冻结原划分再过滤): 原下采样后立即按旧Fc顺序固定val_set冻结原train/val归属,之后各分区各自筛除cross-flight输入窗+wt1越界/不同航班(不补抽不重分);保存train_keys/val_keys+原键交集逐窗自检(no_cross_partition_move);预检5变体全PASS HPTLPT train1702/val424 u14_t103619原val保持val/u18_t180059原train保持train无移动'
git rev-parse HEAD
