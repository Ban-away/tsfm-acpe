#!/bin/bash
cd /root/autodl-tmp/code || exit 1
git add scripts/three_state_c0/t19_runner.py scripts/three_state_c0/launch_t19_hptlpt_nc.sh scripts/three_state_c0/check_hptlpt_log.py scripts/three_state_c0/status_noncross.sh
git commit -m '修t19_runner per-tag锁NameError(TAG定义前→移TAG后);T19 HPTLPT full/no GPU2/3重接(PID30958/30959)实际KEY_CHECK no_cross_partition_move=True n_train1702/val424 strict-stats hash0792c706 n_points102120;4卡满载DS02 GPU0/1+HPTLPT GPU2/3,CNN-AE待DS02 full config调度器接'
git rev-parse HEAD
