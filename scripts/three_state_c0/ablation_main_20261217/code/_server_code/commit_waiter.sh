#!/bin/bash
cd /root/autodl-tmp/code || exit 1
git add scripts/three_state_c0/t21_manual_verify_waiter.py
git commit -m 'CNN-AE人工兜底核验等待器(captain决策不重启调度器):等CNN-AE终态核退出码/样本数1710-427-33428/清单条目/key_check,全9项终态→verify_noncross固定清单验收,结果写manual_verify_result.json;不动在训进程'
git rev-parse HEAD
