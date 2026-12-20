#!/bin/bash
cd /root/autodl-tmp/code || exit 1
cp /root/autodl-tmp/_sec_put/t19_count_windows.py /root/autodl-tmp/_sec_put/check_t19_smoke.py /root/autodl-tmp/_sec_put/status_t19_smoke.sh /root/autodl-tmp/_sec_put/kill_t19_smoke.sh scripts/three_state_c0/ 2>/dev/null
git add scripts/three_state_c0/t19_runner.py scripts/three_state_c0/t19_count_windows.py scripts/three_state_c0/check_t19_smoke.py scripts/three_state_c0/status_t19_smoke.sh scripts/three_state_c0/kill_t19_smoke.sh
git commit -m 'T19 runner建成: AGTF30自包含适配(健康hs==1+Fc分层验证+strict-stats+Chronos full/no-mod+硬门控拒非42)+窗量计数HPTLPT dev139370预算问题待决策'
git rev-parse HEAD
