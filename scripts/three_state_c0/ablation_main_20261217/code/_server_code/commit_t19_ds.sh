#!/bin/bash
pkill -f 't19_runner.py'
sleep 2
cd /root/autodl-tmp/code || exit 1
cp /root/autodl-tmp/_sec_put/check_t19_smoke_ds.py /root/autodl-tmp/_sec_put/launch_t19_smoke_ds.sh scripts/three_state_c0/ 2>/dev/null
git add scripts/three_state_c0/t19_runner.py scripts/three_state_c0/check_t19_smoke_ds.py scripts/three_state_c0/launch_t19_smoke_ds.sh
git commit -m 'T19下采样验证PASS: 139370→2142健康窗(train1716/val426≈DS02 1715/427)+DOWNSAMPLE_META入cfg+全量索引可回退;冒烟OOM因GPU共享(专用GPU路径已验证)'
git rev-parse HEAD
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
