#!/bin/bash
date '+%F %T'
cd /root/autodl-tmp/code
echo "--- git ---"; git rev-parse HEAD; git branch --show-current; git log --oneline -3
echo "--- v2 staged ---"; ls /root/autodl-tmp/code/runs/cache_v2_p0a/ 2>/dev/null | head -20
echo "--- src labels ---"; ls src/tsfm_acpe/data/; md5sum src/tsfm_acpe/data/labels.py src/tsfm_acpe/data/ncmapss.py 2>/dev/null
echo "--- staged modules ---"; find /root/autodl-tmp/code/runs/cache_v2_p0a -name '*.py' 2>/dev/null | head
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
echo "--- disk ---"; df -h /root/autodl-tmp | tail -1
echo "--- 88ce187 exists? ---"; git cat-file -t 88ce187 2>/dev/null || echo NO_COMMIT
