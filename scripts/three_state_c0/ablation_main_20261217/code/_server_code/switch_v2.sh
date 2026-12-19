#!/bin/bash
# P1-A前置：v2标签模块切换（G6已收尾，captain批准；auditor t12 staged模块）
set -e
cd /root/autodl-tmp/code
S=src/tsfm_acpe/data
V=runs/cache_v2_p0a
cp $S/labels.py $S/labels.py.bak_pre_v2
cp $S/ncmapss.py $S/ncmapss.py.bak_pre_v2
cp $V/staged_labels.py $S/labels.py
cp $V/staged_ncmapss.py $S/ncmapss.py
echo "installed v2 modules"
md5sum $S/labels.py $S/ncmapss.py
/root/miniconda3/bin/python -m py_compile $S/labels.py $S/ncmapss.py && echo COMPILE_OK
