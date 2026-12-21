#!/bin/bash
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T17_loo
PY=/root/miniconda3/bin/python
echo "=== 扩展补评指标（s123/s456）==="; $PY -c "
import json,glob,os
for f in sorted(glob.glob('$B/supplement_eval/*_supp.json')):
    d=json.load(open(f)); tag=d.get('tag','')
    if '_s42' in tag: continue
    ev=d.get('leaveout_eval',{})
    print(tag,'grid=',d.get('grid_match'),'comp5=',round(ev.get('composite5',0),4),'auc_late=',round(ev.get('auc_late',0),4))
"
echo "=== 扩展npz数 ==="; ls "$B/supplement_eval/"*_s123_leaveout.npz "$B/supplement_eval/"*_s456_leaveout.npz 2>/dev/null | wc -l
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== 补评进程 ==="; ps aux | grep t17_supplement_eval | grep -v grep | wc -l
echo "=== schedule_ext尾 ==="; tail -6 "$B/supplement_eval/schedule_ext.log"
echo CHECK_EXT_DONE
