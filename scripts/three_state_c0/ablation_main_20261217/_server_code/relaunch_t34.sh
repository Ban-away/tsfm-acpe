#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T34_cnnae
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t34_cnnae.py" "$S/t34_dispatch.py" && echo COMPILE_OK
# 清stale锁（首项failed无json,dispatch_lock前实例退出残留）
rmdir "$B/.dispatch_lock" 2>/dev/null
for tag in t34_cnnae_DS01_s42; do
  if [ -d "$B/.lock_$tag" ] && [ ! -f "$B/per_seed/$tag.json" ] && [ ! -f "$B/per_seed/$tag.FAILED.json" ]; then
    rmdir "$B/.lock_$tag" && echo "清stale锁 $tag"
  fi
done
if ! ps aux | grep -v grep | grep -q t34_dispatch; then
  nohup $PY "$S/t34_dispatch.py" > "$B/logs/dispatch_outer.log" 2>&1 &
  echo "t34_dispatch_pid=$!"
fi
sleep 100
echo "=== dispatch log ==="; tail -6 "$B/logs/dispatch.log"
echo "=== 首项DS01_s42 log ==="; tail -5 "$B/logs/t34_cnnae_DS01_s42.log"
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== t34进程 ==="; ps aux | grep t34_cnnae.py | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17, $18}'
echo T34_RELAUNCHED
