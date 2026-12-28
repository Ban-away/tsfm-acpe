#!/bin/bash
set -eo pipefail
source code/sec_v4/env.sh
d=reports/s22_codex
r=runs/s22_codex
l=logs/s22_codex
export PYTHONPATH=$PWD/$d:$PWD/reports/s10_codex:$PYTHONPATH
umask 077
mkdir -p $r $l
exec 8>$r/dual.lock
flock -n 8 || exit 73
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader|grep -vE 'gnome-remote-desktop-daemon|^$';then exit 75;fi
for k in 0 1;do
 CUDA_VISIBLE_DEVICES=$k "$tp" "$d/control22.py" "$k" >$l/control$k.log 2>&1 &
 pids+=("$!")
done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1;done
echo "finish $rc"
exit "$rc"
