#!/bin/bash
set -eo pipefail
source code/sec_v4/env.sh
d=reports/s24_codex
r=runs/s24_codex
l=logs/s24_codex
export PYTHONPATH=$PWD/$d:$PWD/reports/s23_codex:$PWD/reports/s22_codex:$PWD/reports/s10_codex:$PYTHONPATH
umask 077
exec 8>$r/dual.lock
flock -n 8 || exit 73
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader|grep -vE 'gnome-remote-desktop-daemon|^$';then exit 75;fi
for k in 0 1;do
 CUDA_VISIBLE_DEVICES=$k "$tp" "$d/$1.py" "$k" >$l/$1_$k.log 2>&1 &
 pids+=("$!")
done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1;done
echo "finish $rc"
exit "$rc"
