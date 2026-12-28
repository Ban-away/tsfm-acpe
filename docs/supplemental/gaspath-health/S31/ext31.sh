#!/bin/bash
set -eo pipefail
umask 077
source code/sec_v4/env.sh
d=reports/s31_codex
r=runs/s31_codex
l=logs/s31_codex
export PYTHONPATH=$PWD/$d:$PWD/reports/s21_codex:${PYTHONPATH:-}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 8>"$r/gpu.lock"
flock -n 8 || exit 73
sha256sum -c "$r/plan.sha256"
test -s "$r/short.npz"
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader|grep -vE 'gnome-remote-desktop-daemon|^$';then exit 75;fi
for k in 0 1;do
 CUDA_VISIBLE_DEVICES=$k "$tp" "$d/extendnet31.py" "$k" >>"$l/ext$k.log" 2>&1 &
 pids+=("$!")
done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1;done
echo "extension complete $rc"
exit "$rc"
