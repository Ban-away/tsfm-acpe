#!/bin/bash
set -eo pipefail
umask 077
source code/sec_v4/env.sh
d=reports/s28_codex
r=runs/s28_codex
l=logs/s28_codex
export PYTHONPATH=$PWD/$d:$PWD/reports/s23_codex:$PWD/reports/s22_codex:$PWD/reports/s10_codex:$PYTHONPATH
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
k=$1
exec 8>"$r/next$k.lock"
flock -n 8 || exit 73
for i in {1..240};do
 if grep -q "^COMPLETE $k" "$l/gpu$k.log" && ! nvidia-smi -i "$k" --query-compute-apps=process_name --format=csv,noheader|grep -vE 'gnome-remote-desktop-daemon|^$';then
  sha256sum -c "$r/extra.sha256"
  CUDA_VISIBLE_DEVICES=$k "$tp" "$d/project28.py" "$k"
  exit 0
 fi
 sleep 3
done
exit 75
