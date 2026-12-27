#!/usr/bin/env bash
set -euo pipefail
source code/sec_v4/env.sh
D=reports/s10_codex
R=runs/s10_codex
exec 8>"$R/state.lock"
flock -n 8 || exit 2
for i in 0 1;do
 use=$(nvidia-smi --id="$i" --query-gpu=memory.used --format=csv,noheader,nounits)
 active=$(nvidia-smi --id="$i" --query-compute-apps=process_name --format=csv,noheader | grep -v -E 'gnome-remote-desktop-daemon$' || true)
 if [[ -n "$active" ]] || (( use>1600 ));then echo busy;exit 4;fi
done
CUDA_VISIBLE_DEVICES=0 "$tp" "$D/state10.py" 32 >>logs/s10_codex/state32.log 2>&1 & a=$!
CUDA_VISIBLE_DEVICES=1 "$tp" "$D/state10.py" 96 >>logs/s10_codex/state96.log 2>&1 & b=$!
failed=0
wait "$a" || failed=1
wait "$b" || failed=1
test "$failed" -eq 0
echo COMPLETE
