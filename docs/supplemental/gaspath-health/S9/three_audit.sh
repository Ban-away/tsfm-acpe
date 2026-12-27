#!/usr/bin/env bash
set -euo pipefail
source code/sec_v4/env.sh
export PYTHONPATH=$PWD/code/sec_v5:$PYTHONPATH
D=reports/s9_codex
R=runs/s9_codex/three
exec 8>"$R/audit.lock"
flock -n 8 || exit 2
for i in {1..100}; do
 status=$(cat "$R/state" 2>/dev/null || echo pending)
 if [[ "$status" == complete ]];then break;fi
 if [[ "$status" == failed ]];then exit 2;fi
 sleep 4
done
test "$(cat "$R/state")" == complete
for k in 0 1;do
 use=$(nvidia-smi --id="$k" --query-gpu=memory.used --format=csv,noheader,nounits)
 active=$(nvidia-smi --id="$k" --query-compute-apps=process_name --format=csv,noheader | grep -v -E 'gnome-remote-desktop-daemon$' || true)
 if [[ -n "$active" ]] || (( use>1600 ));then echo busy;exit 4;fi
done
"$tp" "$D/three_review.py" >> logs/s9_codex/trio_review.log 2>&1 & c=$!
CUDA_VISIBLE_DEVICES=0 "$tp" "$D/three_play.py" 0 >> logs/s9_codex/trio0.log 2>&1 & a=$!
CUDA_VISIBLE_DEVICES=1 "$tp" "$D/three_play.py" 1 >> logs/s9_codex/trio1.log 2>&1 & b=$!
fail=0
for j in "$a" "$b" "$c";do wait "$j" || fail=1;done
test "$fail" -eq 0
test "$(find "$D" -name 'trio_*.csv' | wc -l)" -eq 48
echo COMPLETE
