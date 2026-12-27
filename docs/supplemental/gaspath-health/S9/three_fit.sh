#!/usr/bin/env bash
set -euo pipefail
source code/sec_v4/env.sh
export PYTHONPATH=$PWD/code/sec_v5:$PYTHONPATH
D=reports/s9_codex
R=runs/s9_codex/three
exec 8>"$R/fit.lock"
flock -n 8 || exit 2
if [[ -f "$R/state" && $(cat "$R/state") == complete ]];then exit 0;fi
for i in {1..100}; do
 if grep -q '^COMPLETE$' logs/s9_codex/launch3.log;then break;fi
 sleep 4
done
grep -q '^COMPLETE$' logs/s9_codex/launch3.log
for k in 0 1;do
 use=$(nvidia-smi --id="$k" --query-gpu=memory.used --format=csv,noheader,nounits)
 active=$(nvidia-smi --id="$k" --query-compute-apps=process_name --format=csv,noheader | grep -v -E 'gnome-remote-desktop-daemon$' || true)
 if [[ -n "$active" ]] || (( use>1600 ));then echo busy;exit 4;fi
done
status(){ echo "$1" > "$R/state"; }
trap 'status failed' ERR
status running
CUDA_VISIBLE_DEVICES=0 "$tp" "$D/three_fit.py" 0 >> logs/s9_codex/fit3_0.log 2>&1 & a=$!
CUDA_VISIBLE_DEVICES=1 "$tp" "$D/three_fit.py" 1 >> logs/s9_codex/fit3_1.log 2>&1 & b=$!
echo "$$ $a $b" > "$R/pids"
fail=0
wait "$a" || fail=1
wait "$b" || fail=1
test "$fail" -eq 0
test "$(find "$R" -name '*.npz' | wc -l)" -eq 198
status complete
