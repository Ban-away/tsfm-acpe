#!/usr/bin/env bash
set -euo pipefail
source code/sec_v4/env.sh
export PYTHONPATH=$PWD/code/sec_v5:$PYTHONPATH
D=reports/s9_codex
R=runs/s9_codex/three
mkdir -p "$R"
exec 8>"$R/queue.lock"
flock -n 8 || exit 2
for k in 0 1;do
 use=$(nvidia-smi --id="$k" --query-gpu=memory.used --format=csv,noheader,nounits)
 active=$(nvidia-smi --id="$k" --query-compute-apps=process_name --format=csv,noheader | grep -v -E 'gnome-remote-desktop-daemon$' || true)
 if [[ -n "$active" ]] || (( use>1600 ));then echo busy;exit 4;fi
done
worker(){
 export CUDA_VISIBLE_DEVICES="$1"
 "$tp" "$D/three_encode.py" "$1"
 "$tp" "$D/three_encode.py" "$(($1+2))"
}
worker 0 >> logs/s9_codex/three0.log 2>&1 & a=$!
worker 1 >> logs/s9_codex/three1.log 2>&1 & b=$!
fail=0
wait "$a" || fail=1
wait "$b" || fail=1
test "$fail" -eq 0
echo COMPLETE
