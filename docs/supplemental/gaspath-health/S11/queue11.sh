#!/usr/bin/env bash
set -euo pipefail
source code/sec_v4/env.sh
D=reports/s11_codex
export PYTHONPATH=$PWD/reports/s11_codex:$PWD/reports/s10_codex:$PYTHONPATH
R=runs/s11_codex
exec 8>"$R/queue.lock"
flock -n 8 || exit 2
for i in 0 1;do
 use=$(nvidia-smi --id="$i" --query-gpu=memory.used --format=csv,noheader,nounits)
 active=$(nvidia-smi --id="$i" --query-compute-apps=process_name --format=csv,noheader | grep -v -E 'gnome-remote-desktop-daemon$' || true)
 if [[ -n "$active" ]] || (( use>1600 ));then echo busy;exit 4;fi
done
worker(){
 export CUDA_VISIBLE_DEVICES="$1"
 "$tp" "$D/native11.py" "$1"
 "$tp" "$D/native11.py" "$(($1+2))"
}
worker 0 >> logs/s11_codex/enc0.log 2>&1 & a=$!
worker 1 >> logs/s11_codex/enc1.log 2>&1 & b=$!
failed=0
wait "$a" || failed=1
wait "$b" || failed=1
test "$failed" -eq 0
echo COMPLETE
