#!/usr/bin/env bash
set -euo pipefail
test -f code/sec_v4/env.sh
source code/sec_v4/env.sh
export PYTHONPATH="$PWD/code/sec_v5:$PYTHONPATH"
root=reports/s8_codex
run=runs/s8_codex
mkdir -p "$run" logs/s8_codex
exec 8>"$run/queue.lock"
flock -n 8 || { echo "active queue";exit 2; }
if [[ -f reports/s8_dsh/status.json ]]; then
 echo "S8 DSH directory already active, reconcile before running";exit 3
fi
status(){ printf '%s\n' "$1" > "$run/state.partial"; mv "$run/state.partial" "$run/state"; }
trap 'status failed' ERR
if [[ -f "$run/state" ]] && [[ "$(cat "$run/state")" == complete ]];then echo "already complete";exit 0;fi
for k in 0 1;do
 use=$(nvidia-smi --id="$k" --query-gpu=memory.used --format=csv,noheader,nounits)
 active=$(nvidia-smi --id="$k" --query-compute-apps=process_name --format=csv,noheader | grep -v -E 'gnome-remote-desktop-daemon$' || true)
 if [[ -n "$active" ]] || (( use > 1600 ));then status busy;echo "GPU $k already occupied";exit 4;fi
done
worker(){
 export CUDA_VISIBLE_DEVICES="$1"
 "$tp" "$root/encode8.py" "$1"
 "$tp" "$root/fit8.py" "$1"
}
replay(){
 for model in "$@"; do "$tp" "$root/replay8.py" "$model";done
}
status running
worker 0 >> logs/s8_codex/pre.log 2>&1 & p=$!
worker 1 >> logs/s8_codex/rand.log 2>&1 & r=$!
replay lag multiscale >> logs/s8_codex/base.log 2>&1 & d=$!
echo "$$ $p $r $d" > "$run/pids"
fail=0
for j in "$p" "$r" "$d"; do wait "$j" || fail=1;done
test "$fail" -eq 0
status reviewing
"$tp" "$root/review8.py"
replay ridge raw pre_branch >> logs/s8_codex/model.log 2>&1 & p=$!
replay rand_branch pre_shared >> logs/s8_codex/contrast.log 2>&1 & r=$!
wait "$p" || fail=1
wait "$r" || fail=1
test "$fail" -eq 0
"$tp" "$root/finish8.py"
status complete
