#!/usr/bin/env bash
set -euo pipefail
umask 077
d=reports/s57_codex
r=runs/s57_codex
l=logs/s57_codex
py=envs/engine/bin/python
mkdir -p "$r" "$l"
exec 9>"$r/controller.lock"
flock -n 9 || exit 3
export PYTHONPATH="$PWD/$d"
for k in 55 54 53 52 51 50 49 48 47 46 45 44 43 42 41 40 39 38 37 36 35 34 33 21 32 10; do
 export PYTHONPATH="$PYTHONPATH:$PWD/reports/s${k}_codex"
done
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HOME="$PWD" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda" TMPDIR="$PWD/$r"
function gpu_pair(){
 local stage="$1" card id rc=0 t
 local -a kids
 t=$(date +%s)
 for card in 0 1; do
   CUDA_VISIBLE_DEVICES="$card" "$py" -u "$d/internal57.py" "$stage" "$card" > "$l/gpu-$card-$t.log" 2>&1 &
   kids[$card]=$!
 done
 for id in "${kids[@]}"; do wait "$id" || rc=1; done
 [[ "$rc" == 0 ]]
}
case "$1" in
 cache)
  "$py" -u "$d/common57.py"
  gpu_pair cache
  touch "$r/CACHED"
  echo CACHED ;;
 seal)
  test -f "$r/CACHED"
  "$py" -u "$d/score57.py" seal
  echo SEALED ;;
 score)
  test -f "$r/sealed.npz"
  gpu_pair score
  touch "$r/FORWARD"
  echo FORWARD ;;
 review)
  test -f "$r/FORWARD"
  test ! -f "$r/VERIFIED"
  "$py" -u "$d/score57.py" score
  "$py" -u "$d/verify57.py"
  touch "$r/VERIFIED"
  echo VERIFIED ;;
 *) exit 2 ;;
esac
