#!/bin/bash
# E0 GPU2: 等 c2(DS02/DS04) -> E0 DS02+DS04；等 c2(HPC) -> E0 HPC；最后合并验收
set -u
OUT=/root/autodl-tmp/gemini_exp_1225
CODE=$OUT/code
PY=/root/miniconda3/bin/python
MK=$OUT/e0_baselines/markers
LOG=$OUT/logs_e0
mkdir -p "$MK" "$LOG"
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
wait_marker() {
  local f=$1 t=0
  while [ ! -f "$f" ]; do
    sleep 20; t=$((t+20))
    if [ $t -ge 10800 ]; then echo "[gpu2] TIMEOUT waiting $f"; return 1; fi
  done
  return 0
}
echo "[gpu2] start $(date)"
wait_marker "$MK/c2_DS02_DS04.done" || exit 1
$PY scripts/02_run_e0_repro_and_baselines.py --datasets DS02 DS04 --out-root "$OUT" --seeds 42 123 789 --include-leak-demo --partial-tag ds02ds04 > "$LOG/e0_gpu2_ds02ds04.log" 2>&1
rc=$?; echo "[gpu2] E0 DS02/DS04 exit=$rc $(date)"
touch "$MK/e0_DS02_DS04.done"
wait_marker "$MK/c2_HPC.done" || exit 1
$PY scripts/02_run_e0_repro_and_baselines.py --datasets HPC --out-root "$OUT" --seeds 42 123 789 --include-leak-demo --partial-tag hpc > "$LOG/e0_gpu2_hpc.log" 2>&1
rc=$?; echo "[gpu2] E0 HPC exit=$rc $(date)"
touch "$MK/e0_HPC.done"
wait_marker "$MK/e0_HPTLPT.done" || true
wait_marker "$MK/e0_DS02_DS04.done" || true
$PY scripts/e0_merge_and_accept.py --out-root "$OUT" --datasets DS02 DS04 HPC HPTLPT --seeds 42 123 789 > "$LOG/e0_merge.log" 2>&1
rc=$?; echo "[gpu2] merge exit=$rc $(date)"
touch "$MK/e0_merge.done"
echo "[gpu2] done $(date)"
