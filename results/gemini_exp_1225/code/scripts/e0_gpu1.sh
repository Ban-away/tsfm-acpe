#!/bin/bash
# E0 GPU1: 掩码 c2 (HPTLPT) -> E0 HPTLPT 全臂
set -u
OUT=/root/autodl-tmp/gemini_exp_1225
CODE=$OUT/code
PY=/root/miniconda3/bin/python
MK=$OUT/e0_baselines/markers
LOG=$OUT/logs_e0
mkdir -p "$MK" "$LOG"
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
echo "[gpu1] start $(date)"
$PY scripts/e0_c2_masked.py --datasets HPTLPT --out-root "$OUT" --seeds 42 123 789 > "$LOG/c2m_gpu1_hptlpt.log" 2>&1
rc=$?; echo "[gpu1] c2m HPTLPT exit=$rc $(date)"
[ $rc -eq 0 ] && touch "$MK/c2_HPTLPT.done"
$PY scripts/02_run_e0_repro_and_baselines.py --datasets HPTLPT --out-root "$OUT" --seeds 42 123 789 --include-leak-demo --partial-tag hptlpt > "$LOG/e0_gpu1_hptlpt.log" 2>&1
rc=$?; echo "[gpu1] E0 HPTLPT exit=$rc $(date)"
touch "$MK/e0_HPTLPT.done"
echo "[gpu1] done $(date)"
