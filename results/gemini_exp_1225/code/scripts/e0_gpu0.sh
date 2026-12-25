#!/bin/bash
# E0 GPU0: 掩码 c2 (DS02/DS04 -> HPC)，为 GPU2 的 E0 提供 c2 残差依赖
set -u
OUT=/root/autodl-tmp/gemini_exp_1225
CODE=$OUT/code
PY=/root/miniconda3/bin/python
MK=$OUT/e0_baselines/markers
LOG=$OUT/logs_e0
mkdir -p "$MK" "$LOG"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
echo "[gpu0] start $(date)" 
$PY scripts/e0_c2_masked.py --datasets DS02 DS04 --out-root "$OUT" --seeds 42 123 789 > "$LOG/c2m_gpu0_ds02ds04.log" 2>&1
rc=$?; echo "[gpu0] c2m DS02/DS04 exit=$rc $(date)"
[ $rc -eq 0 ] && touch "$MK/c2_DS02_DS04.done"
$PY scripts/e0_c2_masked.py --datasets HPC --out-root "$OUT" --seeds 42 123 789 > "$LOG/c2m_gpu0_hpc.log" 2>&1
rc=$?; echo "[gpu0] c2m HPC exit=$rc $(date)"
[ $rc -eq 0 ] && touch "$MK/c2_HPC.done"
echo "[gpu0] done $(date)"
