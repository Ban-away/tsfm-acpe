#!/bin/bash
OUT=/root/autodl-tmp/gemini_exp_1225
CODE=$OUT/code
PY=/root/miniconda3/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
cd "$CODE"
mkdir -p "$OUT/logs_stage1"
for f in DS02 DS04 HPC HPTLPT; do
  for b in granite_ttm moment; do
    echo "[warm-gpu4] $b $f start $(date)"
    CUDA_VISIBLE_DEVICES=4 $PY scripts/e0_pca_warm.py "$f" "$b"
    echo "[warm-gpu4] $b $f exit=$? $(date)"
  done
done
echo GPU4_WARM_GRANITE_MOMENT_DONE
